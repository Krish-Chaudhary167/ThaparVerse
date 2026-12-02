"""Hybrid retrieval (TF-IDF cosine + BM25 + RRF + numeral expansion + recency boost)."""

from __future__ import annotations

import datetime as dt
import json
import math
import pickle
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from scipy import sparse

from config import CORPUS_PATH, TFIDF_MATRIX_PATH, TFIDF_VECTORIZER_PATH

CANDIDATES_PER_RANKER = 25
RRF_K = 60
MIN_SIMILARITY = 0.08
STRONG_SIMILARITY = 0.22

_corpus: list[dict] | None = None
_bm25: BM25Okapi | None = None
_matrix: sparse.csr_matrix | None = None
_vectorizer = None
_loaded_mtime: int = -1

_ARABIC_TO_ROMAN = {
    "1": "I", "2": "II", "3": "III", "4": "IV", "5": "V",
    "6": "VI", "7": "VII", "8": "VIII", "9": "IX", "10": "X",
}
_ROMAN_TO_ARABIC = {v: k for k, v in _ARABIC_TO_ROMAN.items()}

_NUMERAL_LABELS = r"(?:semester|sem|unit|module|chapter|section|part|year|annexure|appendix)"
_LABEL_ARABIC_RE = re.compile(
    rf"\b({_NUMERAL_LABELS})([\s-]+)(10|[1-9])(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)
_ORDINAL_LABEL_RE = re.compile(
    rf"\b(10th|1st|2nd|3rd|[4-9]th)\s+({_NUMERAL_LABELS})\b",
    re.IGNORECASE,
)
_LABEL_ROMAN_RE = re.compile(
    rf"\b({_NUMERAL_LABELS})([\s-]+)(VIII|VII|III|VI|IV|IX|II|V|X|I)\b"
    r"(?!\s+(?:am|have|had|can|could|should|need|want|will|would|do|did|got|get|was|were)\b)",
    re.IGNORECASE,
)


def _normalize_label(label: str) -> str:
    return "semester" if label.lower() == "sem" else label


def _strip_ordinal(token: str) -> str:
    return re.sub(r"(?:st|nd|rd|th)$", "", token, flags=re.I)


def expand_query(query: str) -> list[str]:
    """Expand Arabic <-> Roman numerals in academic labels (e.g. sem 5 <-> semester V)."""
    variants: list[str] = [query]

    def _add(candidate: str) -> None:
        cleaned = re.sub(r"\s+", " ", candidate).strip()
        if cleaned and cleaned.lower() not in {v.lower() for v in variants}:
            variants.append(cleaned)

    if _ORDINAL_LABEL_RE.search(query):
        _add(_ORDINAL_LABEL_RE.sub(
            lambda m: f"{_normalize_label(m.group(2))} {_strip_ordinal(m.group(1))}",
            query,
        ))
        _add(_ORDINAL_LABEL_RE.sub(
            lambda m: f"{_normalize_label(m.group(2))} {_ARABIC_TO_ROMAN[_strip_ordinal(m.group(1))]}",
            query,
        ))

    if _LABEL_ARABIC_RE.search(query):
        _add(_LABEL_ARABIC_RE.sub(
            lambda m: f"{_normalize_label(m.group(1))}{m.group(2)}{m.group(3)}",
            query,
        ))
        _add(_LABEL_ARABIC_RE.sub(
            lambda m: f"{_normalize_label(m.group(1))}{m.group(2)}{_ARABIC_TO_ROMAN[m.group(3)]}",
            query,
        ))

    if _LABEL_ROMAN_RE.search(query):
        _add(_LABEL_ROMAN_RE.sub(
            lambda m: f"{_normalize_label(m.group(1))}{m.group(2)}{m.group(3).upper()}",
            query,
        ))
        _add(_LABEL_ROMAN_RE.sub(
            lambda m: f"{_normalize_label(m.group(1))}{m.group(2)}{_ROMAN_TO_ARABIC[m.group(3).upper()]}",
            query,
        ))

    hm = re.search(r"\b(?:hostel[\s-]*([a-q])|([a-q])\s+hostel)\b", query, re.IGNORECASE)
    if hm:
        letter = (hm.group(1) or hm.group(2)).upper()
        _add(re.sub(r"\b(?:hostel[\s-]*[a-q]|[a-q]\s+hostel)\b", f"Hostel-{letter}", query, flags=re.I))
        _add(f"{query} Hostel-{letter}")

    return variants


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def reset_cache() -> None:
    """Force reload on next query (used after re-indexing or in tests)."""
    global _corpus, _bm25, _matrix, _vectorizer, _loaded_mtime
    _corpus = None
    _bm25 = None
    _matrix = None
    _vectorizer = None
    _loaded_mtime = -1


def _load() -> None:
    global _corpus, _bm25, _matrix, _vectorizer, _loaded_mtime
    corpus_file = Path(CORPUS_PATH)
    if not corpus_file.exists():
        _corpus, _bm25, _matrix, _vectorizer = [], None, None, None
        _loaded_mtime = -1
        return

    mtime = corpus_file.stat().st_mtime_ns
    if _corpus is not None and mtime == _loaded_mtime:
        return

    _corpus = json.loads(corpus_file.read_text(encoding="utf-8"))
    _bm25 = (
        BM25Okapi([_tokenize(f"{c['title']} {c['section']} {c['text']}") for c in _corpus])
        if _corpus
        else None
    )
    if Path(TFIDF_MATRIX_PATH).exists() and Path(TFIDF_VECTORIZER_PATH).exists():
        _matrix = sparse.load_npz(TFIDF_MATRIX_PATH)
        with Path(TFIDF_VECTORIZER_PATH).open("rb") as f:
            _vectorizer = pickle.load(f)
    else:
        _matrix, _vectorizer = None, None
    _loaded_mtime = mtime


def is_ready() -> bool:
    _load()
    return bool(_corpus)


def corpus_count() -> int:
    _load()
    return len(_corpus or [])


def _freshness_boost(meta: dict) -> float:
    boost = 1.0
    doc_type = (meta.get("doc_type") or "").lower()
    if doc_type == "notice":
        boost *= 1.10
    elif doc_type in {"faq", "fee_schedule"}:
        boost *= 1.18

    date_str = meta.get("effective_date") or ""
    if re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
        age_days = (dt.date.today() - dt.date.fromisoformat(date_str)).days
        boost *= 1.0 + 0.10 * math.exp(-max(0, age_days) / 730)
    return boost


def _is_expired(meta: dict) -> bool:
    valid_until = meta.get("valid_until") or ""
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", valid_until):
        return False
    return dt.date.fromisoformat(valid_until) < dt.date.today()


def retrieve(query: str, k: int = 5) -> dict:
    """Return top-k hybrid retrieval hits with confidence and top similarity."""
    _load()
    if not _corpus:
        return {"hits": [], "top_similarity": 0.0, "confidence": "empty_index"}

    queries = expand_query(query)
    by_idx: dict[int, dict] = {}
    dense_rank: dict[int, int] = {}
    lexical_rank: dict[int, int] = {}

    if _matrix is not None and _vectorizer is not None and _matrix.shape[0] == len(_corpus):
        best_sims = np.zeros(len(_corpus), dtype=np.float32)
        for q in queries:
            qv = _vectorizer.transform([q])
            sims = (_matrix @ qv.T).toarray().ravel()
            best_sims = np.maximum(best_sims, sims)
        top_dense = np.argsort(-best_sims)[:CANDIDATES_PER_RANKER]
        for rank, idx in enumerate(top_dense):
            sim = float(best_sims[idx])
            if sim <= 0:
                continue
            idx_i = int(idx)
            by_idx[idx_i] = {**_corpus[idx_i], "similarity": sim}
            dense_rank[idx_i] = rank

    if _bm25 is not None:
        lexical_scores: dict[int, float] = {}
        for q in queries:
            tokens = _tokenize(q)
            if not tokens:
                continue
            scores = _bm25.get_scores(tokens)
            top = np.argsort(-scores)[:CANDIDATES_PER_RANKER]
            for idx in top:
                idx_i = int(idx)
                score = float(scores[idx_i])
                if score <= 0:
                    break
                if idx_i not in lexical_scores or score > lexical_scores[idx_i]:
                    lexical_scores[idx_i] = score

        for rank, idx_i in enumerate(
            sorted(lexical_scores, key=lambda i: lexical_scores[i], reverse=True)[:CANDIDATES_PER_RANKER]
        ):
            by_idx.setdefault(idx_i, {**_corpus[idx_i], "similarity": 0.0})
            lexical_rank[idx_i] = rank

    fused: list[dict] = []
    for idx_i, hit in by_idx.items():
        rrf = 0.0
        if idx_i in dense_rank:
            rrf += 1.0 / (RRF_K + dense_rank[idx_i])
        if idx_i in lexical_rank:
            rrf += 1.0 / (RRF_K + lexical_rank[idx_i])
        hit["expired"] = _is_expired(hit)
        hit["score"] = (rrf + 0.04 * hit.get("similarity", 0.0)) * _freshness_boost(hit) * (
            0.6 if hit["expired"] else 1.0
        )
        fused.append(hit)

    fused.sort(key=lambda h: h["score"], reverse=True)
    hits = fused[:k]
    top_sim = max((h["similarity"] for h in hits), default=0.0)

    if top_sim >= STRONG_SIMILARITY:
        confidence = "high"
    elif top_sim >= MIN_SIMILARITY or (hits and any(i in lexical_rank for i in by_idx)):
        confidence = "low" if top_sim < STRONG_SIMILARITY else "high"
        if top_sim < MIN_SIMILARITY and not any(
            h.get("similarity", 0.0) > 0 for h in hits
        ):
            confidence = "none"
    else:
        confidence = "none"

    return {"hits": hits, "top_similarity": round(top_sim, 3), "confidence": confidence}
