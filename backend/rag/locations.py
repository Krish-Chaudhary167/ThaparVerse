"""Search across all 53 named ThaparVerse 3D campus locations."""

from __future__ import annotations

import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import LOCATIONS_PATH

_locations: list[dict] | None = None
_vec: TfidfVectorizer | None = None
_matrix = None
_mtime: int = -1


def _load() -> None:
    global _locations, _vec, _matrix, _mtime
    path = Path(LOCATIONS_PATH)
    if not path.exists():
        _locations, _vec, _matrix, _mtime = [], None, None, -1
        return
    mtime = path.stat().st_mtime_ns
    if _locations is not None and mtime == _mtime:
        return
    _locations = json.loads(path.read_text(encoding="utf-8"))
    texts = [
        f"{loc['name']} {loc['type']} {loc['description']} {' '.join(loc.get('extra', {}).get('tags', []))}"
        for loc in _locations
    ]
    _vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
    _matrix = _vec.fit_transform(texts) if texts else None
    _mtime = mtime


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 2}


def search_locations(query: str, top_k: int = 3, min_score: float = 0.14) -> list[dict]:
    """Rank campus buildings by exact name match + TF-IDF similarity."""
    _load()
    if not _locations or _vec is None or _matrix is None:
        return []

    q_lower = query.strip().lower()
    q_tokens = _tokens(query)
    hm = re.search(r"\b(?:hostel[\s-]*([a-q])|([a-q])\s+hostel)\b", q_lower)
    h_letter = (hm.group(1) or hm.group(2)) if hm else ""
    sims = cosine_similarity(_matrix, _vec.transform([query])).ravel()

    scored: list[tuple[float, dict]] = []
    for idx, loc in enumerate(_locations):
        name_l = loc["name"].lower()
        desc_l = loc.get("description", "").lower()
        id_l = loc["id"].lower()
        score = float(sims[idx])
        if h_letter and (
            re.search(rf"\bhostel[\s-]+{re.escape(h_letter)}\b", name_l)
            or re.search(rf"\bhostel[\s-]+{re.escape(h_letter)}\b", desc_l)
        ):
            score += 1.4
        elif re.search(rf"\b{re.escape(name_l)}\b", q_lower) or (
            len(id_l) >= 2 and re.search(rf"\b{re.escape(id_l)}\b", q_lower)
        ):
            score += 1.0
        else:
            name_tokens = _tokens(name_l)
            overlap = len(q_tokens & name_tokens)
            if overlap:
                score += 0.35 * (overlap / max(1, len(name_tokens)))
        if score >= min_score:
            scored.append((score, {**loc, "score": round(score, 4), "distance": round(max(0.0, 2.0 * (1.0 - min(1.0, score))), 4)}))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:top_k]]
