"""Lightweight hybrid index store (corpus JSON + TF-IDF sparse matrix)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from config import CORPUS_PATH, INDEX_DIR, TFIDF_MATRIX_PATH, TFIDF_VECTORIZER_PATH


def build(chunks: list[dict]) -> int:
    """Persist chunk metadata and TF-IDF index artifacts to disk."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    enriched: list[dict] = []
    texts: list[str] = []

    for idx, chunk in enumerate(chunks):
        doc_id = chunk.get("doc_id", "doc")
        cid = f"{doc_id}::p{chunk.get('page', 1)}::{idx}"
        record = {
            "id": cid,
            "text": chunk["text"],
            "doc_id": doc_id,
            "title": chunk.get("title", "Untitled"),
            "section": chunk.get("section", ""),
            "page": int(chunk.get("page", 1)),
            "doc_type": chunk.get("doc_type", "document"),
            "department": chunk.get("department", ""),
            "effective_date": chunk.get("effective_date", ""),
            "valid_until": chunk.get("valid_until", ""),
            "authority": chunk.get("authority", ""),
            "source_url": chunk.get("source_url", ""),
            "source_file": chunk.get("source_file", ""),
        }
        enriched.append(record)
        texts.append(f"{record['title']} {record['section']} {record['department']} {record['text']}")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=60000,
    )
    matrix = vectorizer.fit_transform(texts) if texts else sparse.csr_matrix((0, 0))

    CORPUS_PATH.write_text(json.dumps(enriched, ensure_ascii=False, indent=2), encoding="utf-8")
    sparse.save_npz(TFIDF_MATRIX_PATH, matrix)
    with Path(TFIDF_VECTORIZER_PATH).open("wb") as f:
        pickle.dump(vectorizer, f)

    return len(enriched)
