"""Centralized runtime paths and environment-backed configuration."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
FAQ_PATH = DATA_DIR / "faqs" / "faqs.json"
LOCATIONS_PATH = DATA_DIR / "locations.json"
FACULTY_PATH = DATA_DIR / "faculty.json"
CONTACTS_PATH = DATA_DIR / "contacts.json"

INDEX_DIR = Path(os.getenv("THAPARVERSE_INDEX_DIR", str(BASE_DIR / "index_store")))
CORPUS_PATH = INDEX_DIR / "corpus.json"
TFIDF_MATRIX_PATH = INDEX_DIR / "tfidf_matrix.npz"
TFIDF_VECTORIZER_PATH = INDEX_DIR / "tfidf_vectorizer.pkl"

CACHE_TTL_S = int(os.getenv("THAPARVERSE_CACHE_TTL_S", "3600"))

DEFAULT_ORIGINS = ",".join([
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://thaparverse.netlify.app",
])


def allowed_origins() -> list[str]:
    """Return explicitly configured browser origins for CORS."""
    configured = os.getenv("ALLOWED_ORIGINS", DEFAULT_ORIGINS)
    return [origin.strip() for origin in configured.split(",") if origin.strip()]
