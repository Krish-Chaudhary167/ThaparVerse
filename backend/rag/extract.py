"""Extract page-numbered text from PDF, TXT, MD, and HTML files."""

from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader


def extract_pdf(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number_1based, text), ...] for a PDF."""
    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((idx, text))
    return pages


def extract_html(path: Path) -> list[tuple[int, str]]:
    """Return stripped text from an HTML file as page 1."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return [(1, cleaned)] if cleaned else []


def extract(path: Path) -> list[tuple[int, str]]:
    """Dispatch document extraction by file extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        return [(1, text)] if text else []
    if suffix in {".html", ".htm"}:
        return extract_html(path)
    raise ValueError(f"Unsupported file type: {suffix}")
