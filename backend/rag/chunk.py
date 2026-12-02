"""Heading-aware chunking with overlap for college regulations and notices."""

from __future__ import annotations

import re

TARGET_WORDS = 220
OVERLAP_WORDS = 50
MIN_CHUNK_WORDS = 20

_HEADING_PATTERNS = [
    re.compile(r"^\s*(\d+(?:\.\d+){0,3})[.)]?\s+([A-Z][^\n]{2,90})$"),
    re.compile(
        r"^\s*((?:SECTION|Section|CHAPTER|Chapter|ANNEXURE|Annexure|APPENDIX|Appendix|CLAUSE|Clause)"
        r"\s+[\dIVXA-Za-z.]+)[:.\s-]*(.{0,90})$"
    ),
    re.compile(r"^\s*()([A-Z][A-Z0-9 &(),.'/-]{6,80})\s*$"),
]

_CITATION_SIGNS = [
    re.compile(r"[A-Z]\.\s*[A-Z]?\.?\s*,"),
    re.compile(r"(?:19|20)\d{2}"),
    re.compile(r"(Press|Publishing|Publication|Wiley|Springer|McGraw|Pearson|Elsevier|Prentice|Cengage|Oxford Univ)"),
]


def _is_heading(line: str) -> str | None:
    s = line.strip()
    if not s or len(s) > 100:
        return None
    for pat in _HEADING_PATTERNS:
        m = pat.match(s)
        if m:
            label = f"{m.group(1)} {m.group(2)}".strip()
            if sum(bool(c.search(label)) for c in _CITATION_SIGNS) >= 2:
                return None
            if label.count(",") >= 3:
                return None
            return label
    return None


def _split_words(text: str, section: str, page: int) -> list[dict]:
    words = text.split()
    if not words:
        return []
    if len(words) <= TARGET_WORDS:
        return [{"text": text.strip(), "section": section, "page": page}]

    out: list[dict] = []
    step = max(1, TARGET_WORDS - OVERLAP_WORDS)
    for start in range(0, len(words), step):
        window = words[start:start + TARGET_WORDS]
        if len(window) < MIN_CHUNK_WORDS and out:
            break
        out.append({"text": " ".join(window), "section": section, "page": page})
        if start + TARGET_WORDS >= len(words):
            break
    return out


def chunk_pages(pages: list[tuple[int, str]]) -> list[dict]:
    """Split extracted (page, text) tuples into retrievable section chunks."""
    chunks: list[dict] = []
    current_section = ""
    buf: list[str] = []
    buf_page = 1

    def flush() -> None:
        nonlocal buf
        joined = "\n".join(buf).strip()
        buf = []
        if not joined or len(joined.split()) < MIN_CHUNK_WORDS:
            return
        chunks.extend(_split_words(joined, current_section, buf_page))

    for page_num, page_text in pages:
        for line in page_text.splitlines():
            heading = _is_heading(line)
            if heading:
                flush()
                current_section = heading
                buf_page = page_num
                buf.append(heading)
            else:
                if not buf:
                    buf_page = page_num
                buf.append(line)
    flush()
    return chunks
