"""Faculty and professor cabin directory search with 3D building resolution."""

from __future__ import annotations

import json
import re
from pathlib import Path

from config import FACULTY_PATH

_faculty: list[dict] | None = None
_mtime: int = -1

_STOPWORDS = {
    "where", "is", "the", "cabin", "office", "room", "floor", "block",
    "building", "of", "dr", "prof", "professor", "sir", "mam", "maam",
    "find", "locate", "tell", "me", "about", "email", "contact", "in", "which",
}


def _load() -> list[dict]:
    global _faculty, _mtime
    path = Path(FACULTY_PATH)
    if not path.exists():
        _faculty, _mtime = [], -1
        return []
    mtime = path.stat().st_mtime_ns
    if _faculty is not None and mtime == _mtime:
        return _faculty
    _faculty = json.loads(path.read_text(encoding="utf-8"))
    _mtime = mtime
    return _faculty


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS and len(t) >= 2}


def list_faculty() -> list[dict]:
    return list(_load())


def search_faculty(query: str, top_k: int = 5) -> list[dict]:
    """Find matching faculty/office records by name, alias, department, or cabin."""
    records = _load()
    if not records:
        return []

    q_lower = query.strip().lower()
    q_tokens = _tokens(query)
    scored: list[tuple[float, dict]] = []

    for rec in records:
        score = 0.0
        name = rec.get("name", "")
        aliases = rec.get("aliases", [])
        hay_names = [name, *aliases]

        for candidate in hay_names:
            c_lower = candidate.lower().strip()
            if not c_lower:
                continue
            if c_lower == q_lower:
                score = max(score, 3.0)
            elif c_lower in q_lower or (len(q_lower) >= 4 and q_lower in c_lower):
                score = max(score, 2.0)

        rec_text = " ".join([
            name,
            *aliases,
            rec.get("department", ""),
            rec.get("role", ""),
            rec.get("cabin", ""),
            rec.get("building_name", ""),
            rec.get("specialization", ""),
        ])
        rec_tokens = _tokens(rec_text)
        name_tokens = _tokens(" ".join(hay_names))
        name_overlap = len(q_tokens & name_tokens)
        all_overlap = len(q_tokens & rec_tokens)

        if name_overlap:
            score += 0.9 * (name_overlap / max(1, len(name_tokens))) + 0.25 * name_overlap
        if all_overlap:
            score += 0.2 * all_overlap

        if score >= 0.45:
            scored.append((score, {**rec, "match_score": round(score, 3)}))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:top_k]]
