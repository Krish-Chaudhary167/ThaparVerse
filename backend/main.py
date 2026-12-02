"""FastAPI backend for ThaparVerse: unified /assistant, /faculty, /search, /chat, and /ask."""

from __future__ import annotations

import json
import re
import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, conint, constr

from config import CONTACTS_PATH, CORPUS_PATH, allowed_origins
from rag import answer as _answer
from rag import faculty as _faculty
from rag import intent as _intent
from rag import locations as _locations
from rag import retrieve as _retrieve
from rag.cache import ResponseCache, corpus_signature, make_cache_key

app = FastAPI(title="ThaparVerse AI Backend", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins(),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

_CONTACTS = json.loads(CONTACTS_PATH.read_text(encoding="utf-8")) if CONTACTS_PATH.exists() else {}
_response_cache = ResponseCache()


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: constr(strip_whitespace=True, min_length=1, max_length=1000)


class SearchRequest(BaseModel):
    query: constr(strip_whitespace=True, min_length=2, max_length=300)
    top_k: conint(ge=1, le=20) = 3


class ChatRequest(BaseModel):
    message: constr(strip_whitespace=True, min_length=2, max_length=300)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=10)


class AskRequest(BaseModel):
    question: constr(strip_whitespace=True, min_length=2, max_length=500)
    top_k: conint(ge=1, le=20) = 5
    debug: bool = False
    history: list[HistoryTurn] = Field(default_factory=list, max_length=10)


class AssistantRequest(BaseModel):
    message: constr(strip_whitespace=True, min_length=2, max_length=500)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=10)


class FacultySearchRequest(BaseModel):
    query: constr(strip_whitespace=True, min_length=2, max_length=200)
    top_k: conint(ge=1, le=20) = 5


@app.get("/")
def health_check():
    return {
        "status": "ThaparVerse AI backend is running",
        "docs_indexed": _retrieve.corpus_count(),
        "faculty_entries": len(_faculty.list_faculty()),
    }


@app.get("/faculty")
def get_all_faculty():
    records = _faculty.list_faculty()
    return {"count": len(records), "faculty": records}


@app.post("/faculty")
def query_faculty(req: FacultySearchRequest):
    matches = _faculty.search_faculty(req.query, top_k=req.top_k)
    return {"query": req.query, "results": matches, "matched": bool(matches)}


@app.post("/search")
def search(req: SearchRequest):
    matches = _locations.search_locations(req.query, top_k=req.top_k)
    return {"query": req.query, "results": matches, "matched": bool(matches)}


@app.post("/chat")
def chat(req: ChatRequest):
    history_dicts = [t.model_dump() for t in req.history]
    effective_query = _answer.contextualize_query(req.message, history_dicts)
    matches = _locations.search_locations(effective_query, top_k=3)
    if not matches:
        return {
            "message": req.message,
            "answer": "I couldn't match a specific campus building to that query. Try a building name like Library, TAN Complex, COS, Kravings, or a hostel.",
            "sources": [],
            "fly_to_id": None,
            "cached": False,
        }

    context = "\n".join(f"- {m['name']} ({m['type']}): {m['description']}" for m in matches)
    history_block = _answer.format_history(history_dicts)
    prompt = (
        "You are the ThaparVerse 3D campus assistant. Answer concisely using ONLY the campus locations below.\n\n"
        f"Locations:\n{context}\n\n"
        + (f"Recent conversation:\n{history_block}\n\n" if history_block else "")
        + f"Question: {req.message}"
    )
    text, _model = _answer.generate_text(prompt)
    if not text:
        top = matches[0]
        text = f"{top['name']} ({top['type']}): {top['description']}"

    return {
        "message": req.message,
        "answer": text,
        "sources": [m["name"] for m in matches],
        "fly_to_id": matches[0]["id"],
        "fly_to_name": matches[0]["name"],
        "cached": False,
    }


def _format_sources(hits: list[dict]) -> list[dict]:
    seen: set[tuple[str, int]] = set()
    sources: list[dict] = []
    for i, h in enumerate(hits, start=1):
        key = (h.get("title", ""), int(h.get("page", 1)))
        if key in seen:
            continue
        seen.add(key)
        sources.append({
            "n": i,
            "title": h.get("title", ""),
            "section": h.get("section", ""),
            "page": h.get("page", 1),
            "doc_type": h.get("doc_type", ""),
            "date": h.get("effective_date", ""),
            "expired": h.get("expired", False),
            "source_url": h.get("source_url", ""),
            "source_file": h.get("source_file", ""),
            "similarity": round(h.get("similarity", 0.0), 3),
        })
    return sources[:3]


@app.post("/ask")
def ask(req: AskRequest):
    started = time.perf_counter()

    def _elapsed() -> int:
        return round((time.perf_counter() - started) * 1000)

    history_dicts = [t.model_dump() for t in req.history]
    cache_key = make_cache_key(
        "ask",
        req.question,
        history_dicts,
        extra=f"k={req.top_k}:{corpus_signature(CORPUS_PATH)}",
    )
    if not req.debug:
        cached = _response_cache.get(cache_key)
        if cached is not None:
            cached["cached"] = True
            cached["latency_ms"] = _elapsed()
            return cached

    effective_query = _answer.contextualize_query(req.question, history_dicts)
    category, category_confidence = _intent.classify(effective_query)
    result = _retrieve.retrieve(effective_query, k=req.top_k)
    contact = _CONTACTS.get(category, _CONTACTS.get("GENERAL", {}))

    out_of_scope = category == "GENERAL" and result["confidence"] != "high"
    if out_of_scope or result["confidence"] in {"none", "empty_index"}:
        if result["confidence"] == "empty_index":
            reason = "The document index is empty — run `python ingest.py` in backend/."
        elif out_of_scope:
            reason = (
                "I answer questions about Thapar University's campus buildings, professor cabins, "
                "and official academic/hostel/fee procedures. That question looks outside TIET scope."
            )
        else:
            reason = "I couldn't find a matching answer in the indexed official documents."
        return {
            "question": req.question,
            "answer": reason if out_of_scope else (
                f"{reason}\n\nFor {category.replace('_', ' ').lower()} queries, contact "
                f"{contact.get('office', 'the Student Help Desk')}."
            ),
            "confidence": "out_of_scope" if out_of_scope else "none",
            "grounded": False,
            "intent": category,
            "sources": [],
            "escalation": contact,
            "cached": False,
            "latency_ms": _elapsed(),
        }

    generated = _answer.generate(req.question, result["hits"], history=history_dicts)
    response = {
        "question": req.question,
        "answer": generated["text"],
        "confidence": result["confidence"],
        "grounded": generated["grounded"],
        "intent": category,
        "sources": _format_sources(result["hits"]),
        "escalation": contact if result["confidence"] == "low" else None,
        "cached": False,
        "latency_ms": _elapsed(),
    }
    if generated["model"] is not None:
        _response_cache.set(cache_key, response)
    if req.debug:
        response["debug"] = {
            "effective_query": effective_query,
            "intent_confidence": category_confidence,
            "top_similarity": result["top_similarity"],
            "model": generated["model"],
        }
    return response


@app.get("/ask/status")
def ask_status():
    ready = _retrieve.is_ready()
    return {
        "index_ready": ready,
        "chunks": _retrieve.corpus_count(),
        "hint": None if ready else "Run: python ingest.py",
    }


def _format_faculty_reply(records: list[dict]) -> str:
    top = records[0]
    lines = [
        f"{top['name']} — {top.get('role', 'Faculty')} ({top.get('department', 'TIET')})",
        f"• Building: {top.get('building_name', 'Campus')} | Floor: {top.get('floor', 'N/A')} | Cabin: {top.get('cabin', 'N/A')}",
    ]
    if top.get("email"):
        lines.append(f"• Email: {top['email']}")
    if top.get("office_hours"):
        lines.append(f"• Office hours: {top['office_hours']}")
    if len(records) > 1:
        others = ", ".join(f"{r['name']} ({r.get('cabin', r.get('building_name', ''))})" for r in records[1:3])
        lines.append(f"\nOther close matches: {others}")
    return "\n".join(lines)


def _parse_floor_index(record: dict) -> int | None:
    text = f"{record.get('floor', '')} {record.get('cabin', '')}".lower()
    if "ground" in text or "level 00" in text:
        return 0
    m = re.search(r"\b([0-9]+)(?:st|nd|rd|th)?\s*floor\b|\bfloor\s*([0-9]+)\b", text)
    if m:
        return int(m.group(1) or m.group(2))
    return None


@app.post("/assistant")
def assistant(req: AssistantRequest):
    """Unified endpoint for the 3D frontend: handles faculty cabins, campus buildings, and TIET docs."""
    started = time.perf_counter()

    def _elapsed() -> int:
        return round((time.perf_counter() - started) * 1000)

    history_dicts = [t.model_dump() for t in req.history]
    effective_query = _answer.contextualize_query(req.message, history_dicts)
    category, _ = _intent.classify(effective_query)

    if re.match(r"^\s*(hi|hello|hey|namaste|sat sri akal)\b[!.\s]*$", req.message, re.I):
        return {
            "mode": "assistant",
            "answer": "Hey! Ask me where a professor's cabin is, ask me to locate any of the 52 campus buildings, or ask about TIET attendance, leave, exams, hostels, fees, and scholarships.",
            "confidence": "high",
            "intent": "CAMPUS",
            "fly_to_id": None,
            "sources": [],
            "latency_ms": _elapsed(),
        }

    # 1. Professor / Cabin / Office lookup
    faculty_hits = _faculty.search_faculty(effective_query, top_k=3)
    if faculty_hits and (category == "FACULTY_CABIN" or faculty_hits[0]["match_score"] >= 1.2):
        top_fac = faculty_hits[0]
        return {
            "mode": "faculty",
            "answer": _format_faculty_reply(faculty_hits),
            "confidence": "high",
            "intent": "FACULTY_CABIN",
            "fly_to_id": top_fac.get("building_id"),
            "fly_to_name": top_fac.get("building_name"),
            "fly_to_floor": _parse_floor_index(top_fac),
            "faculty": faculty_hits,
            "sources": [],
            "escalation": None,
            "latency_ms": _elapsed(),
        }

    if category == "FACULTY_CABIN" and not faculty_hits:
        return {
            "mode": "faculty",
            "answer": (
                "I couldn't find that professor in the faculty cabin directory (`backend/data/faculty.json`) yet. "
                "Please check with the respective Department Head Office or add their cabin details to `data/faculty.json` "
                "(or import a CSV via `scripts/import_faculty_csv.py`)."
            ),
            "confidence": "none",
            "intent": "FACULTY_CABIN",
            "fly_to_id": None,
            "sources": [],
            "escalation": _CONTACTS.get("FACULTY"),
            "latency_ms": _elapsed(),
        }

    # 2. Campus building / location lookup (when query explicitly targets a building or CAMPUS intent)
    doc_intents = {
        "ATTENDANCE", "LEAVE", "EXAMINATIONS", "FEES", "HOSTEL", "SCHOLARSHIP",
        "ELECTIVES", "COURSE_REGISTRATION", "ACADEMICS", "ADMINISTRATION",
    }
    loc_hits = _locations.search_locations(effective_query, top_k=3, min_score=0.28)
    asks_where = bool(re.search(r"\b(where|location|locate|find|show|fly|directions?|map)\b", effective_query, re.I))
    if loc_hits and (category == "CAMPUS" or (loc_hits[0]["score"] >= 0.85 and (category not in doc_intents or asks_where))):
        top_loc = loc_hits[0]
        reply = chat(ChatRequest(message=req.message, history=req.history))
        return {
            "mode": "campus",
            "answer": reply["answer"],
            "confidence": "high",
            "intent": "CAMPUS",
            "fly_to_id": top_loc["id"],
            "fly_to_name": top_loc["name"],
            "sources": [],
            "latency_ms": _elapsed(),
        }

    # 3. Official TIET document RAG (/ask)
    ask_res = ask(AskRequest(question=req.message, top_k=5, history=req.history))
    fly_id = loc_hits[0]["id"] if loc_hits else None
    fly_name = loc_hits[0]["name"] if loc_hits else None
    return {
        "mode": "docs",
        "answer": ask_res["answer"],
        "confidence": ask_res["confidence"],
        "intent": ask_res["intent"],
        "fly_to_id": fly_id,
        "fly_to_name": fly_name,
        "sources": ask_res["sources"],
        "escalation": ask_res.get("escalation"),
        "latency_ms": _elapsed(),
    }
