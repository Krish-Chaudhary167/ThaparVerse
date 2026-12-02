"""API and RAG integration tests for ThaparVerse backend."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

import ingest  # noqa: E402
import main  # noqa: E402
from rag import retrieve  # noqa: E402


def _ensure_index() -> None:
    if not retrieve.is_ready():
        ingest.run_ingest()


def test_health_and_faculty_list():
    _ensure_index()
    body = main.health_check()
    assert "running" in body["status"].lower()
    assert body["docs_indexed"] > 0
    assert body["faculty_entries"] >= 8

    fac = main.get_all_faculty()
    assert fac["count"] >= 8


def test_assistant_professor_cabin_lookup():
    _ensure_index()
    data = main.assistant(main.AssistantRequest(message="Where is Dr. Neeraj Kumar's cabin?"))
    assert data["mode"] == "faculty"
    assert data["intent"] == "FACULTY_CABIN"
    assert data["fly_to_id"] == "tan"
    assert "neeraj.kumar@thapar.edu" in data["answer"].lower()

    coe = main.assistant(main.AssistantRequest(message="Where is COE Examination Section office?"))
    assert coe["mode"] == "faculty"
    assert coe["fly_to_id"] == "directorate"
    assert coe["fly_to_floor"] == 1


def test_assistant_campus_building_flyto():
    _ensure_index()
    data = main.assistant(main.AssistantRequest(message="Where is Nava Nalanda Library?"))
    assert data["mode"] == "campus"
    assert data["fly_to_id"] == "library"


def test_assistant_document_rag_and_out_of_scope_refusal():
    _ensure_index()
    data = main.assistant(main.AssistantRequest(message="What is the minimum attendance requirement?"))
    assert data["mode"] == "docs"
    assert data["confidence"] in {"high", "low"}
    assert "75" in data["answer"]
    assert len(data["sources"]) > 0

    oos = main.assistant(main.AssistantRequest(message="Who will win the IPL cricket match tonight?"))
    assert oos["confidence"] == "out_of_scope"


def test_numeral_expansion_and_search_endpoint():
    variants = retrieve.expand_query("courses in 5th semester")
    assert any("V" in v for v in variants)

    res = main.search(main.SearchRequest(query="hostel"))
    assert res["matched"] is True


def test_hostel_m_fee_query_and_flyto():
    _ensure_index()
    data = main.assistant(main.AssistantRequest(message="tell me fees of m hostel"))
    assert data["mode"] == "docs"
    assert data["fly_to_id"] == "anantam"
    assert "68,500" in data["answer"] or "Hostel-M" in data["answer"]
