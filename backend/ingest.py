"""Build the hybrid retrieval index from TIET PDFs, verified FAQs, locations, and faculty."""

from __future__ import annotations

import json
import sys

from config import DOCUMENTS_DIR, FACULTY_PATH, FAQ_PATH, LOCATIONS_PATH
from rag.chunk import chunk_pages
from rag.extract import extract
from rag.index import build
from rag.retrieve import reset_cache

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}


def load_manifest() -> dict[str, dict]:
    manifest_path = DOCUMENTS_DIR / "manifest.json"
    if not manifest_path.exists():
        return {}
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {e["file"]: e for e in entries}


def collect_document_chunks() -> list[dict]:
    manifest = load_manifest()
    chunks: list[dict] = []
    if not DOCUMENTS_DIR.exists():
        return chunks

    files = sorted(p for p in DOCUMENTS_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
    for path in files:
        entry = manifest.get(path.name) or {
            "title": path.stem.replace("_", " "),
            "doc_type": "document",
        }
        try:
            pages = extract(path)
        except Exception as exc:  # noqa: BLE001
            print(f"  !! {path.name}: extraction failed ({exc}) — skipping")
            continue

        doc_chunks = chunk_pages(pages)
        doc_id = entry.get("id") or path.stem.lower().replace(" ", "-")
        for c in doc_chunks:
            chunks.append({
                **c,
                "doc_id": doc_id,
                "title": entry.get("title", path.stem),
                "doc_type": entry.get("doc_type", "document"),
                "department": entry.get("department", ""),
                "effective_date": entry.get("effective_date", ""),
                "valid_until": entry.get("valid_until", ""),
                "authority": entry.get("authority", ""),
                "source_url": entry.get("source_url", ""),
                "source_file": path.name,
            })
        print(f"  + {path.name}: {len(pages)} pages -> {len(doc_chunks)} chunks")
    return chunks


def collect_faq_chunks(include_unverified: bool = False) -> list[dict]:
    if not FAQ_PATH.exists():
        return []
    faqs = json.loads(FAQ_PATH.read_text(encoding="utf-8"))
    chunks: list[dict] = []
    for faq in faqs:
        if not faq.get("verified") and not include_unverified:
            continue
        chunks.append({
            "text": f"Question: {faq['question']}\nAnswer: {faq['answer']}",
            "section": faq["question"],
            "page": 1,
            "doc_id": faq["id"],
            "title": faq.get("title", "Verified Student FAQ"),
            "doc_type": "faq",
            "department": faq.get("department", ""),
            "effective_date": faq.get("verified_on", ""),
            "valid_until": faq.get("valid_until", ""),
            "authority": faq.get("source", ""),
            "source_url": faq.get("source_url", ""),
            "source_file": "faqs.json",
        })
    print(f"  + faqs.json: {len(chunks)} verified entries")
    return chunks


def collect_location_chunks() -> list[dict]:
    if not LOCATIONS_PATH.exists():
        return []
    locs = json.loads(LOCATIONS_PATH.read_text(encoding="utf-8"))
    chunks: list[dict] = []
    for loc in locs:
        extra = loc.get("extra", {})
        tags = ", ".join(extra.get("tags", []))
        text = (
            f"{loc['name']} ({loc['type']}): {loc['description']} "
            f"Floors: {extra.get('floors', 'N/A')}. "
            f"Facilities: {tags or 'Campus facility'}."
        )
        chunks.append({
            "text": text,
            "section": loc["name"],
            "page": 1,
            "doc_id": f"loc-{loc['id']}",
            "title": f"Campus Building: {loc['name']}",
            "doc_type": "campus_location",
            "department": loc["type"],
            "effective_date": "",
            "valid_until": "",
            "authority": "ThaparVerse 3D Map",
            "source_url": "",
            "source_file": "locations.json",
        })
    print(f"  + locations.json: {len(chunks)} campus buildings")
    return chunks


def collect_faculty_chunks() -> list[dict]:
    if not FACULTY_PATH.exists():
        return []
    records = json.loads(FACULTY_PATH.read_text(encoding="utf-8"))
    chunks: list[dict] = []
    for rec in records:
        text = (
            f"{rec['name']} — {rec.get('role', 'Faculty')} in {rec.get('department', 'TIET')}. "
            f"Building: {rec.get('building_name', '')} (ID: {rec.get('building_id', '')}), "
            f"Floor: {rec.get('floor', 'N/A')}, Cabin/Room: {rec.get('cabin', 'N/A')}. "
            f"Email: {rec.get('email', 'N/A')}. Office hours: {rec.get('office_hours', 'N/A')}."
        )
        chunks.append({
            "text": text,
            "section": rec["name"],
            "page": 1,
            "doc_id": f"faculty-{rec['id']}",
            "title": f"Faculty Directory: {rec['name']}",
            "doc_type": "faculty",
            "department": rec.get("department", ""),
            "effective_date": "",
            "valid_until": "",
            "authority": "Department Directory",
            "source_url": "",
            "source_file": "faculty.json",
        })
    print(f"  + faculty.json: {len(chunks)} faculty/office entries")
    return chunks


def run_ingest(include_unverified: bool = False) -> int:
    chunks = (
        collect_document_chunks()
        + collect_faq_chunks(include_unverified)
        + collect_location_chunks()
        + collect_faculty_chunks()
    )
    count = build(chunks)
    reset_cache()
    return count


def main() -> None:
    include_unverified = "--include-unverified" in sys.argv
    print("Building ThaparVerse hybrid index...")
    count = run_ingest(include_unverified=include_unverified)
    print(f"Done. Indexed {count} chunks into index_store/.")


if __name__ == "__main__":
    main()
