"""Bulk-import a CSV of professors & cabin locations into backend/data/faculty.json.

Expected CSV columns:
  name,department,building_id,building_name,floor,cabin,email,role,office_hours,specialization,aliases
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FACULTY_PATH = BASE_DIR / "data" / "faculty.json"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def import_csv(csv_path: Path, replace: bool = False) -> int:
    existing = [] if replace or not FACULTY_PATH.exists() else json.loads(FACULTY_PATH.read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in existing}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("name") or "").strip()
            if not name:
                continue
            fid = _slug(row.get("id") or name)
            aliases = [a.strip() for a in (row.get("aliases") or "").split("|") if a.strip()]
            by_id[fid] = {
                "id": fid,
                "name": name,
                "aliases": aliases,
                "role": (row.get("role") or "Faculty").strip(),
                "department": (row.get("department") or "").strip(),
                "building_id": (row.get("building_id") or "").strip(),
                "building_name": (row.get("building_name") or "").strip(),
                "floor": (row.get("floor") or "").strip(),
                "cabin": (row.get("cabin") or "").strip(),
                "email": (row.get("email") or "").strip(),
                "office_hours": (row.get("office_hours") or "").strip(),
                "specialization": (row.get("specialization") or "").strip(),
            }

    FACULTY_PATH.write_text(json.dumps(list(by_id.values()), indent=2, ensure_ascii=False), encoding="utf-8")
    return len(by_id)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/import_faculty_csv.py path/to/faculty.csv [--replace]")
        sys.exit(1)
    total = import_csv(Path(sys.argv[1]), replace="--replace" in sys.argv)
    print(f"Saved {total} faculty entries to {FACULTY_PATH}")
