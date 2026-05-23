"""
SQLite species behaviour database.
Loaded once at startup; all queries are synchronous (the DB fits in RAM).

Schema
------
species_behaviour(scientific_name PK, common_name, habitat JSON, perch,
                  diet, breeding_months JSON, iucn_status, population_trend, notes)
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)


@dataclass
class SpeciesBehaviourRow:
    scientific_name: str
    common_name: Optional[str]
    habitat: list[str]
    perch: Optional[str]
    diet: Optional[str]
    breeding_months: list[int]
    iucn_status: Optional[str]
    population_trend: Optional[str]
    notes: Optional[str]


_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS species_behaviour (
    scientific_name TEXT PRIMARY KEY,
    common_name     TEXT,
    habitat         TEXT DEFAULT '[]',
    perch           TEXT,
    diet            TEXT,
    breeding_months TEXT DEFAULT '[]',
    iucn_status     TEXT,
    population_trend TEXT,
    notes           TEXT
)
"""

_UPSERT_SQL = """
INSERT INTO species_behaviour
    (scientific_name, common_name, habitat, perch, diet,
     breeding_months, iucn_status, population_trend, notes)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(scientific_name) DO UPDATE SET
    common_name      = excluded.common_name,
    habitat          = excluded.habitat,
    perch            = excluded.perch,
    diet             = excluded.diet,
    breeding_months  = excluded.breeding_months,
    iucn_status      = excluded.iucn_status,
    population_trend = excluded.population_trend,
    notes            = excluded.notes
"""


class SpeciesDB:
    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_CREATE_SQL)
        self._conn.commit()

    def seed_from_json(self, json_path: str) -> int:
        with open(json_path, encoding="utf-8") as f:
            data: dict = json.load(f)

        rows = [
            (
                sci,
                entry.get("common_name"),
                json.dumps(entry.get("habitat", [])),
                entry.get("perch"),
                entry.get("diet"),
                json.dumps(entry.get("breeding_months", [])),
                entry.get("iucn_status"),
                entry.get("population_trend"),
                entry.get("notes"),
            )
            for sci, entry in data.items()
        ]
        self._conn.executemany(_UPSERT_SQL, rows)
        self._conn.commit()
        log.info(f"Seeded {len(rows)} species into species_behaviour DB")
        return len(rows)

    def get(self, scientific_name: str) -> Optional[SpeciesBehaviourRow]:
        row = self._conn.execute(
            "SELECT * FROM species_behaviour WHERE scientific_name = ?",
            (scientific_name,),
        ).fetchone()
        if row is None:
            return None
        return SpeciesBehaviourRow(
            scientific_name=row["scientific_name"],
            common_name=row["common_name"],
            habitat=json.loads(row["habitat"] or "[]"),
            perch=row["perch"],
            diet=row["diet"],
            breeding_months=json.loads(row["breeding_months"] or "[]"),
            iucn_status=row["iucn_status"],
            population_trend=row["population_trend"],
            notes=row["notes"],
        )

    def get_common_name(self, scientific_name: str) -> Optional[str]:
        row = self._conn.execute(
            "SELECT common_name FROM species_behaviour WHERE scientific_name = ?",
            (scientific_name,),
        ).fetchone()
        return row["common_name"] if row else None

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM species_behaviour").fetchone()[0]
