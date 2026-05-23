"""
SQLite corrections table — stores user-submitted label corrections for model retraining.

Each row records what the model predicted vs. what the user says the correct species is.
These are exported as CSV for use in a future retraining run (fine-tuning phase).
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger(__name__)

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS corrections (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id       TEXT    NOT NULL,
    predicted_species TEXT   NOT NULL,
    correct_species  TEXT,
    confidence       REAL,
    audio_hash       TEXT,
    lat              REAL,
    lng              REAL,
    app_version      TEXT,
    created_at       TEXT    DEFAULT (datetime('now'))
)
"""

_INSERT_SQL = """
INSERT INTO corrections
    (session_id, predicted_species, correct_species, confidence,
     audio_hash, lat, lng, app_version)
VALUES (?, ?, ?, ?, ?, ?, ?, ?)
"""


@dataclass
class CorrectionRow:
    id: int
    session_id: str
    predicted_species: str
    correct_species: Optional[str]
    confidence: Optional[float]
    audio_hash: Optional[str]
    lat: Optional[float]
    lng: Optional[float]
    app_version: Optional[str]
    created_at: str


class CorrectionsDB:
    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_CREATE_SQL)
        self._conn.commit()
        log.info(f"Corrections DB ready ({db_path})")

    def insert(
        self,
        session_id: str,
        predicted_species: str,
        correct_species: Optional[str] = None,
        confidence: Optional[float] = None,
        audio_hash: Optional[str] = None,
        lat: Optional[float] = None,
        lng: Optional[float] = None,
        app_version: Optional[str] = None,
    ) -> int:
        cur = self._conn.execute(
            _INSERT_SQL,
            (session_id, predicted_species, correct_species, confidence,
             audio_hash, lat, lng, app_version),
        )
        self._conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM corrections").fetchone()[0]

    def stats(self) -> dict:
        total = self.count()
        by_species = self._conn.execute(
            """SELECT predicted_species, COUNT(*) AS n FROM corrections
               GROUP BY predicted_species ORDER BY n DESC LIMIT 20"""
        ).fetchall()
        unique_sessions = self._conn.execute(
            "SELECT COUNT(DISTINCT session_id) FROM corrections"
        ).fetchone()[0]
        return {
            "total": total,
            "unique_sessions": unique_sessions,
            "most_corrected": [
                {"species": r["predicted_species"], "count": r["n"]} for r in by_species
            ],
        }

    def export_csv(self) -> str:
        rows = self._conn.execute(
            "SELECT * FROM corrections ORDER BY created_at"
        ).fetchall()
        header = "id,session_id,predicted_species,correct_species,confidence,audio_hash,lat,lng,app_version,created_at"
        lines = [header]
        for r in rows:
            def _cell(v: object) -> str:
                if v is None:
                    return ""
                s = str(v)
                return f'"{s}"' if "," in s else s

            lines.append(",".join(
                _cell(r[k])
                for k in ["id", "session_id", "predicted_species", "correct_species",
                          "confidence", "audio_hash", "lat", "lng", "app_version", "created_at"]
            ))
        return "\n".join(lines)
