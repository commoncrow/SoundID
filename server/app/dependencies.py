"""FastAPI dependency helpers — inject shared resources from app.state."""

from __future__ import annotations

from fastapi import Request

from server.app.core.predictor import BirdPredictor
from server.app.db.corrections_db import CorrectionsDB
from server.app.db.species_db import SpeciesDB


def get_predictor(request: Request) -> BirdPredictor:
    return request.app.state.predictor  # type: ignore[no-any-return]


def get_species_db(request: Request) -> SpeciesDB:
    return request.app.state.species_db  # type: ignore[no-any-return]


def get_corrections_db(request: Request) -> CorrectionsDB:
    return request.app.state.corrections_db  # type: ignore[no-any-return]
