"""
BirdID FastAPI application entry point — v0.3.0

Startup: loads ONNX model, seeds SQLite species DB, pre-warms eBird taxonomy,
         initialises corrections DB.
Routes:
  GET  /health              liveness + DB stats
  POST /identify            clip upload → top-k predictions (+ optional enrichment)
  WS   /stream              real-time mic streaming
  POST /corrections         user correction feedback
  GET  /corrections/stats   correction statistics
  GET  /corrections/export  corrections CSV download

Run locally (from project root):
    uvicorn server.app.main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from server.app.config import get_settings
from server.app.core import ebird as ebird_client
from server.app.core.predictor import BirdPredictor
from server.app.db.corrections_db import CorrectionsDB
from server.app.db.species_db import SpeciesDB
from server.app.models.schemas import HealthResponse
from server.app.routers import corrections, identify, stream
from server.app.routers.corrections import _set_export_token

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _load_species(path: str) -> list[str]:
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()

    # --- ONNX model ---
    model_path = Path(settings.onnx_model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"ONNX model not found: {model_path}\n"
            "Run: python ml/inference/export.py --checkpoint models/best.pt --formats onnx"
        )
    species = _load_species(settings.species_list_path)
    app.state.predictor = BirdPredictor(
        onnx_path=str(model_path),
        species_list=species,
        top_k=settings.top_k,
    )
    log.info(f"ONNX model ready — {len(species)} species")

    # --- Species behaviour DB ---
    db = SpeciesDB(settings.species_db_path)
    json_path = Path(settings.species_behaviour_json)
    if json_path.exists():
        n = db.seed_from_json(str(json_path))
        log.info(f"Species DB seeded: {n} rows")
    else:
        log.warning(f"Species behaviour JSON not found: {json_path}")
    app.state.species_db = db

    # --- Corrections DB ---
    corrections_path = os.environ.get("BIRDID_CORRECTIONS_DB_PATH", ":memory:")
    app.state.corrections_db = CorrectionsDB(corrections_path)

    # Wire export token from env
    export_token = os.environ.get("BIRDID_EXPORT_TOKEN", "")
    _set_export_token(export_token)

    # --- eBird taxonomy pre-warm ---
    if settings.ebird_api_key:
        async def _prewarm():
            async with httpx.AsyncClient() as http:
                await ebird_client._ensure_taxonomy(settings.ebird_api_key, http)
        asyncio.create_task(_prewarm())
        log.info("eBird taxonomy pre-warm started")
    else:
        log.info("No BIRDID_EBIRD_API_KEY — eBird enrichment disabled")

    log.info("BirdID server v0.3.0 ready")
    yield
    log.info("BirdID server shutting down")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="BirdID API",
        description=(
            "Bird call identification for Karnataka, India (~80 species).\n\n"
            "**Phase 3** REST + WebSocket inference · "
            "**Phase 4** eBird, Macaulay Library, species behaviour · "
            "**Phase 5** User corrections feedback loop"
        ),
        version="0.3.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(identify.router, tags=["identification"])
    app.include_router(stream.router, tags=["streaming"])
    app.include_router(corrections.router)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        predictor: BirdPredictor = app.state.predictor
        sdb: SpeciesDB = app.state.species_db
        cdb: CorrectionsDB = app.state.corrections_db
        return HealthResponse(
            status="ok",
            model_loaded=True,
            species_count=len(predictor.species),
            species_in_db=sdb.count(),
            corrections_total=cdb.count(),
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    s = get_settings()
    uvicorn.run("server.app.main:app", host=s.host, port=s.port, reload=False)
