"""
POST /identify — upload an audio clip, get top-k species predictions.

Query params:
  enrich  bool  (default false) — include eBird likelihood, Macaulay media, behaviour notes
  lat     float — decimal latitude for eBird location scoring
  lng     float — decimal longitude for eBird location scoring

Returns IdentifyResponse when enrich=false, RichIdentifyResponse when enrich=true.
"""

from __future__ import annotations

import logging
import time
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

from server.app.config import get_audio_config, get_settings
from server.app.core.audio import audio_to_batch, load_audio
from server.app.core.enricher import enrich_predictions
from server.app.core.noise_gate import NoiseGate
from server.app.core.predictor import BirdPredictor
from server.app.db.species_db import SpeciesDB
from server.app.dependencies import get_predictor, get_species_db
from server.app.models.schemas import (
    ErrorResponse,
    IdentifyResponse,
    RichIdentifyResponse,
)

log = logging.getLogger(__name__)
router = APIRouter()

_MAX_BYTES = 50 * 1024 * 1024
_MIN_DURATION_S = 0.5
_ALLOWED_TYPES = {
    "audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav",
    "audio/flac", "audio/ogg", "audio/mp4", "audio/aac",
    "application/octet-stream",
}


@router.post(
    "/identify",
    responses={
        200: {"description": "IdentifyResponse or RichIdentifyResponse (when enrich=true)"},
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Identify bird species from an uploaded audio clip",
)
async def identify(
    file: Annotated[UploadFile, File(description="Audio file (mp3/wav/flac/ogg/m4a, max 50 MB)")],
    enrich: bool = Query(False, description="Return rich response with eBird, Macaulay & behaviour data"),
    lat: Optional[float] = Query(None, description="Decimal latitude for location-aware scoring"),
    lng: Optional[float] = Query(None, description="Decimal longitude for location-aware scoring"),
    predictor: BirdPredictor = Depends(get_predictor),
    species_db: SpeciesDB = Depends(get_species_db),
) -> JSONResponse:
    settings = get_settings()
    audio_cfg = get_audio_config()

    ct = file.content_type or "application/octet-stream"
    if ct not in _ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported content type: {ct}")

    data = await file.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 50 MB limit")

    try:
        audio = load_audio(data, target_sr=audio_cfg["sample_rate"])
    except Exception as exc:
        log.warning(f"Audio decode failed: {exc}")
        raise HTTPException(status_code=422, detail=f"Could not decode audio: {exc}") from exc

    duration_s = len(audio) / audio_cfg["sample_rate"]
    if duration_s < _MIN_DURATION_S:
        raise HTTPException(status_code=422, detail=f"Audio too short (min {_MIN_DURATION_S}s)")

    noise_gate = NoiseGate(
        sample_rate=audio_cfg["sample_rate"],
        rms_threshold_db=settings.noise_gate_rms_db,
        vad_aggressiveness=settings.vad_aggressiveness,
    )

    batch, segments_processed = audio_to_batch(audio, audio_cfg, noise_gate)

    if segments_processed == 0:
        empty: dict = {
            "predictions": [],
            "duration_s": round(duration_s, 2),
            "segments_processed": 0,
            "inference_ms": 0.0,
        }
        if enrich:
            empty["enrichment_ms"] = 0.0
            empty["location_used"] = None
        return JSONResponse(empty)

    predictions, inference_ms = predictor.predict_aggregate(batch)

    # Populate common names from DB for base response
    for p in predictions:
        if p.common_name is None:
            p.common_name = species_db.get_common_name(p.species)

    if predictions:
        log.info(
            f"identify file={file.filename!r} dur={duration_s:.1f}s "
            f"segs={segments_processed} top1={predictions[0].species} "
            f"conf={predictions[0].confidence:.3f} inf={inference_ms:.1f}ms"
            + (f" lat={lat:.3f} lng={lng:.3f}" if lat and lng else "")
            + (" [enrich]" if enrich else "")
        )

    if not enrich:
        return JSONResponse(
            IdentifyResponse(
                predictions=predictions,
                duration_s=round(duration_s, 2),
                segments_processed=segments_processed,
                inference_ms=round(inference_ms, 1),
            ).model_dump()
        )

    # Rich enrichment path
    rich_predictions, enrichment_ms = await enrich_predictions(
        predictions,
        db=species_db,
        api_key=settings.ebird_api_key,
        lat=lat,
        lng=lng,
    )

    return JSONResponse(
        RichIdentifyResponse(
            predictions=rich_predictions,
            duration_s=round(duration_s, 2),
            segments_processed=segments_processed,
            inference_ms=round(inference_ms, 1),
            enrichment_ms=round(enrichment_ms, 1),
            location_used=(lat, lng) if lat is not None and lng is not None else None,
        ).model_dump()
    )
