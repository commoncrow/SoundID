"""
User correction feedback loop.

POST /corrections         Submit a label correction (wrong prediction → right species).
GET  /corrections/stats   Aggregated correction statistics.
GET  /corrections/export  Download all corrections as CSV (for retraining).
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import PlainTextResponse

from server.app.db.corrections_db import CorrectionsDB
from server.app.dependencies import get_corrections_db
from server.app.models.schemas import (
    CorrectionRequest,
    CorrectionResponse,
    CorrectionStats,
)

log = logging.getLogger(__name__)
router = APIRouter(prefix="/corrections", tags=["feedback"])

# Simple token gate for the export endpoint — set via BIRDID_EXPORT_TOKEN env var
# Empty string = no auth (dev mode)
_EXPORT_TOKEN: str = ""


def _set_export_token(token: str) -> None:
    global _EXPORT_TOKEN
    _EXPORT_TOKEN = token


@router.post("", response_model=CorrectionResponse, summary="Submit a label correction")
async def submit_correction(
    body: CorrectionRequest,
    db: CorrectionsDB = Depends(get_corrections_db),
) -> CorrectionResponse:
    # Stable session ID from client-supplied identifier or auto-generated
    session_id = body.session_id or str(uuid.uuid4())

    # Hash audio bytes if provided (for deduplication in retraining pipeline)
    audio_hash: Optional[str] = None
    if body.audio_b64:
        import base64
        try:
            raw = base64.b64decode(body.audio_b64)
            audio_hash = hashlib.sha256(raw).hexdigest()[:16]
        except Exception:
            pass

    row_id = db.insert(
        session_id=session_id,
        predicted_species=body.predicted_species,
        correct_species=body.correct_species,
        confidence=body.confidence,
        audio_hash=audio_hash,
        lat=body.lat,
        lng=body.lng,
        app_version=body.app_version,
    )

    log.info(
        f"correction #{row_id}: "
        f"{body.predicted_species!r} -> {body.correct_species!r} "
        f"(conf={f'{body.confidence:.2f}' if body.confidence is not None else 'n/a'})"
    )

    return CorrectionResponse(id=row_id, session_id=session_id, accepted=True)


@router.get("/stats", response_model=CorrectionStats, summary="Correction statistics")
async def correction_stats(
    db: CorrectionsDB = Depends(get_corrections_db),
) -> CorrectionStats:
    data = db.stats()
    return CorrectionStats(**data)


@router.get(
    "/export",
    response_class=PlainTextResponse,
    summary="Download all corrections as CSV",
    description="Protected by BIRDID_EXPORT_TOKEN if set.",
)
async def export_corrections(
    authorization: Optional[str] = Header(None),
    db: CorrectionsDB = Depends(get_corrections_db),
) -> str:
    if _EXPORT_TOKEN:
        token = (authorization or "").removeprefix("Bearer ").strip()
        if token != _EXPORT_TOKEN:
            raise HTTPException(status_code=401, detail="Invalid or missing export token")
    csv = db.export_csv()
    return PlainTextResponse(
        content=csv,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=birdid_corrections.csv"},
    )
