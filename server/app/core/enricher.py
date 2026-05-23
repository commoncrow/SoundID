"""
Parallel enrichment pipeline for Phase 4 rich responses.

Given a list of bare Predictions, concurrently fetches:
  1. Behaviour data from SQLite (synchronous, instant)
  2. Location likelihood from eBird API (async, ~200ms)
  3. Media assets from Macaulay Library (async, ~300ms per type × 3 concurrent)

Total wall-time target: < 1 second (eBird + Macaulay in parallel, 3s hard timeout).

Usage:
    enriched = await enrich_predictions(predictions, db, settings, lat=12.97, lng=77.59)
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

import httpx

from server.app.core import ebird, macaulay
from server.app.db.species_db import SpeciesDB
from server.app.models.schemas import (
    LocationLikelihood,
    MediaAssets,
    RichPrediction,
    SpeciesBehaviour,
)

log = logging.getLogger(__name__)

_ENRICH_TIMEOUT_S = 3.0     # hard wall-time budget for the entire enrichment pass
_ENRICH_TOP_N = 3           # only enrich top-N predictions (rest get behaviour only)


async def _enrich_one(
    prediction_rank: int,
    scientific_name: str,
    confidence: float,
    common_name_fallback: Optional[str],
    db: SpeciesDB,
    http: httpx.AsyncClient,
    api_key: Optional[str],
    lat: Optional[float],
    lng: Optional[float],
) -> RichPrediction:
    # 1. Behaviour (synchronous DB lookup — microseconds)
    row = db.get(scientific_name)
    behaviour: Optional[SpeciesBehaviour] = None
    resolved_common_name = common_name_fallback
    if row:
        resolved_common_name = row.common_name or common_name_fallback
        behaviour = SpeciesBehaviour(
            habitat=row.habitat,
            perch=row.perch,
            diet=row.diet,
            breeding_months=row.breeding_months,
            iucn_status=row.iucn_status,
            population_trend=row.population_trend,
            notes=row.notes,
        )

    # 2. eBird + Macaulay (async, only for top-N and when API key available)
    location: Optional[LocationLikelihood] = None
    media: Optional[MediaAssets] = None

    if prediction_rank <= _ENRICH_TOP_N:
        species_code = ebird.taxonomy_code(scientific_name)
        tasks: list[asyncio.Task] = []

        if api_key and lat is not None and lng is not None:
            tasks.append(asyncio.create_task(
                ebird.species_frequency(scientific_name, lat, lng, api_key, http)
            ))
            tasks.append(asyncio.create_task(
                ebird.recent_observation_count(scientific_name, lat, lng, api_key, http)
            ))
        else:
            tasks.extend([asyncio.create_task(_noop(None)), asyncio.create_task(_noop(0))])

        if species_code:
            tasks.append(asyncio.create_task(macaulay.get_media(species_code, http)))
        else:
            tasks.append(asyncio.create_task(_noop({})))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        freq = results[0] if not isinstance(results[0], Exception) else None
        obs_count = results[1] if not isinstance(results[1], Exception) else 0
        media_dict = results[2] if not isinstance(results[2], Exception) else {}

        if freq is not None or (obs_count and obs_count > 0):
            location = LocationLikelihood(
                frequency=freq,
                recent_observations=obs_count or 0,
            )

        if media_dict:
            media = MediaAssets(
                photo_url=media_dict.get("photo_url"),
                photo_credit=media_dict.get("photo_credit"),
                audio_url=media_dict.get("audio_url"),
                video_url=media_dict.get("video_url"),
                catalog_url=media_dict.get("catalog_url"),
            )

    return RichPrediction(
        species=scientific_name,
        common_name=resolved_common_name,
        confidence=confidence,
        rank=prediction_rank,
        behaviour=behaviour,
        media=media,
        location=location,
    )


async def _noop(value):
    return value


async def enrich_predictions(
    predictions: list,          # list[Prediction]
    db: SpeciesDB,
    api_key: Optional[str],
    lat: Optional[float] = None,
    lng: Optional[float] = None,
) -> tuple[list[RichPrediction], float]:
    """
    Enrich all predictions in parallel within a hard timeout budget.
    Returns (rich_predictions, enrichment_ms).
    """
    t0 = time.perf_counter()

    async with httpx.AsyncClient(timeout=httpx.Timeout(4.0)) as http:
        tasks = [
            _enrich_one(
                p.rank, p.species, p.confidence, p.common_name,
                db, http, api_key, lat, lng,
            )
            for p in predictions
        ]
        try:
            results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=_ENRICH_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            log.warning("Enrichment timed out — returning partial results")
            results = []
            for p in predictions:
                row = db.get(p.species)
                beh = None
                cn = p.common_name
                if row:
                    cn = row.common_name or cn
                    beh = SpeciesBehaviour(
                        habitat=row.habitat, perch=row.perch, diet=row.diet,
                        breeding_months=row.breeding_months, iucn_status=row.iucn_status,
                        population_trend=row.population_trend, notes=row.notes,
                    )
                results.append(RichPrediction(
                    species=p.species, common_name=cn, confidence=p.confidence,
                    rank=p.rank, behaviour=beh, media=None, location=None,
                ))

    rich: list[RichPrediction] = []
    for r in results:
        if isinstance(r, Exception):
            log.warning(f"Enrichment task failed: {r}")
        else:
            rich.append(r)

    rich.sort(key=lambda x: x.rank)
    enrichment_ms = (time.perf_counter() - t0) * 1000.0
    return rich, enrichment_ms
