"""
Async eBird API v2 client.

Provides:
  - nearby_species(lat, lng) → {species_code: frequency_pct} for recent local obs
  - taxonomy_code(scientific_name) → eBird species code string

Caching: in-process TTL cache.
  - Taxonomy: cached permanently (loaded once at startup)
  - Nearby observations: 1-hour TTL (eBird data is updated daily)

eBird API key: set BIRDID_EBIRD_API_KEY in environment or .env
Rate limit: 10 000 req/day for free tier. Nearby lookups are batched per location.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

import httpx

log = logging.getLogger(__name__)

_EBIRD_BASE = "https://api.ebird.org/v2"
_TAXONOMY_URL = f"{_EBIRD_BASE}/ref/taxonomy/ebird"
_NEARBY_URL = f"{_EBIRD_BASE}/data/obs/geo/recent"

# {scientific_name_lower → ebird_code}
_taxonomy_cache: dict[str, str] = {}
_taxonomy_loaded = False
_taxonomy_lock = asyncio.Lock()

# {(lat_bucket, lng_bucket) → (timestamp, {species_code: count})}
_nearby_cache: dict[tuple[int, int], tuple[float, dict[str, int]]] = {}
_NEARBY_TTL_S = 3600.0
_BUCKET_DEG = 0.5   # ~55km — group nearby locations to share cache entries


async def _ensure_taxonomy(api_key: str, client: httpx.AsyncClient) -> None:
    global _taxonomy_loaded
    async with _taxonomy_lock:
        if _taxonomy_loaded:
            return
        try:
            resp = await client.get(
                _TAXONOMY_URL,
                params={"fmt": "json", "locale": "en"},
                headers={"X-eBirdApiToken": api_key},
                timeout=15.0,
            )
            resp.raise_for_status()
            for entry in resp.json():
                sci = entry.get("sciName", "").lower().strip()
                code = entry.get("speciesCode", "")
                if sci and code:
                    _taxonomy_cache[sci] = code
            _taxonomy_loaded = True
            log.info(f"eBird taxonomy loaded: {len(_taxonomy_cache)} species")
        except Exception as exc:
            log.warning(f"Failed to load eBird taxonomy: {exc}")


def taxonomy_code(scientific_name: str) -> Optional[str]:
    """Look up eBird species code from the pre-loaded taxonomy cache."""
    return _taxonomy_cache.get(scientific_name.lower().strip())


async def nearby_species(
    lat: float,
    lng: float,
    api_key: str,
    client: httpx.AsyncClient,
    back_days: int = 30,
    radius_km: int = 50,
    max_results: int = 200,
) -> dict[str, int]:
    """
    Return {ebird_species_code: observation_count} for species seen recently
    within radius_km of (lat, lng). Uses coarse bucket cache.
    """
    bucket = (int(lat / _BUCKET_DEG), int(lng / _BUCKET_DEG))
    cached = _nearby_cache.get(bucket)
    if cached and (time.monotonic() - cached[0]) < _NEARBY_TTL_S:
        return cached[1]

    await _ensure_taxonomy(api_key, client)

    try:
        resp = await client.get(
            _NEARBY_URL,
            params={
                "lat": round(lat, 4),
                "lng": round(lng, 4),
                "back": back_days,
                "dist": radius_km,
                "maxResults": max_results,
                "fmt": "json",
            },
            headers={"X-eBirdApiToken": api_key},
            timeout=10.0,
        )
        resp.raise_for_status()
        counts: dict[str, int] = {}
        for obs in resp.json():
            code = obs.get("speciesCode", "")
            if code:
                counts[code] = counts.get(code, 0) + obs.get("howMany", 1)
        _nearby_cache[bucket] = (time.monotonic(), counts)
        return counts
    except Exception as exc:
        log.warning(f"eBird nearby lookup failed ({lat:.2f},{lng:.2f}): {exc}")
        return {}


async def species_frequency(
    scientific_name: str,
    lat: float,
    lng: float,
    api_key: str,
    client: httpx.AsyncClient,
) -> Optional[float]:
    """
    Return normalised frequency score (0–1) for species near location.
    Based on recent observation count relative to the most-observed species.
    """
    code = taxonomy_code(scientific_name)
    if not code:
        return None
    nearby = await nearby_species(lat, lng, api_key, client)
    if not nearby:
        return None
    species_count = nearby.get(code, 0)
    max_count = max(nearby.values()) if nearby else 1
    return round(species_count / max_count, 3)


async def recent_observation_count(
    scientific_name: str,
    lat: float,
    lng: float,
    api_key: str,
    client: httpx.AsyncClient,
) -> int:
    code = taxonomy_code(scientific_name)
    if not code:
        return 0
    nearby = await nearby_species(lat, lng, api_key, client)
    return nearby.get(code, 0)
