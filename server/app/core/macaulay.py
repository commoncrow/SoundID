"""
Macaulay Library media search client.

Fetches the top-rated photo, audio clip, and video for a species via the
Macaulay Library public search API (same endpoint the eBird website uses).

Results are cached permanently per species code — ML asset URLs are stable.
"""

from __future__ import annotations

import logging
from typing import Optional

import httpx

log = logging.getLogger(__name__)

_ML_SEARCH = "https://search.macaulaylibrary.org/api/v1/search"

# {species_code → MediaAssets dict}
_media_cache: dict[str, dict] = {}


async def get_media(
    species_code: str,
    client: httpx.AsyncClient,
    timeout: float = 5.0,
) -> dict[str, Optional[str]]:
    """
    Return {photo_url, photo_credit, audio_url, video_url, catalog_url} for species_code.
    Any field may be None if not found. Results are cached.
    """
    if species_code in _media_cache:
        return _media_cache[species_code]

    result: dict[str, Optional[str]] = {
        "photo_url": None,
        "photo_credit": None,
        "audio_url": None,
        "video_url": None,
        "catalog_url": f"https://macaulaylibrary.org/species/{species_code}",
    }

    for media_type, key in [("Photo", "photo"), ("Audio", "audio"), ("Video", "video")]:
        try:
            resp = await client.get(
                _ML_SEARCH,
                params={
                    "taxonCode": species_code,
                    "mediaType": media_type,
                    "sort": "rating_rank_desc",
                    "count": 1,
                },
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            content = data.get("results", {}).get("content", [])
            if content:
                item = content[0]
                asset_id = item.get("assetId", "")
                if asset_id:
                    if media_type == "Photo":
                        result["photo_url"] = (
                            f"https://cdn.download.ams.birds.cornell.edu"
                            f"/api/v1/asset/{asset_id}/900"
                        )
                        result["photo_credit"] = item.get("userDisplayName")
                    elif media_type == "Audio":
                        result["audio_url"] = (
                            f"https://cdn.download.ams.birds.cornell.edu"
                            f"/api/v1/asset/{asset_id}"
                        )
                    elif media_type == "Video":
                        result["video_url"] = (
                            f"https://macaulaylibrary.org/asset/{asset_id}"
                        )
        except Exception as exc:
            log.debug(f"ML {media_type} lookup failed for {species_code}: {exc}")

    _media_cache[species_code] = result
    return result
