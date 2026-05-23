"""
Download bird audio recordings from Xeno-canto API v3.
Filters by country, quality grade, and a target species list.

Usage (from project root):
    python ml/data/download_xenocanto.py \\
        --species-list ml/configs/target_species.txt \\
        --api-key YOUR_XC_KEY \\
        --country India --quality A,B --output-dir ml/data/raw

Get a free API key at: https://xeno-canto.org/account

Note: some species have file URLs redacted by Xeno-canto policy; those
recordings are skipped automatically (still counted in API totals).
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

_XC_API = "https://xeno-canto.org/api/3/recordings"
_USER_AGENT = "BirdID-Karnataka/1.0 (+https://github.com/birdid-project)"
_PER_PAGE = 100


def _load_species(path: str) -> list[str]:
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


def _species_to_tags(species: str) -> str:
    """'Pycnonotus cafer' → 'gen:Pycnonotus sp:cafer'"""
    parts = species.strip().split()
    if len(parts) >= 2:
        return f"gen:{parts[0]} sp:{parts[1]}"
    return f"gen:{parts[0]}"


def _query(
    species: str,
    country: str,
    quality: str,
    page: int,
    api_key: str,
    session: requests.Session,
) -> dict:
    q_parts = [_species_to_tags(species), f"cnt:{country}"]
    for grade in quality.split(","):
        q_parts.append(f"q:{grade.strip()}")
    params = {
        "query": " ".join(q_parts),
        "page": str(page),
        "per_page": str(_PER_PAGE),
        "key": api_key,
    }
    resp = session.get(_XC_API, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        raise RuntimeError(f"API error: {data['message']}")
    return data


def _download_file(url: str, dest: Path, session: requests.Session) -> bool:
    if url.startswith("//"):
        url = "https:" + url
    try:
        r = session.get(url, stream=True, timeout=120)
        r.raise_for_status()
        content_type = r.headers.get("Content-Type", "")
        if "text/html" in content_type:
            log.warning(f"Skipping {url} — returned HTML (login required?)")
            return False
        dest.write_bytes(r.content)
        return True
    except Exception as exc:
        log.warning(f"Download failed {url}: {exc}")
        return False


def _ext_from_url(url: str, filename: str) -> str:
    for src in (filename, url):
        if "." in src:
            ext = src.rsplit(".", 1)[-1].split("?")[0].lower()
            if ext in ("mp3", "wav", "flac", "ogg", "opus"):
                return ext
    return "mp3"


def download_species(
    species: str,
    country: str,
    quality: str,
    out_dir: Path,
    max_count: Optional[int],
    api_key: str,
    session: requests.Session,
) -> int:
    safe = species.replace(" ", "_").lower()
    dest_dir = out_dir / safe
    dest_dir.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    skipped_restricted = 0
    page = 1

    while True:
        try:
            data = _query(species, country, quality, page, api_key, session)
        except Exception as exc:
            log.error(f"API error [{species} p{page}]: {exc}")
            break

        recordings = data.get("recordings", [])
        if not recordings:
            break

        for rec in recordings:
            if max_count and downloaded >= max_count:
                return downloaded

            file_url = rec.get("file")
            if not file_url:
                skipped_restricted += 1
                continue

            xc_id = rec.get("id", "")
            filename = rec.get("file-name", "") or ""
            ext = _ext_from_url(file_url, filename)
            dest = dest_dir / f"xc{xc_id}.{ext}"

            if dest.exists():
                downloaded += 1
                continue
            if _download_file(file_url, dest, session):
                downloaded += 1
            time.sleep(0.3)

        num_pages = int(data.get("numPages", 1))
        if page >= num_pages:
            break
        page += 1

    if skipped_restricted:
        log.debug(f"  {species}: {skipped_restricted} recordings skipped (restricted/no file URL)")
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Xeno-canto recordings (API v3)")
    parser.add_argument("--species-list", required=True, help="Text file of species names")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("XC_API_KEY", ""),
        help="Xeno-canto API v3 key (or set XC_API_KEY env var). Free at xeno-canto.org/account",
    )
    parser.add_argument("--country", default="India")
    parser.add_argument("--quality", default="A,B", help="Comma-separated quality grades")
    parser.add_argument("--output-dir", default="ml/data/raw")
    parser.add_argument("--max-per-species", type=int, default=None)
    args = parser.parse_args()

    if not args.api_key:
        parser.error(
            "Xeno-canto API key required. Pass --api-key or set XC_API_KEY env var.\n"
            "Get a free key at: https://xeno-canto.org/account"
        )

    species_list = _load_species(args.species_list)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers["User-Agent"] = _USER_AGENT

    log.info(f"Downloading {len(species_list)} species (country={args.country}, quality={args.quality})")
    total = 0
    for sp in tqdm(species_list, desc="Species"):
        n = download_species(sp, args.country, args.quality, out_dir, args.max_per_species, args.api_key, session)
        log.info(f"  {sp}: {n} recordings")
        total += n

    log.info(f"Done — {total} recordings total")


if __name__ == "__main__":
    main()
