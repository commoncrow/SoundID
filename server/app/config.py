"""Server configuration. All values overridable via BIRDID_* env vars or .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BIRDID_", env_file=".env", extra="ignore")

    # Model paths
    onnx_model_path: str = "models/exported/birdid.onnx"
    species_list_path: str = "ml/configs/target_species.txt"
    audio_config_path: str = "ml/configs/audio.yaml"

    # Inference
    top_k: int = 5
    confidence_threshold: float = 0.01

    # Noise gate
    noise_gate_rms_db: float = -50.0
    vad_aggressiveness: int = 2   # 0 (lenient) – 3 (strict)

    # WebSocket streaming
    ws_buffer_duration_s: float = 3.0
    ws_hop_duration_s: float = 1.5

    # Phase 4 — enrichment
    ebird_api_key: Optional[str] = None
    species_db_path: str = ":memory:"                           # or path to .sqlite file
    species_behaviour_json: str = "server/app/data/species_behaviour.json"
    enrich_timeout_s: float = 3.0
    enrich_top_n: int = 3                                       # enrich top-N predictions

    # CORS
    cors_origins: list[str] = ["*"]

    # Uvicorn
    host: str = "0.0.0.0"
    port: int = 8000


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


@lru_cache(maxsize=1)
def get_audio_config() -> dict:
    with open(get_settings().audio_config_path) as f:
        return yaml.safe_load(f)
