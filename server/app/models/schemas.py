"""Pydantic request/response schemas for the BirdID API."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------

class Prediction(BaseModel):
    species: str = Field(..., description="Scientific name")
    common_name: Optional[str] = Field(None, description="English common name")
    confidence: float = Field(..., ge=0.0, le=1.0)
    rank: int = Field(..., ge=1, description="1 = most likely")


# ---------------------------------------------------------------------------
# Phase 3 — basic responses
# ---------------------------------------------------------------------------

class IdentifyResponse(BaseModel):
    predictions: list[Prediction]
    duration_s: float
    segments_processed: int
    inference_ms: float


class StreamChunkResponse(BaseModel):
    predictions: list[Prediction]
    timestamp_s: float
    buffer_fill_s: float
    segments_processed: int
    inference_ms: float


# ---------------------------------------------------------------------------
# Phase 4 — rich response components
# ---------------------------------------------------------------------------

class SpeciesBehaviour(BaseModel):
    habitat: list[str] = Field(default_factory=list)
    perch: Optional[str] = Field(None, description="canopy/mid/low/ground/aerial")
    diet: Optional[str] = None
    breeding_months: list[int] = Field(default_factory=list, description="1=Jan … 12=Dec")
    iucn_status: Optional[str] = Field(None, description="LC / NT / VU / EN / CR")
    population_trend: Optional[str] = Field(None, description="increasing / stable / decreasing")
    notes: Optional[str] = None


class MediaAssets(BaseModel):
    photo_url: Optional[str] = Field(None, description="Macaulay Library top-rated photo")
    photo_credit: Optional[str] = None
    audio_url: Optional[str] = Field(None, description="Macaulay Library reference call")
    video_url: Optional[str] = Field(None, description="Macaulay Library video link")
    catalog_url: Optional[str] = Field(None, description="Full ML species catalog page")


class LocationLikelihood(BaseModel):
    frequency: Optional[float] = Field(
        None, ge=0.0, le=1.0,
        description="Normalised eBird frequency near location (0–1)"
    )
    recent_observations: int = Field(
        0, description="eBird observation count in last 30 days within 50 km"
    )


class RichPrediction(BaseModel):
    species: str
    common_name: Optional[str] = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    rank: int = Field(..., ge=1)
    behaviour: Optional[SpeciesBehaviour] = None
    media: Optional[MediaAssets] = None
    location: Optional[LocationLikelihood] = None


class RichIdentifyResponse(BaseModel):
    predictions: list[RichPrediction]
    duration_s: float
    segments_processed: int
    inference_ms: float
    enrichment_ms: float
    location_used: Optional[tuple[float, float]] = Field(
        None, description="[lat, lng] if location was provided"
    )


# ---------------------------------------------------------------------------
# Phase 5 — feedback loop
# ---------------------------------------------------------------------------

class CorrectionRequest(BaseModel):
    predicted_species: str = Field(..., description="What the model said")
    correct_species: Optional[str] = Field(None, description="What it actually was (None = 'not a bird' or unsure)")
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Model confidence for the wrong prediction")
    session_id: Optional[str] = Field(None, description="Client-generated stable device/session ID")
    audio_b64: Optional[str] = Field(None, description="Base64-encoded audio clip for future retraining")
    lat: Optional[float] = None
    lng: Optional[float] = None
    app_version: Optional[str] = None


class CorrectionResponse(BaseModel):
    id: int
    session_id: str
    accepted: bool


class MostCorrectedEntry(BaseModel):
    species: str
    count: int


class CorrectionStats(BaseModel):
    total: int
    unique_sessions: int
    most_corrected: list[MostCorrectedEntry]


# ---------------------------------------------------------------------------
# System
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    species_count: int
    species_in_db: int = 0
    corrections_total: int = 0
    version: str = "0.3.0"


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
