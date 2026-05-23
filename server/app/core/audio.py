"""
Audio preprocessing pipeline for online inference.
Mirrors ml/data/preprocess.py but optimised for in-process use:
no disk I/O, accepts bytes or numpy arrays, returns ready-to-infer batches.
"""

from __future__ import annotations

import io
import logging
from typing import TYPE_CHECKING

import librosa
import numpy as np

if TYPE_CHECKING:
    from server.app.core.noise_gate import NoiseGate

log = logging.getLogger(__name__)


def load_audio(data: bytes, target_sr: int = 48_000) -> np.ndarray:
    """Decode any librosa-supported format from bytes and return float32 mono."""
    audio, _ = librosa.load(io.BytesIO(data), sr=target_sr, mono=True)
    return audio


def compute_pcen(audio: np.ndarray, cfg: dict) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=cfg["sample_rate"],
        n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"],
        n_mels=cfg["n_mels"],
        fmin=cfg["fmin"],
        fmax=cfg["fmax"],
    )
    pcen = librosa.pcen(
        mel * (2 ** 31),
        sr=cfg["sample_rate"],
        hop_length=cfg["hop_length"],
        gain=cfg["pcen"]["gain"],
        bias=cfg["pcen"]["bias"],
        power=cfg["pcen"]["power"],
        time_constant=cfg["pcen"]["time_constant"],
        eps=cfg["pcen"]["eps"],
    )
    return pcen.astype(np.float32)


def _segment(audio: np.ndarray, sr: int, duration: float, overlap: float) -> list[np.ndarray]:
    seg_len = int(duration * sr)
    hop_len = int(seg_len * (1.0 - overlap))
    segments = []
    for start in range(0, len(audio) - seg_len + 1, hop_len):
        segments.append(audio[start : start + seg_len])

    # Pad and include the final partial segment so no audio is discarded
    processed_up_to = len(segments) * hop_len
    if processed_up_to < len(audio):
        tail = audio[processed_up_to:]
        if len(tail) > seg_len // 4:        # skip very short tails (< 25% full window)
            padded = np.zeros(seg_len, dtype=np.float32)
            padded[: len(tail)] = tail
            segments.append(padded)

    return segments


def audio_to_batch(
    audio: np.ndarray,
    cfg: dict,
    noise_gate: "NoiseGate | None" = None,
) -> tuple[np.ndarray, int]:
    """
    Segment audio, filter with noise gate, compute PCEN for each segment.

    Returns:
        batch: float32 ndarray of shape (N, 1, n_mels, T)
        segments_passed: N (number of segments that cleared the noise gate)
    """
    target_frames = int(cfg["segment_duration"] * cfg["sample_rate"] / cfg["hop_length"]) + 1
    segments = _segment(audio, cfg["sample_rate"], cfg["segment_duration"], cfg["overlap"])
    specs: list[np.ndarray] = []

    for seg in segments:
        if noise_gate is not None and not noise_gate.passes(seg):
            continue
        pcen = compute_pcen(seg, cfg)
        # Normalise time axis to target_frames
        if pcen.shape[1] < target_frames:
            pcen = np.pad(pcen, ((0, 0), (0, target_frames - pcen.shape[1])))
        else:
            pcen = pcen[:, :target_frames]
        specs.append(pcen[np.newaxis])          # (1, n_mels, T)

    if not specs:
        return np.empty((0, 1, cfg["n_mels"], target_frames), dtype=np.float32), 0

    return np.stack(specs, axis=0), len(specs)  # (N, 1, n_mels, T)
