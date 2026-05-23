"""
Preprocess raw audio recordings to PCEN spectrogram .npy files.
Applies noise gating, 3s segmentation with 50% overlap, and PCEN normalisation.

Usage (from project root):
    python ml/data/preprocess.py \\
        --input-dir ml/data/raw \\
        --output-dir ml/data/processed \\
        --config ml/configs/audio.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import librosa
import numpy as np
import yaml
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

_AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}


def _load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _rms_passes(audio: np.ndarray, threshold_db: float) -> bool:
    rms = np.sqrt(np.mean(audio.astype(np.float32) ** 2))
    return 20.0 * np.log10(rms + 1e-9) > threshold_db


def _compute_pcen(audio: np.ndarray, cfg: dict) -> np.ndarray:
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
    return segments


def process_file(
    src: Path,
    dest_dir: Path,
    cfg: dict,
    noise_gate_db: float,
) -> int:
    try:
        audio, _ = librosa.load(str(src), sr=cfg["sample_rate"], mono=True)
    except Exception as exc:
        log.warning(f"Cannot load {src}: {exc}")
        return 0

    saved = 0
    for i, seg in enumerate(_segment(audio, cfg["sample_rate"], cfg["segment_duration"], cfg["overlap"])):
        if not _rms_passes(seg, noise_gate_db):
            continue
        pcen = _compute_pcen(seg, cfg)
        tag = hashlib.md5(f"{src.name}_{i}".encode()).hexdigest()[:8]
        np.save(dest_dir / f"{src.stem}_{i}_{tag}.npy", pcen)
        saved += 1
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess audio to PCEN spectrograms")
    parser.add_argument("--input-dir", default="ml/data/raw")
    parser.add_argument("--output-dir", default="ml/data/processed")
    parser.add_argument("--config", default="ml/configs/audio.yaml")
    parser.add_argument("--noise-gate-db", type=float, default=-50.0)
    args = parser.parse_args()

    cfg = _load_config(args.config)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    species_dirs = sorted(d for d in input_dir.iterdir() if d.is_dir())
    log.info(f"Processing {len(species_dirs)} species directories")

    total = 0
    for sp_dir in tqdm(species_dirs, desc="Species"):
        dest = output_dir / sp_dir.name
        dest.mkdir(exist_ok=True)
        for f in sp_dir.iterdir():
            if f.suffix.lower() in _AUDIO_EXTS:
                total += process_file(f, dest, cfg, args.noise_gate_db)

    log.info(f"Total segments written: {total}")


if __name__ == "__main__":
    main()
