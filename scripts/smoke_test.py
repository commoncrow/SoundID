"""
Pipeline smoke test -- runs after every build to catch regressions.

Covers:
  1. Model architecture  -- forward pass + FocalLoss on random input
  2. Audio preprocessing -- a tiny synthetic WAV through the PCEN pipeline
  3. Dataset loading     -- BirdDataset reads from ml/data/processed (if present)
  4. Training dry-run    -- 1 batch through Phase 1 and Phase 2

Usage (from project root):
    python scripts/smoke_test.py
    python scripts/smoke_test.py --skip-training   # skip the training step
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import yaml


def _result(label: str, ok: bool, detail: str = "") -> bool:
    icon = "PASS" if ok else "FAIL"
    suffix = f"  ({detail})" if detail else ""
    print(f"  [{icon}] {label}{suffix}")
    return ok


def _make_synthetic_wav(path: Path, duration_s: float = 4.0, sr: int = 48000) -> None:
    n = int(sr * duration_s)
    t = np.linspace(0, duration_s, n, dtype=np.float32)
    audio = (np.sin(2 * np.pi * 2000 * t) * 0.5 * 32767).astype(np.int16)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio.tobytes())


# ---------------------------------------------------------------------------
# Test 1 -- Model architecture
# ---------------------------------------------------------------------------
def test_model() -> bool:
    from ml.training.model import BirdIDModel, FocalLoss

    try:
        model = BirdIDModel(num_classes=80).eval()
        x = torch.randn(2, 1, 128, 282)
        out = model(x)
        shape_ok = out.shape == (2, 80)
        loss = FocalLoss()(out, torch.randint(0, 80, (2,)))
        loss_ok = loss.item() > 0
        return _result(
            "Model forward pass (2,1,128,282) -> (2,80) + FocalLoss",
            shape_ok and loss_ok,
            f"out={tuple(out.shape)}  loss={loss.item():.4f}",
        )
    except Exception as e:
        return _result("Model forward pass", False, str(e))


# ---------------------------------------------------------------------------
# Test 2 -- Audio preprocessing pipeline
# ---------------------------------------------------------------------------
def test_preprocessing() -> bool:
    from server.app.core.audio import load_audio, audio_to_batch

    audio_cfg = {
        "sample_rate": 48000,
        "n_mels": 128,
        "n_fft": 1024,
        "hop_length": 512,
        "fmin": 300,
        "fmax": 15000,
        "segment_duration": 3.0,
        "overlap": 0.5,
        "pcen": {
            "gain": 0.98,
            "bias": 2.0,
            "power": 0.5,
            "time_constant": 0.4,
            "eps": 1e-6,
        },
    }

    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav_path = Path(f.name)
        _make_synthetic_wav(wav_path, duration_s=4.0)
        audio_bytes = wav_path.read_bytes()
        wav_path.unlink()

        audio = load_audio(audio_bytes, target_sr=48000)
        batch, n_segs = audio_to_batch(audio, audio_cfg)

        shape_ok = batch.ndim == 4 and batch.shape[1] == 1 and batch.shape[2] == 128
        dtype_ok = batch.dtype == np.float32
        return _result(
            "Preprocessing: WAV -> PCEN batch",
            shape_ok and dtype_ok,
            f"batch={batch.shape}  segs={n_segs}  dtype={batch.dtype}",
        )
    except Exception as e:
        return _result("Preprocessing: WAV -> PCEN batch", False, str(e))


# ---------------------------------------------------------------------------
# Test 3 -- Dataset loading
# ---------------------------------------------------------------------------
def test_dataset() -> bool:
    processed = Path("ml/data/processed")
    species_dirs = [d for d in processed.iterdir() if d.is_dir()] if processed.exists() else []

    if not species_dirs:
        print("  [SKIP] Dataset: ml/data/processed is empty -- run preprocessing first")
        return True

    from ml.training.dataset import BirdDataset

    try:
        audio_cfg = yaml.safe_load(Path("ml/configs/audio.yaml").read_text())
        target_frames = int(
            audio_cfg["segment_duration"] * audio_cfg["sample_rate"] / audio_cfg["hop_length"]
        ) + 1
        species = [d.name.replace("_", " ").title() for d in species_dirs]
        ds = BirdDataset(
            str(processed), species, augment=False, aug_config={}, target_time_frames=target_frames
        )
        spec, label = ds[0]
        shape_ok = spec.shape == (1, 128, target_frames)
        return _result(
            f"Dataset: {len(ds)} segments from {len(species_dirs)} species",
            shape_ok,
            f"spec={tuple(spec.shape)}  label={label}",
        )
    except Exception as e:
        return _result("Dataset loading", False, str(e))


# ---------------------------------------------------------------------------
# Test 4 -- Training dry-run (1 batch each phase)
# ---------------------------------------------------------------------------
def test_training_dryrun() -> bool:
    processed = Path("ml/data/processed")
    species_dirs = [d for d in processed.iterdir() if d.is_dir()] if processed.exists() else []

    if not species_dirs:
        print("  [SKIP] Training dry-run: no processed data")
        return True

    from torch.utils.data import DataLoader

    from ml.training.dataset import BirdDataset
    from ml.training.model import BirdIDModel, FocalLoss

    try:
        audio_cfg = yaml.safe_load(Path("ml/configs/audio.yaml").read_text())
        target_frames = int(
            audio_cfg["segment_duration"] * audio_cfg["sample_rate"] / audio_cfg["hop_length"]
        ) + 1
        species = [d.name.replace("_", " ").title() for d in species_dirs]
        ds = BirdDataset(
            str(processed), species, augment=True, aug_config={}, target_time_frames=target_frames
        )
        loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0)
        specs, labels = next(iter(loader))

        device = torch.device("cpu")
        model = BirdIDModel(num_classes=ds.num_classes).to(device)
        criterion = FocalLoss()

        # Phase 1 -- frozen backbone
        model.freeze_backbone()
        opt1 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
        loss1 = criterion(model(specs.to(device)), labels.to(device))
        loss1.backward()
        opt1.step()

        # Phase 2 -- full fine-tune
        model.unfreeze_backbone()
        opt2 = torch.optim.AdamW(model.parameters(), lr=1e-4)
        loss2 = criterion(model(specs.to(device)), labels.to(device))
        loss2.backward()
        opt2.step()

        return _result(
            "Training dry-run: 1 batch P1 (frozen) + P2 (full)",
            loss1.item() > 0 and loss2.item() > 0,
            f"P1 loss={loss1.item():.4f}  P2 loss={loss2.item():.4f}",
        )
    except Exception as e:
        return _result("Training dry-run", False, str(e))


# ---------------------------------------------------------------------------
# Test 5 -- WebSocket /stream (requires server running on localhost:8000)
# ---------------------------------------------------------------------------
def test_websocket(base_url: str = "ws://127.0.0.1:8000") -> bool:
    try:
        import websockets  # noqa: PLC0415
    except ImportError:
        print("  [SKIP] WebSocket: websockets package not installed")
        return True

    SR = 48_000
    CHUNK = 4_800
    TOTAL = SR * 4
    t = np.arange(TOTAL, dtype=np.float32) / SR
    audio = (0.4 * np.sin(2 * np.pi * 3000 * t)).astype(np.float32)

    async def _run() -> list[dict]:
        results: list[dict] = []
        ws_url = f"{base_url}/stream"
        async with websockets.connect(ws_url) as ws:
            await ws.send("ping")
            pong = await asyncio.wait_for(ws.recv(), timeout=5)
            assert pong == "pong", f"Expected pong, got {pong!r}"

            async def _send():
                for start in range(0, TOTAL, CHUNK):
                    await ws.send(audio[start : start + CHUNK].tobytes())
                    await asyncio.sleep(CHUNK / SR)

            async def _recv():
                while True:
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=10)
                        results.append(json.loads(msg))
                    except asyncio.TimeoutError:
                        break

            await asyncio.gather(_send(), _recv())
            await ws.send("close")
        return results

    try:
        results = asyncio.run(_run())
        with_preds = [r for r in results if r.get("predictions")]
        ok = len(with_preds) > 0
        top = with_preds[0]["predictions"][0] if with_preds else {}
        return _result(
            "WebSocket /stream: ping + PCM stream + predictions",
            ok,
            f"{len(results)} responses, top={top.get('species','?')} ({top.get('confidence',0):.3f})" if ok else "no predictions received",
        )
    except Exception as e:
        msg = str(e)
        if "10061" in msg or "refused" in msg.lower() or "connect" in msg.lower():
            print("  [SKIP] WebSocket: server not running on localhost:8000")
            return True
        return _result("WebSocket /stream", False, msg)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="BirdID pipeline smoke test")
    parser.add_argument("--skip-training", action="store_true", help="Skip training dry-run")
    parser.add_argument("--with-server", action="store_true", help="Include WebSocket test (requires running server)")
    args = parser.parse_args()

    print("\n=== BirdID Smoke Test ===\n")
    t0 = time.time()

    results = [
        test_model(),
        test_preprocessing(),
        test_dataset(),
    ]
    if not args.skip_training:
        results.append(test_training_dryrun())
    if args.with_server:
        results.append(test_websocket())

    passed = sum(results)
    total = len(results)
    elapsed = time.time() - t0
    print(f"\n  {passed}/{total} passed  ({elapsed:.1f}s)\n")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
