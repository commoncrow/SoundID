"""
WebSocket /stream — real-time bird identification from continuous microphone audio.

Wire protocol
-------------
Client → Server:
  binary frames : raw IEEE 754 float32 PCM samples, 48 kHz mono, native byte order
  text "ping"   : keepalive; server replies text "pong"
  text "close"  : graceful shutdown

Server → Client:
  text JSON     : StreamChunkResponse (see schemas.py) whenever inference fires
  text JSON     : {"error": "<code>", "detail": "<msg>"} on errors

Inference cadence
-----------------
The server maintains a fixed-size ring buffer (default 3s). Inference fires whenever
≥ ws_hop_duration_s (default 1.5s) of new audio has accumulated. This gives ~2 results
per 3s of continuous audio at 50% overlap — matching the training window.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

import numpy as np
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from server.app.config import get_audio_config, get_settings
from server.app.core.audio import audio_to_batch
from server.app.core.noise_gate import NoiseGate
from server.app.core.predictor import BirdPredictor
from server.app.dependencies import get_predictor

log = logging.getLogger(__name__)
router = APIRouter()

_RECV_TIMEOUT_S = 30.0      # close if no data received for this long
_FLOAT32_BYTES = 4


@router.websocket("/stream")
async def stream(
    websocket: WebSocket,
    predictor: BirdPredictor = Depends(get_predictor),
) -> None:
    await websocket.accept()
    settings = get_settings()
    audio_cfg = get_audio_config()

    sr: int = audio_cfg["sample_rate"]
    window_samples = int(settings.ws_buffer_duration_s * sr)
    hop_samples = int(settings.ws_hop_duration_s * sr)

    noise_gate = NoiseGate(
        sample_rate=sr,
        rms_threshold_db=settings.noise_gate_rms_db,
        vad_aggressiveness=settings.vad_aggressiveness,
    )

    # Ring buffer — always holds exactly window_samples, filled left-to-right
    ring: np.ndarray = np.zeros(window_samples, dtype=np.float32)
    buffer_fill = 0         # samples currently valid (grows until window_samples)
    new_since_last = 0      # samples added since last inference
    session_start = time.monotonic()

    log.info(
        f"WS stream connected  window={settings.ws_buffer_duration_s}s "
        f"hop={settings.ws_hop_duration_s}s"
    )

    try:
        while True:
            try:
                msg = await asyncio.wait_for(websocket.receive(), timeout=_RECV_TIMEOUT_S)
            except asyncio.TimeoutError:
                await websocket.send_text(
                    json.dumps({"error": "timeout", "detail": f"No data for {_RECV_TIMEOUT_S}s"})
                )
                break

            if msg["type"] == "websocket.disconnect":
                break

            # ---- text control frames ----
            if msg.get("text"):
                cmd = msg["text"].strip().lower()
                if cmd == "ping":
                    await websocket.send_text("pong")
                elif cmd == "close":
                    break
                continue

            # ---- binary audio chunk ----
            raw: bytes = msg.get("bytes", b"")
            if not raw:
                continue
            if len(raw) % _FLOAT32_BYTES != 0:
                await websocket.send_text(
                    json.dumps({"error": "bad_frame", "detail": "Expected float32 PCM bytes"})
                )
                continue

            chunk = np.frombuffer(raw, dtype=np.float32)
            n = len(chunk)

            # Shift ring buffer left and append new chunk
            if n >= window_samples:
                ring[:] = chunk[-window_samples:]
                buffer_fill = window_samples
            else:
                keep = window_samples - n
                ring[:keep] = ring[n:]
                ring[keep:] = chunk
                buffer_fill = min(buffer_fill + n, window_samples)

            new_since_last += n

            # Only run inference once we have hop_samples of fresh audio
            if new_since_last < hop_samples:
                continue

            new_since_last = 0
            audio_slice = ring[:buffer_fill].copy()

            # Run CPU-bound work off the event loop
            loop = asyncio.get_event_loop()
            batch, segments_processed = await loop.run_in_executor(
                None, lambda: audio_to_batch(audio_slice, audio_cfg, noise_gate)
            )

            if segments_processed == 0:
                await websocket.send_text(
                    json.dumps({
                        "predictions": [],
                        "timestamp_s": round(time.monotonic() - session_start, 2),
                        "buffer_fill_s": round(buffer_fill / sr, 2),
                        "segments_processed": 0,
                        "inference_ms": 0.0,
                    })
                )
                continue

            predictions, inference_ms = await loop.run_in_executor(
                None, lambda: predictor.predict_aggregate(batch)
            )

            await websocket.send_text(
                json.dumps({
                    "predictions": [p.model_dump() for p in predictions],
                    "timestamp_s": round(time.monotonic() - session_start, 2),
                    "buffer_fill_s": round(buffer_fill / sr, 2),
                    "segments_processed": segments_processed,
                    "inference_ms": round(inference_ms, 1),
                })
            )

    except WebSocketDisconnect:
        log.info("WS client disconnected normally")
    except Exception as exc:
        log.error(f"WS error: {exc}", exc_info=True)
        try:
            await websocket.send_text(json.dumps({"error": "server_error", "detail": str(exc)}))
        except Exception:
            pass
    finally:
        elapsed = time.monotonic() - session_start
        log.info(f"WS stream closed  duration={elapsed:.1f}s")
