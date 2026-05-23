"""
ONNX Runtime inference wrapper.
Thread-safe: OrtSession is created once at startup and reused across requests.
GPU (CUDA) is used when available, otherwise CPU.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import onnxruntime as ort

from server.app.models.schemas import Prediction

log = logging.getLogger(__name__)

# Populated during Phase 4 from the species behaviour SQLite DB
_COMMON_NAMES: dict[str, str] = {}


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class BirdPredictor:
    """Wraps an ONNX session and exposes predict / predict_aggregate."""

    def __init__(self, onnx_path: str, species_list: list[str], top_k: int = 5) -> None:
        self.species = species_list
        self.top_k = min(top_k, len(species_list))

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 2

        available = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=providers)
        self._input_name: str = self.session.get_inputs()[0].name
        log.info(
            f"ONNX model loaded: {onnx_path}  "
            f"providers={self.session.get_providers()}  "
            f"classes={len(species_list)}"
        )

    # ------------------------------------------------------------------
    def predict(self, batch: np.ndarray) -> tuple[list[list[Prediction]], float]:
        """
        Per-segment predictions.

        Args:
            batch: float32 (N, 1, n_mels, T)
        Returns:
            (predictions_per_segment, inference_ms)
        """
        t0 = time.perf_counter()
        logits: np.ndarray = self.session.run(None, {self._input_name: batch})[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        probs = _softmax(logits)
        results: list[list[Prediction]] = []
        for seg_probs in probs:
            top_idx = np.argsort(seg_probs)[::-1][: self.top_k]
            results.append(
                [
                    Prediction(
                        species=self.species[i],
                        common_name=_COMMON_NAMES.get(self.species[i]),
                        confidence=float(seg_probs[i]),
                        rank=rank + 1,
                    )
                    for rank, i in enumerate(top_idx)
                ]
            )
        return results, elapsed_ms

    def predict_aggregate(self, batch: np.ndarray) -> tuple[list[Prediction], float]:
        """
        Average softmax probabilities across all segments → single ranked list.
        Used by /identify (REST) and WebSocket stream when buffer is full.

        Args:
            batch: float32 (N, 1, n_mels, T)
        Returns:
            (top_k predictions, inference_ms)
        """
        if batch.shape[0] == 0:
            return [], 0.0

        t0 = time.perf_counter()
        logits: np.ndarray = self.session.run(None, {self._input_name: batch})[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        avg_probs = _softmax(logits).mean(axis=0)   # (num_classes,)
        top_idx = np.argsort(avg_probs)[::-1][: self.top_k]

        return (
            [
                Prediction(
                    species=self.species[i],
                    common_name=_COMMON_NAMES.get(self.species[i]),
                    confidence=float(avg_probs[i]),
                    rank=rank + 1,
                )
                for rank, i in enumerate(top_idx)
            ],
            elapsed_ms,
        )
