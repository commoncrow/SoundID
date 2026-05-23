"""
Export trained BirdID checkpoint to ONNX, TorchScript, and TF Lite INT8.

Usage (from project root):
    python ml/inference/export.py \\
        --checkpoint models/best.pt \\
        --formats onnx,tflite \\
        --output-dir models/exported
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import yaml

from ml.training.model import BirdIDModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _load_model(ckpt_path: str, num_classes: int, emb_dim: int, dropout: float) -> BirdIDModel:
    model = BirdIDModel(num_classes=num_classes, embedding_dim=emb_dim, dropout=dropout)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def export_onnx(model: BirdIDModel, out: Path, input_shape: tuple[int, ...]) -> None:
    dummy = torch.zeros(1, *input_shape)
    torch.onnx.export(
        model,
        dummy,
        str(out),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["spectrogram"],
        output_names=["logits"],
        dynamic_axes={"spectrogram": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,   # use the stable TorchScript-based exporter
    )
    log.info(f"ONNX saved: {out}")


def export_torchscript(model: BirdIDModel, out: Path, input_shape: tuple[int, ...]) -> None:
    dummy = torch.zeros(1, *input_shape)
    traced = torch.jit.trace(model, dummy)
    traced.save(str(out))
    log.info(f"TorchScript saved: {out}")


def export_tflite(
    model: BirdIDModel,
    out: Path,
    input_shape: tuple[int, ...],
    calib_dir: str | None,
) -> None:
    try:
        import onnx
        import onnx_tf
        import tensorflow as tf
    except ImportError:
        log.error("TFLite export requires: pip install onnx onnx-tf tensorflow")
        return

    onnx_tmp = out.with_suffix(".onnx.tmp")
    export_onnx(model, onnx_tmp, input_shape)
    onnx_model = onnx.load(str(onnx_tmp))
    tf_rep = onnx_tf.backend.prepare(onnx_model)
    saved_model_dir = str(out.parent / "_tf_saved_tmp")
    tf_rep.export_graph(saved_model_dir)

    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    if calib_dir:
        npy_files = list(Path(calib_dir).rglob("*.npy"))[:200]

        def rep_data():
            for f in npy_files:
                spec = np.load(f).astype(np.float32)
                yield [spec[np.newaxis, np.newaxis]]

        converter.representative_dataset = rep_data

    out.write_bytes(converter.convert())
    onnx_tmp.unlink(missing_ok=True)
    log.info(f"TFLite INT8 saved → {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BirdID model")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--formats", default="onnx", help="onnx,torchscript,tflite")
    parser.add_argument("--config", default="ml/configs/training.yaml")
    parser.add_argument("--audio-config", default="ml/configs/audio.yaml")
    parser.add_argument("--species-list", default="ml/configs/target_species.txt")
    parser.add_argument("--output-dir", default="models/exported")
    parser.add_argument("--calibration-dir", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    with open(args.audio_config) as f:
        audio_cfg = yaml.safe_load(f)
    with open(args.species_list) as f:
        species = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    target_frames = int(
        audio_cfg["segment_duration"] * audio_cfg["sample_rate"] / audio_cfg["hop_length"]
    ) + 1
    input_shape = (1, audio_cfg["n_mels"], target_frames)

    model = _load_model(
        args.checkpoint, len(species),
        cfg["model"]["embedding_dim"], cfg["model"]["dropout"],
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    formats = {f.strip() for f in args.formats.split(",")}

    if "onnx" in formats:
        export_onnx(model, out_dir / "birdid.onnx", input_shape)
    if "torchscript" in formats:
        export_torchscript(model, out_dir / "birdid.pt", input_shape)
    if "tflite" in formats:
        export_tflite(model, out_dir / "birdid.tflite", input_shape, args.calibration_dir)


if __name__ == "__main__":
    main()
