"""
Evaluate BirdID model checkpoint: top-1/3/5 accuracy, per-class F1,
confusion matrix, and most-confused species pairs.

Usage (from project root):
    python ml/scripts/evaluate.py --checkpoint models/best.pt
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
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from ml.training.dataset import BirdDataset
from ml.training.model import BirdIDModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def topk_acc(logits: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    topk = logits.topk(k, dim=1).indices
    return topk.eq(labels.unsqueeze(1).expand_as(topk)).any(dim=1).float().mean().item()


def confused_pairs(cm: np.ndarray, species: list[str], top_n: int = 10) -> list[tuple[str, str, int]]:
    pairs = []
    for i in range(len(species)):
        for j in range(len(species)):
            if i != j and cm[i, j] > 0:
                pairs.append((species[i], species[j], int(cm[i, j])))
    return sorted(pairs, key=lambda x: -x[2])[:top_n]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BirdID checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="ml/configs/training.yaml")
    parser.add_argument("--audio-config", default="ml/configs/audio.yaml")
    parser.add_argument("--species-list", default="ml/configs/target_species.txt")
    parser.add_argument("--output-dir", default="eval_results")
    parser.add_argument("--batch-size", type=int, default=64)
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BirdIDModel(len(species), cfg["model"]["embedding_dim"], cfg["model"]["dropout"]).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dataset = BirdDataset(
        cfg["paths"]["data_dir"], species, augment=False, target_time_frames=target_frames
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    all_logits, all_labels = [], []
    with torch.no_grad():
        for specs, labels in loader:
            all_logits.append(model(specs.to(device)).cpu())
            all_labels.append(labels)

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)

    log.info(f"Top-1: {topk_acc(logits, labels, 1):.3f}")
    log.info(f"Top-3: {topk_acc(logits, labels, 3):.3f}")
    log.info(f"Top-5: {topk_acc(logits, labels, 5):.3f}")

    preds = logits.argmax(1).numpy()
    labels_np = labels.numpy()
    report = classification_report(labels_np, preds, target_names=species, zero_division=0)
    log.info(f"\n{report}")

    cm = confusion_matrix(labels_np, preds)
    log.info("\nMost confused pairs:")
    for true, pred, count in confused_pairs(cm, species):
        log.info(f"  {true} → predicted as {pred}: {count}×")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "confusion_matrix.npy", cm)
    (out / "classification_report.txt").write_text(report)
    log.info(f"Results saved to {out}/")


if __name__ == "__main__":
    main()
