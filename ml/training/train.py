"""
Two-phase BirdID training loop.
Phase 1: frozen EfficientNet backbone, warm up head (5 epochs).
Phase 2: full fine-tune at 10× lower LR (up to 45 epochs, early stop).

Usage (from project root):
    python -m ml.training.train --config ml/configs/training.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow: python ml/training/train.py (run from project root)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from ml.training.dataset import BirdDataset, build_weighted_sampler
from ml.training.model import BirdIDModel, FocalLoss

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _load_species(path: str) -> list[str]:
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = correct = total = 0
    with torch.no_grad():
        for specs, labels in loader:
            specs, labels = specs.to(device), labels.to(device)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(specs)
            loss = criterion(logits, labels)
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)
    return total_loss / total, correct / total


def run_phase(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    num_epochs: int,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler,
    ckpt_dir: Path,
    patience: int,
    label: str,
) -> float:
    best_acc = 0.0
    no_improve = 0

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = correct = total = 0
        for specs, labels in tqdm(train_loader, desc=f"{label} {epoch}/{num_epochs}", leave=False):
            specs, labels = specs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(specs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)

        scheduler.step()
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        log.info(
            f"{label} [{epoch}/{num_epochs}] "
            f"train_loss={total_loss/total:.4f} train_acc={correct/total:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            no_improve = 0
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(), "val_acc": val_acc},
                ckpt_dir / "best.pt",
            )
            log.info(f"  ✓ Saved best (val_acc={val_acc:.3f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info(f"  Early stopping after {patience} epochs")
                break

    return best_acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BirdID model")
    parser.add_argument("--config", default="ml/configs/training.yaml")
    parser.add_argument("--audio-config", default="ml/configs/audio.yaml")
    parser.add_argument("--species-list", default="ml/configs/target_species.txt")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    with open(args.audio_config) as f:
        audio_cfg = yaml.safe_load(f)

    species = _load_species(args.species_list)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}  Species: {len(species)}")

    ckpt_dir = Path(cfg["paths"]["models_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    target_frames = int(
        audio_cfg["segment_duration"] * audio_cfg["sample_rate"] / audio_cfg["hop_length"]
    ) + 1

    dataset = BirdDataset(
        cfg["paths"]["data_dir"],
        species,
        augment=True,
        aug_config=audio_cfg.get("augmentation", {}),
        target_time_frames=target_frames,
    )

    n_train = int(len(dataset) * cfg["data"]["train_split"])
    n_val = int(len(dataset) * cfg["data"]["val_split"])
    n_test = len(dataset) - n_train - n_val
    train_ds, val_ds, _ = random_split(dataset, [n_train, n_val, n_test])
    val_ds.dataset.augment = False  # type: ignore[attr-defined]

    sampler = build_weighted_sampler(
        [dataset.labels[i] for i in train_ds.indices],  # type: ignore[attr-defined]
        dataset.num_classes,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        sampler=sampler,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"] * 2,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=True,
    )

    model = BirdIDModel(
        num_classes=dataset.num_classes,
        embedding_dim=cfg["model"]["embedding_dim"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        log.info(f"Resumed from {args.resume}")

    criterion = FocalLoss(gamma=cfg["training"]["focal_loss"]["gamma"])
    use_amp = cfg["training"]["mixed_precision"] and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # --- Phase 1: frozen backbone ---
    model.freeze_backbone()
    p1 = cfg["training"]["phase1"]
    opt1 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=p1["lr"],
        weight_decay=cfg["training"]["optimizer"]["weight_decay"],
    )
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt1, T_max=p1["epochs"], eta_min=cfg["training"]["scheduler"]["eta_min"]
    )
    log.info("=== Phase 1: Frozen backbone ===")
    run_phase(model, train_loader, val_loader, criterion, opt1, sched1,
              p1["epochs"], device, scaler, ckpt_dir, cfg["training"]["patience"], "P1")

    # --- Phase 2: full fine-tune ---
    model.unfreeze_backbone()
    p2 = cfg["training"]["phase2"]
    opt2 = torch.optim.AdamW(
        model.parameters(),
        lr=p2["lr"],
        weight_decay=cfg["training"]["optimizer"]["weight_decay"],
    )
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt2, T_max=p2["epochs"], eta_min=cfg["training"]["scheduler"]["eta_min"]
    )
    log.info("=== Phase 2: Full fine-tune ===")
    run_phase(model, train_loader, val_loader, criterion, opt2, sched2,
              p2["epochs"], device, scaler, ckpt_dir, cfg["training"]["patience"], "P2")

    log.info("Training complete.")


if __name__ == "__main__":
    main()
