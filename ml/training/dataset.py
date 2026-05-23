"""
PyTorch Dataset for BirdID: loads preprocessed PCEN .npy files,
applies SpecAugment and noise-mixing augmentation, builds a
WeightedRandomSampler that compensates for class imbalance.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler


def build_weighted_sampler(labels: list[int], num_classes: int) -> WeightedRandomSampler:
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts = np.maximum(counts, 1.0)
    class_weights = 1.0 / counts
    sample_weights = torch.tensor([class_weights[l] for l in labels], dtype=torch.float32)
    return WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)


class SpecAugment:
    def __init__(
        self,
        time_mask_param: int = 40,
        freq_mask_param: int = 20,
        num_time_masks: int = 2,
        num_freq_masks: int = 2,
    ) -> None:
        self.time_mask_param = time_mask_param
        self.freq_mask_param = freq_mask_param
        self.num_time_masks = num_time_masks
        self.num_freq_masks = num_freq_masks

    def __call__(self, spec: torch.Tensor) -> torch.Tensor:
        # spec: (1, n_mels, T)
        _, n_mels, t = spec.shape
        spec = spec.clone()
        for _ in range(self.num_freq_masks):
            f = random.randint(0, self.freq_mask_param)
            f0 = random.randint(0, max(0, n_mels - f))
            spec[:, f0 : f0 + f, :] = 0.0
        for _ in range(self.num_time_masks):
            tm = random.randint(0, self.time_mask_param)
            t0 = random.randint(0, max(0, t - tm))
            spec[:, :, t0 : t0 + tm] = 0.0
        return spec


class BirdDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        species_list: list[str],
        augment: bool = False,
        aug_config: Optional[dict] = None,
        target_time_frames: int = 128,
    ) -> None:
        self.augment = augment
        self.target_time_frames = target_time_frames
        self.species_to_idx = {s: i for i, s in enumerate(species_list)}

        cfg = aug_config or {}
        self.spec_augment = SpecAugment(
            time_mask_param=cfg.get("time_mask_param", 40),
            freq_mask_param=cfg.get("freq_mask_param", 20),
            num_time_masks=cfg.get("num_time_masks", 2),
            num_freq_masks=cfg.get("num_freq_masks", 2),
        )
        self.noise_mix_prob: float = cfg.get("noise_mix_prob", 0.3)
        self.noise_snr_range: list[float] = cfg.get("noise_mix_snr_db", [5.0, 20.0])

        self.samples: list[tuple[Path, int]] = []
        root = Path(data_dir)
        for species in species_list:
            safe = species.replace(" ", "_").lower()
            species_dir = root / safe
            if not species_dir.exists():
                continue
            idx = self.species_to_idx[species]
            for p in species_dir.glob("*.npy"):
                self.samples.append((p, idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        spec = np.load(path)                                # (n_mels, T)
        spec = self._pad_or_crop(spec, self.target_time_frames)
        tensor = torch.from_numpy(spec).unsqueeze(0)        # (1, n_mels, T)
        if self.augment:
            tensor = self.spec_augment(tensor)
            if random.random() < self.noise_mix_prob:
                tensor = self._mix_noise(tensor)
        return tensor, label

    def _pad_or_crop(self, spec: np.ndarray, target: int) -> np.ndarray:
        t = spec.shape[1]
        if t < target:
            spec = np.pad(spec, ((0, 0), (0, target - t)))
        elif t > target:
            start = random.randint(0, t - target) if self.augment else 0
            spec = spec[:, start : start + target]
        return spec

    def _mix_noise(self, spec: torch.Tensor) -> torch.Tensor:
        snr_db = random.uniform(*self.noise_snr_range)
        sig_pow = spec.pow(2).mean()
        noise = torch.randn_like(spec)
        noise_pow = noise.pow(2).mean()
        scale = torch.sqrt(sig_pow / (noise_pow * 10 ** (snr_db / 10) + 1e-9))
        return spec + scale * noise

    @property
    def labels(self) -> list[int]:
        return [lbl for _, lbl in self.samples]

    @property
    def num_classes(self) -> int:
        return len(self.species_to_idx)
