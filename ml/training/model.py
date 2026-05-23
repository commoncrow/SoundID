"""
BirdID model: EfficientNet-B1 backbone with attention pooling and focal loss.
Single-channel spectrogram input (n_mels × time_frames).
Supports embedding extraction for similarity search.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights


class AttentionPooling(nn.Module):
    """Soft attention over spatial positions; collapses (H, W) → (C,)."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.attn = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        b, c, h, w = x.shape
        x_flat = x.view(b, c, h * w).permute(0, 2, 1)   # (B, H*W, C)
        weights = F.softmax(self.attn(x_flat), dim=1)    # (B, H*W, 1)
        return (x_flat * weights).sum(dim=1)              # (B, C)


class BirdIDModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 1024,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        backbone = efficientnet_b1(weights=EfficientNet_B1_Weights.DEFAULT)

        # Replace first conv: RGB (3-ch) → single-channel spectrogram input
        old_conv = backbone.features[0][0]
        backbone.features[0][0] = nn.Conv2d(
            1,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        # Initialise by averaging the pretrained RGB weights so we keep ImageNet priors
        with torch.no_grad():
            backbone.features[0][0].weight.copy_(
                old_conv.weight.mean(dim=1, keepdim=True)
            )

        self.backbone = backbone.features      # (B,1,H,W) → (B,1280,h,w)
        _backbone_channels = 1280              # EfficientNet-B1 final feature map depth

        self.pool = AttentionPooling(_backbone_channels)
        self.embedding = nn.Sequential(
            nn.Linear(_backbone_channels, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        return_embedding: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # x: (B, 1, n_mels, T)
        features = self.backbone(x)
        pooled = self.pool(features)
        emb = self.embedding(pooled)
        logits = self.classifier(emb)
        if return_embedding:
            return logits, emb
        return logits

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True


class FocalLoss(nn.Module):
    """Multi-class focal loss. Reduces well-classified examples' contribution."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        ce = F.nll_loss(log_probs, targets, reduction="none")
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        weight = (1.0 - pt) ** self.gamma
        if self.alpha is not None:
            weight = weight * self.alpha
        loss = weight * ce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
