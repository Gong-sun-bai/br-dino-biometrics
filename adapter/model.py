from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from lora.dinov3_vith16plus import Dinov3ViTConfig, Dinov3ViTH16Plus

from .adapters import AdapterConfig, inject_adapters_into_dinov3, freeze_backbone_unfreeze_adapters


@dataclass
class AdapterTuningConfig:
    dinov3: Dinov3ViTConfig
    adapter: AdapterConfig
    num_classes: int


class Dinov3AdapterClassifier(nn.Module):
    """DINOv3 + Adapter Tuning classifier.

    - Injects adapters into each transformer block.
    - Freezes backbone by default; trains adapters + head.
    """

    def __init__(
        self,
        cfg: AdapterTuningConfig,
        *,
        dinov3_pth: Optional[str] = None,
        freeze_backbone: bool = True,
        strict_load: bool = True,
    ):
        super().__init__()
        self.cfg = cfg

        backbone = Dinov3ViTH16Plus(cfg.dinov3)
        if dinov3_pth:
            backbone.load_pretrained(dinov3_pth, strict=strict_load)

        backbone = inject_adapters_into_dinov3(backbone, cfg.adapter)
        if freeze_backbone:
            freeze_backbone_unfreeze_adapters(backbone)

        self.backbone = backbone
        self.head = nn.Linear(cfg.dinov3.embed_dim, cfg.num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.head(feats)







@dataclass
class AdapterSiameseConfig:
    dinov3: Dinov3ViTConfig
    adapter: AdapterConfig
    head_dropout: float = 0.1
    freeze_backbone: bool = True


class Dinov3AdapterSiameseMatcher(nn.Module):
    """DINOv3 + Adapter tuning for face matching (verification).

    Inputs: (img1, img2)
    Output: logits over 2 classes: [non-match, match]
    """

    def __init__(
        self,
        cfg: AdapterSiameseConfig,
        *,
        dinov3_pth: Optional[str] = None,
        strict_load: bool = True,
    ):
        super().__init__()
        self.cfg = cfg

        backbone = Dinov3ViTH16Plus(cfg.dinov3)
        if dinov3_pth:
            backbone.load_pretrained(dinov3_pth, strict=strict_load)

        backbone = inject_adapters_into_dinov3(backbone, cfg.adapter)
        if cfg.freeze_backbone:
            freeze_backbone_unfreeze_adapters(backbone)

        self.backbone = backbone

        d = cfg.dinov3.embed_dim
        # Pair feature: concat(|a-b|, a*b)
        self.head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Dropout(cfg.head_dropout),
            nn.Linear(d, 2),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward_pair_features(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        a = self.forward_features(x1)
        b = self.forward_features(x2)
        return torch.cat([torch.abs(a - b), a * b], dim=1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        feats = self.forward_pair_features(x1, x2)
        return self.head(feats)