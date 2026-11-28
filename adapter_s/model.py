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
