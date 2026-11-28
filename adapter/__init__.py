"""Adapter-tuning utilities for DINOv3 finetuning."""

from .adapters import AdapterConfig, BottleneckAdapter, inject_adapters_into_dinov3, freeze_backbone_unfreeze_adapters
from .model import Dinov3AdapterClassifier

__all__ = [
    "AdapterConfig",
    "BottleneckAdapter",
    "inject_adapters_into_dinov3",
    "freeze_backbone_unfreeze_adapters",
    "Dinov3AdapterClassifier",
]
