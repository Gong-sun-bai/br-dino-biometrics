from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.nn as nn


@dataclass
class AdapterConfig:
    bottleneck_dim: int = 64
    dropout: float = 0.0
    init_scale: float = 1e-3


class BottleneckAdapter(nn.Module):
    """A simple bottleneck adapter: x + s * Up(Act(Down(Drop(x))))."""

    def __init__(self, dim: int, bottleneck_dim: int, dropout: float = 0.0, init_scale: float = 1e-3):
        super().__init__()
        self.drop = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        self.down = nn.Linear(dim, bottleneck_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck_dim, dim)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

        # Common adapter practice: start near-zero impact.
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * self.up(self.act(self.down(self.drop(x))))


def _iter_named_parameters(mod: nn.Module) -> Iterable[tuple[str, nn.Parameter]]:
    for name, p in mod.named_parameters(recurse=True):
        yield name, p


def freeze_backbone_unfreeze_adapters(
    backbone: nn.Module,
    adapter_name_substring: str = "adapter_",
) -> None:
    """Freeze everything in backbone, then unfreeze adapter params.

    This assumes adapters are attached under names containing `adapter_name_substring`.
    """

    for p in backbone.parameters():
        p.requires_grad = False

    for name, p in _iter_named_parameters(backbone):
        if adapter_name_substring in name:
            p.requires_grad = True


def inject_adapters_into_dinov3(
    backbone: nn.Module,
    cfg: AdapterConfig,
    *,
    add_after_attn: bool = True,
    add_after_mlp: bool = True,
) -> nn.Module:
    """Inject adapters into a DINOv3-style ViT backbone.

    Expected backbone structure (as in `lora/dinov3_vith16plus.py`):
    - backbone.blocks: ModuleList of blocks
    - block has: norm1, attn, ls1, norm2, mlp, ls2
    - block.forward(x, grid_size, rope)

    This function patches each block's forward to include adapters.
    """

    if not hasattr(backbone, "blocks"):
        raise AttributeError("backbone has no attribute 'blocks'")

    blocks = getattr(backbone, "blocks")
    if not isinstance(blocks, nn.ModuleList):
        raise TypeError("backbone.blocks is expected to be nn.ModuleList")

    for i, blk in enumerate(blocks):
        # Determine embedding dimension from LayerNorm.
        if not hasattr(blk, "norm1") or not isinstance(blk.norm1, nn.LayerNorm):
            raise TypeError(f"block[{i}] has no LayerNorm 'norm1'; unsupported backbone")
        dim = blk.norm1.normalized_shape[0]

        if add_after_attn and not hasattr(blk, "adapter_attn"):
            blk.adapter_attn = BottleneckAdapter(
                dim=dim,
                bottleneck_dim=cfg.bottleneck_dim,
                dropout=cfg.dropout,
                init_scale=cfg.init_scale,
            )

        if add_after_mlp and not hasattr(blk, "adapter_mlp"):
            blk.adapter_mlp = BottleneckAdapter(
                dim=dim,
                bottleneck_dim=cfg.bottleneck_dim,
                dropout=cfg.dropout,
                init_scale=cfg.init_scale,
            )

        # Patch forward once.
        if getattr(blk, "_adapter_forward_patched", False):
            continue

        def _forward_with_adapters(self: nn.Module, x: torch.Tensor, grid_size, rope):
            # attn sublayer
            attn_out = self.attn(self.norm1(x), grid_size=grid_size, rope=rope)
            if hasattr(self, "adapter_attn"):
                attn_out = self.adapter_attn(attn_out)
            x = x + self.ls1(attn_out)

            # mlp sublayer
            mlp_out = self.mlp(self.norm2(x))
            if hasattr(self, "adapter_mlp"):
                mlp_out = self.adapter_mlp(mlp_out)
            x = x + self.ls2(mlp_out)
            return x

        # Bind method
        import types

        blk.forward = types.MethodType(_forward_with_adapters, blk)  # type: ignore[assignment]
        blk._adapter_forward_patched = True

    return backbone
