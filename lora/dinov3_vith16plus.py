from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Dinov3ViTConfig:
    img_size: int = 112
    patch_size: int = 16
    in_chans: int = 3
    embed_dim: int = 1280
    depth: int = 32
    num_heads: int = 16
    mlp_ratio: float = 4.0
    num_storage_tokens: int = 4
    norm_eps: float = 1e-6


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int, patch_size: int, in_chans: int, embed_dim: int):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        # x: (B, 3, H, W)
        x = self.proj(x)  # (B, C, H/ps, W/ps)
        grid_size = (x.shape[-2], x.shape[-1])
        x = x.flatten(2).transpose(1, 2)  # (B, N, C)
        return x, grid_size


class LinearWithBiasMask(nn.Linear):
    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=True)
        # DINOv3 checkpoint provides bias_mask (all zeros here); keep for state_dict compatibility.
        self.bias_mask = nn.Parameter(torch.zeros(out_features), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias + self.bias_mask)


class RoPE2D(nn.Module):
    def __init__(self, num_heads: int, head_dim: int):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        if head_dim % 4 != 0:
            # 2D RoPE splits into x/y halves; each half must be even.
            raise ValueError(f"head_dim must be divisible by 4 for 2D RoPE, got {head_dim}")

        self.num_heads = num_heads
        self.head_dim = head_dim
        self.axis_dim = head_dim // 2
        # checkpoint key: rope_embed.periods
        self.periods = nn.Parameter(torch.ones(num_heads))

        self._cache = {}

    @staticmethod
    def _apply_rotary(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # t: (..., D) with D even; cos/sin: (..., D/2)
        t_even = t[..., 0::2]
        t_odd = t[..., 1::2]
        out_even = t_even * cos - t_odd * sin
        out_odd = t_even * sin + t_odd * cos
        out = torch.empty_like(t)
        out[..., 0::2] = out_even
        out[..., 1::2] = out_odd
        return out

    def _build_cache(
        self,
        grid_size: Tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gh, gw = grid_size
        key = (gh, gw, device.type, device.index, dtype)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        # positions for patch tokens in raster order
        y = torch.arange(gh, device=device)
        x = torch.arange(gw, device=device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        pos_y = yy.flatten().to(dtype)
        pos_x = xx.flatten().to(dtype)

        # Per-head inverse frequencies (heuristic derived from checkpoint's per-head periods).
        # This is a pragmatic implementation to load/run the checkpoint and finetune with LoRA.
        dim = self.axis_dim
        inv = torch.arange(0, dim, 2, device=device, dtype=dtype) / dim  # (dim/2,)
        periods = self.periods.to(device=device, dtype=dtype).clamp_min(1e-6)  # (H,)
        inv_freq = 1.0 / (periods[:, None] ** inv[None, :])  # (H, dim/2)

        # angles: (H, N, dim/2)
        ang_x = pos_x[None, :, None] * inv_freq[:, None, :]
        ang_y = pos_y[None, :, None] * inv_freq[:, None, :]
        cos_x = torch.cos(ang_x)
        sin_x = torch.sin(ang_x)
        cos_y = torch.cos(ang_y)
        sin_y = torch.sin(ang_y)

        self._cache[key] = (cos_x, sin_x, cos_y, sin_y)
        return cos_x, sin_x, cos_y, sin_y

    def apply_to_qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        grid_size: Tuple[int, int],
        prefix_tokens: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # q,k: (B, heads, N, head_dim)
        if prefix_tokens >= q.shape[2]:
            return q, k

        cos_x, sin_x, cos_y, sin_y = self._build_cache(grid_size, q.device, q.dtype)
        # (1, H, Np, D/2)
        cos_x = cos_x.unsqueeze(0)
        sin_x = sin_x.unsqueeze(0)
        cos_y = cos_y.unsqueeze(0)
        sin_y = sin_y.unsqueeze(0)

        q_prefix, q_patch = q[:, :, :prefix_tokens, :], q[:, :, prefix_tokens:, :]
        k_prefix, k_patch = k[:, :, :prefix_tokens, :], k[:, :, prefix_tokens:, :]

        qx, qy = q_patch[..., : self.axis_dim], q_patch[..., self.axis_dim :]
        kx, ky = k_patch[..., : self.axis_dim], k_patch[..., self.axis_dim :]

        qx = self._apply_rotary(qx, cos_x, sin_x)
        qy = self._apply_rotary(qy, cos_y, sin_y)
        kx = self._apply_rotary(kx, cos_x, sin_x)
        ky = self._apply_rotary(ky, cos_y, sin_y)

        q_out = torch.cat([q_prefix, torch.cat([qx, qy], dim=-1)], dim=2)
        k_out = torch.cat([k_prefix, torch.cat([kx, ky], dim=-1)], dim=2)
        return q_out, k_out


class LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, prefix_tokens: int):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim must be divisible by num_heads, got dim={dim}, heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = LinearWithBiasMask(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        self.prefix_tokens = prefix_tokens

    def forward(self, x: torch.Tensor, grid_size: Tuple[int, int], rope: RoPE2D) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, N, D)

        q, k = rope.apply_to_qk(q, k, grid_size=grid_size, prefix_tokens=self.prefix_tokens)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(b, n, c)
        out = self.proj(out)
        return out


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim)
        self.w2 = nn.Linear(dim, hidden_dim)
        self.w3 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, prefix_tokens: int, norm_eps: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=norm_eps)
        self.attn = Attention(dim, num_heads, prefix_tokens=prefix_tokens)
        self.ls1 = LayerScale(dim)

        self.norm2 = nn.LayerNorm(dim, eps=norm_eps)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = SwiGLU(dim, hidden_dim)
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor, grid_size: Tuple[int, int], rope: RoPE2D) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), grid_size=grid_size, rope=rope))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class Dinov3ViTH16Plus(nn.Module):
    def __init__(self, cfg: Dinov3ViTConfig):
        super().__init__()
        self.cfg = cfg

        self.patch_embed = PatchEmbed(cfg.img_size, cfg.patch_size, cfg.in_chans, cfg.embed_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.storage_tokens = nn.Parameter(torch.zeros(1, cfg.num_storage_tokens, cfg.embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, cfg.embed_dim))

        head_dim = cfg.embed_dim // cfg.num_heads
        self.rope_embed = RoPE2D(cfg.num_heads, head_dim)

        self.prefix_tokens = 1 + cfg.num_storage_tokens
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=cfg.embed_dim,
                    num_heads=cfg.num_heads,
                    mlp_ratio=cfg.mlp_ratio,
                    prefix_tokens=self.prefix_tokens,
                    norm_eps=cfg.norm_eps,
                )
                for _ in range(cfg.depth)
            ]
        )
        self.norm = nn.LayerNorm(cfg.embed_dim, eps=cfg.norm_eps)

    @torch.no_grad()
    def load_pretrained(self, pth_path: str, strict: bool = True) -> None:
        sd = torch.load(pth_path, map_location="cpu")
        missing, unexpected = self.load_state_dict(sd, strict=strict)
        if (missing or unexpected) and strict:
            raise RuntimeError(f"load_state_dict failed. missing={missing}, unexpected={unexpected}")

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # returns CLS token embedding after final norm
        x, grid_size = self.patch_embed(x)  # (B, N, C)
        b = x.shape[0]
        cls = self.cls_token.expand(b, -1, -1)
        storage = self.storage_tokens.expand(b, -1, -1)
        x = torch.cat([cls, storage, x], dim=1)

        for blk in self.blocks:
            x = blk(x, grid_size=grid_size, rope=self.rope_embed)

        x = self.norm(x)
        return x[:, 0]  # CLS

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)
