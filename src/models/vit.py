"""Self-written Pre-LN Vision Transformer with configurable PE, patch size, and sublayer residuals."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """Self-written multi-head self-attention exposing attention weights for Rollout."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, n_tokens, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, n_tokens, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, n_tokens, dim)
        out = self.proj(out)
        return out, (attn if return_attn else None)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer encoder block with independent attention/MLP residual toggles."""

    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float = 3.0,
        attn_residual: bool = True,
        mlp_residual: bool = True,
        use_norm: bool = True,
        branch_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.attn_residual = attn_residual
        self.mlp_residual = mlp_residual
        self.branch_scale = branch_scale

        self.norm1 = nn.LayerNorm(dim) if use_norm else nn.Identity()
        self.attn = MultiHeadSelfAttention(dim=dim, heads=heads)
        self.norm2 = nn.LayerNorm(dim) if use_norm else nn.Identity()

        hidden_dim = int(round(dim * mlp_ratio))
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_map = self.attn(self.norm1(x), return_attn=return_attn)
        h = (x + self.branch_scale * attn_out) if self.attn_residual else attn_out

        mlp_out = self.fc2(self.act(self.fc1(self.norm2(h))))
        out = (h + self.branch_scale * mlp_out) if self.mlp_residual else mlp_out
        return out, attn_map


class ConfigurableViT(nn.Module):
    """Self-written Vision Transformer for 32x32 / 28x28 image classification."""

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 32,
        num_classes: int = 10,
        patch_size: int = 4,
        dim: int = 160,
        depth: int = 4,
        heads: int = 4,
        mlp_ratio: float = 3.0,
        use_pos_embed: bool = True,
        attn_residual: bool = True,
        mlp_residual: bool = True,
        pool: str = "cls",
        use_norm: bool = True,
        res_branch_scale: str = "none",
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f"image_size ({image_size}) must be divisible by patch_size ({patch_size})")
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.use_pos_embed = use_pos_embed
        self.pool = pool

        self.patch_embed = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim)) if pool == "cls" else None
        seq_len = self.num_patches + (1 if pool == "cls" else 0)
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, dim)) if use_pos_embed else None

        if (attn_residual or mlp_residual) and not use_norm and depth > 0:
            scale = 1.0 / math.sqrt(depth) if res_branch_scale in ("auto", "inv_sqrt_blocks") else 1.0
        else:
            scale = 1.0

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=dim,
                    heads=heads,
                    mlp_ratio=mlp_ratio,
                    attn_residual=attn_residual,
                    mlp_residual=mlp_residual,
                    use_norm=use_norm,
                    branch_scale=scale,
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.LayerNorm(dim) if use_norm else nn.Identity()
        self.head = nn.Linear(dim, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="linear")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_features(
        self, x: torch.Tensor, return_attns: bool = False
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        bsz = x.shape[0]
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        if self.cls_token is not None:
            cls = self.cls_token.expand(bsz, -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)
        if self.pos_embed is not None:
            tokens = tokens + self.pos_embed

        attns: List[torch.Tensor] = []
        for blk in self.blocks:
            tokens, attn_map = blk(tokens, return_attn=return_attns)
            if return_attns and attn_map is not None:
                attns.append(attn_map)

        tokens = self.final_norm(tokens)
        feat = tokens[:, 0] if self.pool == "cls" else tokens.mean(dim=1)
        return feat, attns

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat, _ = self.forward_features(x, return_attns=False)
        return self.head(feat)

    def named_layer_groups(self) -> List[Tuple[str, nn.Module]]:
        groups: List[Tuple[str, nn.Module]] = [("patch_embed", self.patch_embed)]
        for idx, blk in enumerate(self.blocks, start=1):
            groups.append((f"block_{idx:02d}", blk))
        groups.append(("head", self.head))
        return groups

