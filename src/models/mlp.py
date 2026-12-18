"""Self-written configurable MLP (Plain / Residual, with or without normalization)."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn


def _make_norm(norm_type: str, dim: int) -> nn.Module:
    if norm_type == "bn":
        return nn.BatchNorm1d(dim)
    if norm_type == "ln":
        return nn.LayerNorm(dim)
    raise ValueError(f"Unsupported norm_type: {norm_type}")


def _make_act(name: str) -> nn.Module:
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU(inplace=True)
    raise ValueError(f"Unsupported activation: {name}")


class MLPBlock(nn.Module):
    """Single hidden MLP block supporting Plain or Residual connectivity."""

    def __init__(
        self,
        width: int,
        residual: bool,
        use_norm: bool,
        norm_type: str = "bn",
        activation: str = "gelu",
        branch_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.residual = residual
        self.branch_scale = branch_scale
        self.fc = nn.Linear(width, width)
        self.norm = _make_norm(norm_type, width) if use_norm else nn.Identity()
        self.act = _make_act(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm(self.fc(x)))
        if self.residual:
            return x + self.branch_scale * out
        return out


class ConfigurableMLP(nn.Module):
    """Multi-Layer Perceptron with decoupled depth, width, norm, and residual switches.

    `depth` counts total hidden linear layers (1 = stem only; L >= 2 = stem + (L-1) blocks).
    """

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 32,
        num_classes: int = 10,
        width: int = 256,
        depth: int = 4,
        residual: bool = False,
        use_norm: bool = True,
        norm_type: str = "bn",
        activation: str = "gelu",
        res_branch_scale: str = "auto",
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.in_features = in_channels * image_size * image_size
        self.in_channels = in_channels
        self.image_size = image_size
        self.width = width
        self.depth = depth
        self.residual = residual
        self.use_norm = use_norm
        self.activation_name = activation

        self.stem_fc = nn.Linear(self.in_features, width)
        self.stem_norm = _make_norm(norm_type, width) if use_norm else nn.Identity()
        self.stem_act = _make_act(activation)

        num_blocks = depth - 1
        if residual and not use_norm and num_blocks > 0:
            if res_branch_scale in ("auto", "inv_sqrt_blocks"):
                scale = 1.0 / math.sqrt(num_blocks)
            else:
                scale = 1.0
        else:
            scale = 1.0
        self.branch_scale = scale

        self.blocks = nn.ModuleList(
            [
                MLPBlock(
                    width=width,
                    residual=residual,
                    use_norm=use_norm,
                    norm_type=norm_type,
                    activation=activation,
                    branch_scale=scale,
                )
                for _ in range(num_blocks)
            ]
        )
        self.head = nn.Linear(width, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        nonlin = "relu" if self.activation_name == "relu" else "leaky_relu"
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity=nonlin)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.head.weight, std=0.01)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        h = self.stem_act(self.stem_norm(self.stem_fc(x)))
        for block in self.blocks:
            h = block(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))

    def named_layer_groups(self) -> List[Tuple[str, nn.Module]]:
        groups: List[Tuple[str, nn.Module]] = [("stem", self.stem_fc)]
        for idx, blk in enumerate(self.blocks, start=1):
            groups.append((f"block_{idx:02d}", blk))
        groups.append(("head", self.head))
        return groups

    def first_layer_weight_images(self) -> torch.Tensor:
        """Return stem weights reshaped to (width, C, H, W) for visualization."""
        return self.stem_fc.weight.detach().view(
            self.width, self.in_channels, self.image_size, self.image_size
        )

