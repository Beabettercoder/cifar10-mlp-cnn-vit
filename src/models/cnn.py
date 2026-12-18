"""Self-written CIFAR-native CNN / ResNet with Plain vs Residual and No-BN controls."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicConvBlock(nn.Module):
    """Two 3x3 convolutions with optional BatchNorm and Residual shortcut."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        residual: bool = True,
        use_norm: bool = True,
        branch_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.residual = residual
        self.branch_scale = branch_scale

        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=not use_norm)
        self.bn1 = nn.BatchNorm2d(out_ch) if use_norm else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=not use_norm)
        self.bn2 = nn.BatchNorm2d(out_ch) if use_norm else nn.Identity()

        if residual and (stride != 1 or in_ch != out_ch):
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=not use_norm),
                nn.BatchNorm2d(out_ch) if use_norm else nn.Identity(),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = self.branch_scale * out + self.shortcut(x)
        return F.relu(out, inplace=True)


class ConfigurableResNet(nn.Module):
    """CIFAR-native 3-stage CNN (6n + 2 weighted layers) supporting Plain vs Residual and No-BN."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        base_width: int = 38,
        blocks_per_stage: int = 2,
        residual: bool = True,
        use_norm: bool = True,
        res_branch_scale: str = "auto",
    ) -> None:
        super().__init__()
        self.base_width = base_width
        self.blocks_per_stage = blocks_per_stage
        self.total_blocks = 3 * blocks_per_stage
        self.total_layers = 6 * blocks_per_stage + 2
        self.residual = residual
        self.use_norm = use_norm

        if residual and not use_norm and self.total_blocks > 0:
            if res_branch_scale in ("auto", "inv_sqrt_blocks"):
                scale = 1.0 / math.sqrt(self.total_blocks)
            else:
                scale = 1.0
        else:
            scale = 1.0
        self.branch_scale = scale

        self.stem_conv = nn.Conv2d(in_channels, base_width, kernel_size=3, stride=1, padding=1, bias=not use_norm)
        self.stem_bn = nn.BatchNorm2d(base_width) if use_norm else nn.Identity()

        widths = [base_width, base_width * 2, base_width * 4]
        strides = [1, 2, 2]
        self.stages = nn.ModuleList()
        in_ch = base_width
        for out_ch, stride in zip(widths, strides):
            stage_blocks = []
            for b_idx in range(blocks_per_stage):
                s = stride if b_idx == 0 else 1
                stage_blocks.append(
                    BasicConvBlock(
                        in_ch=in_ch,
                        out_ch=out_ch,
                        stride=s,
                        residual=residual,
                        use_norm=use_norm,
                        branch_scale=scale,
                    )
                )
                in_ch = out_ch
            self.stages.append(nn.Sequential(*stage_blocks))

        self.head = nn.Linear(widths[-1], num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_spatial(self, x: torch.Tensor) -> torch.Tensor:
        """Return last spatial feature map before GlobalAvgPool (used by Grad-CAM)."""
        h = F.relu(self.stem_bn(self.stem_conv(x)), inplace=True)
        for stage in self.stages:
            h = stage(h)
        return h

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_spatial(x)
        return h.mean(dim=(2, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))

    def named_layer_groups(self) -> List[Tuple[str, nn.Module]]:
        groups: List[Tuple[str, nn.Module]] = [("stem", self.stem_conv)]
        idx = 1
        for stage in self.stages:
            for blk in stage:
                groups.append((f"block_{idx:02d}", blk))
                idx += 1
        groups.append(("head", self.head))
        return groups

