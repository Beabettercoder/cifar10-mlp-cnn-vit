"""Self-written model factory and exact parameter / FLOPs profiler."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from .cnn import ConfigurableResNet
from .mlp import ConfigurableMLP
from .vit import ConfigurableViT, MultiHeadSelfAttention


def build_model(model_cfg: Dict[str, Any], dataset_cfg: Dict[str, Any]) -> nn.Module:
    """Instantiate MLP, CNN, or ViT from YAML/dict configuration."""
    family = model_cfg["family"].lower()
    in_ch = int(dataset_cfg["in_channels"])
    img_sz = int(dataset_cfg["image_size"])
    num_classes = int(dataset_cfg["num_classes"])

    if family == "mlp":
        return ConfigurableMLP(
            in_channels=in_ch,
            image_size=img_sz,
            num_classes=num_classes,
            width=int(model_cfg["width"]),
            depth=int(model_cfg["depth"]),
            residual=bool(model_cfg.get("residual", False)),
            use_norm=bool(model_cfg.get("use_norm", True)),
            norm_type=str(model_cfg.get("norm_type", "bn")),
            activation=str(model_cfg.get("activation", "gelu")),
            res_branch_scale=str(model_cfg.get("res_branch_scale", "auto")),
        )
    if family == "cnn":
        return ConfigurableResNet(
            in_channels=in_ch,
            num_classes=num_classes,
            base_width=int(model_cfg["base_width"]),
            blocks_per_stage=int(model_cfg["blocks_per_stage"]),
            residual=bool(model_cfg.get("residual", True)),
            use_norm=bool(model_cfg.get("use_norm", True)),
            res_branch_scale=str(model_cfg.get("res_branch_scale", "auto")),
        )
    if family == "vit":
        return ConfigurableViT(
            in_channels=in_ch,
            image_size=img_sz,
            num_classes=num_classes,
            patch_size=int(model_cfg["patch_size"]),
            dim=int(model_cfg["dim"]),
            depth=int(model_cfg["depth"]),
            heads=int(model_cfg["heads"]),
            mlp_ratio=float(model_cfg.get("mlp_ratio", 3.0)),
            use_pos_embed=bool(model_cfg.get("use_pos_embed", True)),
            attn_residual=bool(model_cfg.get("attn_residual", True)),
            mlp_residual=bool(model_cfg.get("mlp_residual", True)),
            pool=str(model_cfg.get("pool", "cls")),
            use_norm=bool(model_cfg.get("use_norm", True)),
            res_branch_scale=str(model_cfg.get("res_branch_scale", "none")),
        )
    raise ValueError(f"Unknown model family: {family}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def estimate_flops(model: nn.Module, input_shape: Tuple[int, int, int]) -> int:
    """Estimate single-sample forward FLOPs (2 * MACs) for Linear, Conv2d, and MHSA."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    dummy = torch.zeros((1, *input_shape), device=device)

    total_macs = 0
    handles = []

    def linear_hook(mod: nn.Linear, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        # out shape: (1, ..., out_features)
        num_elements = out.numel()
        total_macs += num_elements * mod.in_features

    def conv_hook(mod: nn.Conv2d, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        # MACs = out_b * out_c * out_h * out_w * (in_c / groups * k_h * k_w)
        k_h, k_w = mod.kernel_size
        per_out = (mod.in_channels // mod.groups) * k_h * k_w
        total_macs += out.numel() * per_out

    def mhsa_hook(mod: MultiHeadSelfAttention, inp: Tuple[torch.Tensor, ...], out: Any) -> None:
        nonlocal total_macs
        x = inp[0]
        _, n_tokens, _ = x.shape
        # QK^T and Attn@V (qkv and proj Linear layers are already counted by linear_hook)
        total_macs += 2 * mod.heads * n_tokens * n_tokens * mod.head_dim

    for m in model.modules():
        if isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, MultiHeadSelfAttention):
            handles.append(m.register_forward_hook(mhsa_hook))

    try:
        model(dummy)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    return int(2 * total_macs)

