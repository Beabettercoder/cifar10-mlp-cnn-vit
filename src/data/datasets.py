"""Dataset loading, stratified splits, nested subsets, vectorized augmentation, and spatial permutations.

Pipeline order is strictly locked as:
  1. Raw [0, 1] float32 image tensor (C, H, W)
  2. Optional spatial augmentation on Train only (RandomCrop padding=4 fill=0 + RandomHFlip)
  3. Channel normalization (x - mean) / std
  4. Optional fixed spatial permutation (pixel / patch4 / patch8) applied LAST identically to Train/Val/Test
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets


@dataclass
class DataSplits:
    dataset_name: str
    train_x: torch.Tensor  # (N_train, C, H, W) float32 in [0, 1]
    train_y: torch.Tensor  # (N_train,) int64
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    mean: torch.Tensor  # (1, C, 1, 1)
    std: torch.Tensor   # (1, C, 1, 1)
    num_classes: int
    image_size: int
    in_channels: int


@dataclass
class SpatialPermutation:
    mode: str
    perm_indices: Optional[torch.Tensor]  # flattened spatial indices (H*W,)
    patch_size: int = 1

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Apply fixed spatial permutation identically across channels to (B, C, H, W)."""
        if self.mode == "none" or self.perm_indices is None:
            return x
        bsz, ch, h, w = x.shape
        idx = self.perm_indices.to(x.device)
        flat = x.reshape(bsz, ch, h * w)
        return flat.index_select(2, idx).reshape(bsz, ch, h, w)


def build_permutation(mode: str, image_size: int, perm_seed: int) -> SpatialPermutation:
    """Create a deterministic spatial permutation keeping RGB channel triplets intact."""
    if mode == "none":
        return SpatialPermutation(mode="none", perm_indices=None, patch_size=1)

    rng = np.random.default_rng(perm_seed)
    if mode == "pixel":
        perm = torch.from_numpy(rng.permutation(image_size * image_size).astype(np.int64))
        return SpatialPermutation(mode="pixel", perm_indices=perm, patch_size=1)

    if mode.startswith("patch"):
        p = int(mode.replace("patch", ""))
        if image_size % p != 0:
            raise ValueError(f"image_size {image_size} not divisible by patch size {p}")
        g = image_size // p
        patch_perm = rng.permutation(g * g)
        # Map each output spatial coordinate (y, x) to source flat index
        grid = np.arange(image_size * image_size, dtype=np.int64).reshape(g, p, g, p).transpose(0, 2, 1, 3)
        grid = grid.reshape(g * g, p * p)[patch_perm]
        grid = grid.reshape(g, g, p, p).transpose(0, 2, 1, 3).reshape(image_size * image_size)
        return SpatialPermutation(mode=mode, perm_indices=torch.from_numpy(grid.copy()), patch_size=p)

    raise ValueError(f"Unsupported permutation mode: {mode}")


def _stratified_split_indices(labels: np.ndarray, val_size: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per_class_val = val_size // len(classes)
    train_parts: List[np.ndarray] = []
    val_parts: List[np.ndarray] = []
    for c in classes:
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        val_parts.append(idx[:per_class_val])
        train_parts.append(idx[per_class_val:])
    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def nested_subset_indices(labels: torch.Tensor, fraction: float, seed: int) -> torch.Tensor:
    """Return stratified subset indices nested per seed (1% subset ⊂ 5% ⊂ ... ⊂ 100%)."""
    if fraction >= 1.0:
        return torch.arange(len(labels), dtype=torch.long)
    y_np = labels.cpu().numpy()
    rng = np.random.default_rng(seed + 900001)
    classes = np.unique(y_np)
    chosen: List[np.ndarray] = []
    for c in classes:
        idx = np.where(y_np == c)[0]
        rng.shuffle(idx)
        k = max(1, int(round(len(idx) * fraction)))
        chosen.append(idx[:k])
    merged = np.concatenate(chosen)
    rng.shuffle(merged)
    return torch.from_numpy(merged.astype(np.int64))


def load_dataset_splits(dataset_name: str, data_cfg: Dict) -> DataSplits:
    """Download/load CIFAR-10 or MNIST into RAM float32 tensors with deterministic Train/Val/Test."""
    root = str(data_cfg["root"])
    split_seed = int(data_cfg["split_seed"])
    ds_cfg = data_cfg[dataset_name]

    if dataset_name == "cifar10":
        tr_ds = datasets.CIFAR10(root=root, train=True, download=True)
        te_ds = datasets.CIFAR10(root=root, train=False, download=True)
        raw_train_x = torch.from_numpy(tr_ds.data).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
        raw_train_y = torch.tensor(tr_ds.targets, dtype=torch.long)
        test_x = torch.from_numpy(te_ds.data).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
        test_y = torch.tensor(te_ds.targets, dtype=torch.long)
    elif dataset_name == "mnist":
        tr_ds = datasets.MNIST(root=root, train=True, download=True)
        te_ds = datasets.MNIST(root=root, train=False, download=True)
        raw_train_x = tr_ds.data.unsqueeze(1).contiguous().float().div_(255.0)
        raw_train_y = tr_ds.targets.clone().long()
        test_x = te_ds.data.unsqueeze(1).contiguous().float().div_(255.0)
        test_y = te_ds.targets.clone().long()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    train_idx, val_idx = _stratified_split_indices(
        raw_train_y.numpy(), val_size=int(ds_cfg["val_size"]), seed=split_seed
    )
    mean = torch.tensor(ds_cfg["mean"], dtype=torch.float32).view(1, -1, 1, 1)
    std = torch.tensor(ds_cfg["std"], dtype=torch.float32).view(1, -1, 1, 1)

    return DataSplits(
        dataset_name=dataset_name,
        train_x=raw_train_x[train_idx].contiguous(),
        train_y=raw_train_y[train_idx].contiguous(),
        val_x=raw_train_x[val_idx].contiguous(),
        val_y=raw_train_y[val_idx].contiguous(),
        test_x=test_x.contiguous(),
        test_y=test_y.contiguous(),
        mean=mean,
        std=std,
        num_classes=int(ds_cfg["num_classes"]),
        image_size=int(ds_cfg["image_size"]),
        in_channels=int(ds_cfg["in_channels"]),
    )


def augment_batch(
    x: torch.Tensor,
    generator: torch.Generator,
    padding: int = 4,
    hflip: bool = True,
) -> torch.Tensor:
    """Vectorized RandomCrop(padding=4, fill=0) + RandomHorizontalFlip on raw [0, 1] batch."""
    bsz, _, h, w = x.shape
    device = x.device
    if padding > 0:
        padded = F.pad(x, (padding, padding, padding, padding), mode="constant", value=0.0)
        top = torch.randint(0, 2 * padding + 1, (bsz,), generator=generator, device=device)
        left = torch.randint(0, 2 * padding + 1, (bsz,), generator=generator, device=device)
        # Vectorized grid indexing for per-sample crop
        row_idx = top.view(bsz, 1, 1) + torch.arange(h, device=device).view(1, h, 1)
        col_idx = left.view(bsz, 1, 1) + torch.arange(w, device=device).view(1, 1, w)
        b_idx = torch.arange(bsz, device=device).view(bsz, 1, 1)
        out = padded[b_idx, :, row_idx, col_idx].permute(0, 3, 1, 2).contiguous()
    else:
        out = x

    if hflip:
        flip_mask = torch.rand((bsz,), generator=generator, device=device) < 0.5
        if flip_mask.any():
            out = out.clone()
            out[flip_mask] = torch.flip(out[flip_mask], dims=[3])
    return out


def normalize_batch(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean.to(x.device)) / std.to(x.device)


def shift_batch_zero_pad(
    x_raw: torch.Tensor,
    dx: int,
    dy: int,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Translate raw [0, 1] images by (dx, dy) pixels with constant zero fill, then normalize."""
    bsz, ch, h, w = x_raw.shape
    out = torch.zeros_like(x_raw)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)

    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)

    if src_x1 > src_x0 and src_y1 > src_y0:
        out[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = x_raw[:, :, src_y0:src_y1, src_x0:src_x1]
    return normalize_batch(out, mean, std)

