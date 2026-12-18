"""Zero-training post-hoc analysis: Grad-CAM, Attention Rollout, MLP weights, t-SNE, UpSet, Error Gallery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.manifold import TSNE

from src.data.datasets import load_dataset_splits, normalize_batch
from src.models import build_model


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def compute_gradcam(model: torch.nn.Module, xb: torch.Tensor, target_cls: torch.Tensor) -> np.ndarray:
    """Compute Grad-CAM maps (B, H_feat, W_feat) from last spatial conv feature map."""
    model.eval()
    xb = xb.clone().detach()
    feats = model.forward_spatial(xb)
    feats.retain_grad()
    logits = model.head(feats.mean(dim=(2, 3)))
    scores = logits.gather(1, target_cls.view(-1, 1)).sum()
    model.zero_grad(set_to_none=True)
    scores.backward()
    weights = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(dim=1))
    cam_np = cam.detach().cpu().numpy()
    out = []
    for c in cam_np:
        c_max = c.max()
        out.append(c / c_max if c_max > 1e-8 else c)
    return np.stack(out, axis=0)


@torch.no_grad()
def compute_attention_rollout(model: torch.nn.Module, xb: torch.Tensor, discard_ratio: float = 0.0) -> np.ndarray:
    """Compute ViT Attention Rollout from CLS token to spatial patch grid (B, G, G)."""
    model.eval()
    _, attns = model.forward_features(xb, return_attns=True)
    bsz, _, n_tok, _ = attns[0].shape
    eye = torch.eye(n_tok, device=xb.device).unsqueeze(0).expand(bsz, -1, -1)
    rollout = eye.clone()
    for attn in attns:
        # Average across heads
        a = attn.mean(dim=1)
        if discard_ratio > 0:
            flat = a.view(bsz, -1)
            k = int(flat.shape[1] * discard_ratio)
            if k > 0:
                thresh = flat.kthvalue(k, dim=1, keepdim=True).values.view(bsz, 1, 1)
                a = a.masked_fill(a < thresh, 0.0)
        a = a + eye
        a = a / a.sum(dim=-1, keepdim=True)
        rollout = torch.bmm(a, rollout)

    cls_to_patches = rollout[:, 0, 1:]
    g = model.grid_size
    maps = cls_to_patches.view(bsz, g, g).cpu().numpy()
    out = []
    for m in maps:
        m_min, m_max = m.min(), m.max()
        out.append((m - m_min) / (m_max - m_min + 1e-8))
    return np.stack(out, axis=0)


@torch.no_grad()
def extract_features(model: torch.nn.Module, family: str, x_norm: torch.Tensor, batch_size: int = 256) -> np.ndarray:
    model.eval()
    feats = []
    for i in range(0, len(x_norm), batch_size):
        xb = x_norm[i : i + batch_size]
        if family == "vit":
            f, _ = model.forward_features(xb, return_attns=False)
        else:
            f = model.forward_features(xb)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-training post-hoc interpretability and failure analysis.")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--logs", default="logs")
    parser.add_argument("--results", default="results")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    base_cfg = yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8"))
    logs_dir = Path(args.logs)
    results_dir = Path(args.results)
    results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = load_dataset_splits("cifar10", base_cfg["data"])
    ds_cfg = base_cfg["data"]["cifar10"]

    models: Dict[str, torch.nn.Module] = {}
    preds: Dict[str, Dict[str, np.ndarray]] = {}
    for fam in ("mlp", "cnn", "vit"):
        run_dir = logs_dir / f"exp1_cifar10_{fam}_s{args.seed}"
        ckpt = torch.load(run_dir / "selected.pt", map_location=device, weights_only=True)
        m = build_model(ckpt["spec"]["model_cfg"], ds_cfg).to(device)
        m.load_state_dict({k: v.to(device) for k, v in ckpt["model_state"].items()})
        m.eval()
        models[fam] = m
        npz = np.load(run_dir / "test_predictions.npz")
        preds[fam] = {k: npz[k] for k in npz.files}

    y_true = preds["cnn"]["y_true"]
    correct_flags = {fam: (preds[fam]["y_pred"] == y_true).astype(int) for fam in ("mlp", "cnn", "vit")}

    # 1. UpSet error-overlap pattern table (0 = wrong, 1 = correct)
    pattern_counts: Dict[str, int] = {}
    for i in range(len(y_true)):
        pat = f"{correct_flags['mlp'][i]}{correct_flags['cnn'][i]}{correct_flags['vit'][i]}"
        pattern_counts[pat] = pattern_counts.get(pat, 0) + 1
    upset_rows = [{"pattern_mlp_cnn_vit": k, "count": v} for k, v in sorted(pattern_counts.items())]
    pd.DataFrame(upset_rows).to_csv(results_dir / "upset_counts.csv", index=False, encoding="utf-8-sig")

    # 2. High-confidence failure gallery: select diverse error patterns with max wrong probability
    wrong_any = (correct_flags["mlp"] == 0) | (correct_flags["cnn"] == 0) | (correct_flags["vit"] == 0)
    wrong_indices = np.where(wrong_any)[0]
    gallery_indices: List[int] = []
    # Pick top high-confidence all-wrong, cnn-only-right, vit-only-wrong, etc.
    for pat in ["000", "000", "011", "101", "110", "001", "010", "100"]:
        cands = [
            int(idx)
            for idx in wrong_indices
            if idx not in gallery_indices
            and f"{correct_flags['mlp'][idx]}{correct_flags['cnn'][idx]}{correct_flags['vit'][idx]}" == pat
        ]
        if cands:
            best_idx = max(
                cands,
                key=lambda idx: max(
                    float(preds[f]["probs"][idx].max()) if correct_flags[f][idx] == 0 else 0.0
                    for f in ("mlp", "cnn", "vit")
                ),
            )
            gallery_indices.append(best_idx)

    gallery_rows = []
    for idx in gallery_indices:
        gallery_rows.append(
            {
                "test_idx": idx,
                "true_label": CIFAR10_CLASSES[int(y_true[idx])],
                "mlp_pred": CIFAR10_CLASSES[int(preds["mlp"]["y_pred"][idx])],
                "mlp_conf": float(preds["mlp"]["probs"][idx].max()),
                "cnn_pred": CIFAR10_CLASSES[int(preds["cnn"]["y_pred"][idx])],
                "cnn_conf": float(preds["cnn"]["probs"][idx].max()),
                "vit_pred": CIFAR10_CLASSES[int(preds["vit"]["y_pred"][idx])],
                "vit_conf": float(preds["vit"]["probs"][idx].max()),
            }
        )
    pd.DataFrame(gallery_rows).to_csv(results_dir / "high_conf_errors.csv", index=False, encoding="utf-8-sig")

    # 3. Grad-CAM & Attention Rollout on 6 representative correctly predicted images (different classes)
    all_correct = np.where((correct_flags["mlp"] == 1) & (correct_flags["cnn"] == 1) & (correct_flags["vit"] == 1))[0]
    sample_indices: List[int] = []
    seen_cls = set()
    for idx in all_correct:
        c = int(y_true[idx])
        if c not in seen_cls:
            sample_indices.append(int(idx))
            seen_cls.add(c)
        if len(sample_indices) == 6:
            break

    raw_samples = splits.test_x[sample_indices].to(device)
    norm_samples = normalize_batch(raw_samples, splits.mean, splits.std)
    target_cls = splits.test_y[sample_indices].to(device)

    gradcams = compute_gradcam(models["cnn"], norm_samples, target_cls)
    rollouts = compute_attention_rollout(models["vit"], norm_samples)

    # 4. First-layer weights (CNN 3x3 kernels & MLP top-variance 32x32x3 templates)
    cnn_kernels = models["cnn"].stem_conv.weight.detach().cpu().numpy()  # (C, 3, 3, 3)
    mlp_templates = models["mlp"].first_layer_weight_images().cpu().numpy()  # (W, 3, 32, 32)
    top_var_idx = np.argsort(mlp_templates.var(axis=(1, 2, 3)))[::-1][:16]
    mlp_top_templates = mlp_templates[top_var_idx]

    # 5. t-SNE on 1,500 stratified test samples (150 per class)
    tsne_idx: List[int] = []
    y_np = splits.test_y.numpy()
    for c in range(10):
        tsne_idx.extend(np.where(y_np == c)[0][:150].tolist())
    tsne_x = normalize_batch(splits.test_x[tsne_idx].to(device), splits.mean, splits.std)
    tsne_y = y_np[tsne_idx]

    tsne_coords = {}
    for fam in ("mlp", "cnn", "vit"):
        feats = extract_features(models[fam], fam, tsne_x)
        emb = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto").fit_transform(feats)
        tsne_coords[f"tsne_{fam}"] = emb.astype(np.float32)

    np.savez_compressed(
        results_dir / "posthoc_artifacts.npz",
        sample_imgs=splits.test_x[sample_indices].numpy(),
        sample_labels=y_true[sample_indices],
        gradcams=gradcams.astype(np.float32),
        rollouts=rollouts.astype(np.float32),
        cnn_kernels=cnn_kernels.astype(np.float32),
        mlp_templates=mlp_top_templates.astype(np.float32),
        gallery_imgs=splits.test_x[gallery_indices].numpy(),
        tsne_y=tsne_y.astype(np.int64),
        **tsne_coords,
    )
    print(f"Saved post-hoc analysis artifacts to {results_dir}/posthoc_artifacts.npz")


if __name__ == "__main__":
    main()

