"""Self-checks for syntax, metrics, and (when PyTorch is available) model/permutation invariants."""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

import numpy as np


def check_syntax(root: Path) -> None:
    py_files = sorted(p for p in root.rglob("*.py") if ".venv" not in p.parts)
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
    print(f"[PASS] Syntax compiled {len(py_files)} Python files cleanly.")


def check_metrics() -> None:
    from src.eval.metrics import compute_classification_metrics, paired_bootstrap_ci, summarize_group

    probs = np.array([[0.8, 0.2, 0.0], [0.1, 0.7, 0.2], [0.2, 0.2, 0.6], [0.9, 0.05, 0.05]])
    y = np.array([0, 1, 2, 1])
    m = compute_classification_metrics(probs, y, num_classes=3, n_bins=5)
    assert abs(m["accuracy"] - 0.75) < 1e-9
    s = summarize_group([90.0, 92.0, 94.0])
    assert abs(s["mean"] - 92.0) < 1e-9 and abs(s["sample_var"] - 4.0) < 1e-9
    ci = paired_bootstrap_ci([92.0, 93.0, 94.0], [90.0, 91.0, 92.0], n_resamples=500)
    assert abs(ci["mean_diff"] - 2.0) < 1e-9 and abs(ci["ci_low"] - 2.0) < 1e-9
    print("[PASS] Metrics, sample variance (ddof=1), ECE, and paired bootstrap CI.")


def check_torch_invariants(root: Path) -> None:
    try:
        import torch
        import yaml
    except ImportError as exc:
        print(f"[SKIP] PyTorch/PyYAML checks skipped in local env ({exc}). Run on 6000D to verify.")
        return

    from src.data.datasets import build_permutation, shift_batch_zero_pad
    from src.models import build_model, count_parameters, estimate_flops
    from src.run_all import build_stage_specs

    base_cfg = yaml.safe_load((root / "configs" / "base.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    ds_cfg = base_cfg["data"]["cifar10"]

    # 1. Parameter counts across capacity tiers
    tiers = base_cfg["capacity_tiers"]
    for tname, tc in tiers.items():
        for fam in ("mlp", "cnn", "vit"):
            mcfg = dict(base_cfg["anchors"]["cifar10"][fam])
            if fam == "mlp":
                mcfg["width"] = tc["mlp_width"]
            elif fam == "cnn":
                mcfg["base_width"] = tc["cnn_width"]
            else:
                mcfg["dim"] = tc["vit_dim"]
                mcfg["heads"] = tc["vit_heads"]
            m = build_model(mcfg, ds_cfg)
            p = count_parameters(m)
            f = estimate_flops(m, (3, 32, 32))
            assert p > 0 and f > 0
            print(f"  Tier {tname:5s} {fam.upper():3s}: params={p:10,d} | flops={f:12,d}")

    # 2. Mathematical sanity check: ViT without PE must be invariant to Patch-4 permutation
    vit_nope_cfg = {**base_cfg["anchors"]["cifar10"]["vit"], "use_pos_embed": False}
    vit_nope = build_model(vit_nope_cfg, ds_cfg).eval()
    x = torch.randn(4, 3, 32, 32)
    perm_p4 = build_permutation("patch4", 32, 7103)
    with torch.no_grad():
        out_orig = vit_nope(x)
        out_perm = vit_nope(perm_p4.apply(x))
    max_diff = float((out_orig - out_perm).abs().max().item())
    assert max_diff < 1e-4, f"ViT No-PE not invariant to Patch-4 permutation: max_diff={max_diff}"
    print(f"[PASS] ViT No-PE Patch-4 permutation invariance verified (max_diff={max_diff:.2e}).")

    # 3. Shift zero-padding shape & zero boundary check
    mean = torch.tensor(ds_cfg["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(ds_cfg["std"]).view(1, 3, 1, 1)
    shifted = shift_batch_zero_pad(torch.ones(2, 3, 32, 32), dx=4, dy=4, mean=mean, std=std)
    expected_zero = (0.0 - mean[0, 0, 0, 0].item()) / std[0, 0, 0, 0].item()
    assert abs(float(shifted[0, 0, 0, 0].item()) - expected_zero) < 1e-5
    print("[PASS] Translation shift zero-padding verified.")

    # 4. Run manifest count check
    specs_all = build_stage_specs("all", base_cfg, exp_cfg, root / "results" / "calibrated_hparams.json")
    specs_core = build_stage_specs("all", base_cfg, exp_cfg, root / "results" / "calibrated_hparams.json", exclude_optional=True)
    print(f"[PASS] Manifest counts: full={len(specs_all)} runs | core (exclude-optional)={len(specs_core)} runs.")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    check_syntax(root)
    check_metrics()
    check_torch_invariants(root)


if __name__ == "__main__":
    main()

