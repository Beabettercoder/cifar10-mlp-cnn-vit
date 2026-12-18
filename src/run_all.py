"""Staged experiment manifest builder, calibration selector, and parallel/resumable runner."""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import hashlib
from dataclasses import asdict, replace
import yaml

from src.spec import RunSpec
from src.eval.aggregate import aggregate_all


def _load_yaml(path: str | Path) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _get_calibrated(calib_path: Path, base_cfg: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    defaults = copy.deepcopy(base_cfg["default_hparams"])
    if not calib_path.exists():
        return defaults
    saved = json.loads(calib_path.read_text(encoding="utf-8"))
    selected = saved.get("selected", {})
    defaults.update(selected)
    return defaults


def _select_hparams(
    calib: Dict[str, Dict[str, float]],
    family: str,
    model_cfg: Dict[str, Any],
    data_fraction: float,
    tier: str = "1.0M",
) -> Dict[str, float]:
    # Prefer regime-specific calibrated hyperparameters when available, falling back to anchor.
    if data_fraction <= 0.05 and f"{family}_lowdata" in calib:
        return calib[f"{family}_lowdata"]
    if tier == "10.0M" and f"{family}_10m" in calib:
        return calib[f"{family}_10m"]

    if family == "mlp":
        depth = int(model_cfg.get("depth", 4))
        res = bool(model_cfg.get("residual", False))
        use_norm = bool(model_cfg.get("use_norm", True))
        if not use_norm and depth >= 16:
            key = "mlp_nonorm_res" if res else "mlp_nonorm_plain"
            if key in calib:
                return calib[key]
        if depth >= 16:
            key = "mlp_deep_res" if res else "mlp_deep_plain"
            if key in calib:
                return calib[key]
    elif family == "cnn":
        bps = int(model_cfg.get("blocks_per_stage", 2))
        res = bool(model_cfg.get("residual", True))
        use_norm = bool(model_cfg.get("use_norm", True))
        if not use_norm and bps >= 5:
            key = "cnn_nonorm_res" if res else "cnn_nonorm_plain"
            if key in calib:
                return calib[key]
        if bps >= 5:
            key = "cnn_deep_res" if res else "cnn_deep_plain"
            if key in calib:
                return calib[key]
    elif family == "vit":
        depth = int(model_cfg.get("depth", 4))
        res = bool(model_cfg.get("attn_residual", True)) and bool(model_cfg.get("mlp_residual", True))
        if depth >= 8:
            key = "vit_deep_res" if res else "vit_deep_nores"
            if key in calib:
                return calib[key]

    return calib[family]


def build_stage_specs(
    stage: str,
    base_cfg: Dict[str, Any],
    exp_cfg: Dict[str, Any],
    calib_path: Path,
    exclude_optional: bool = False,
) -> List[RunSpec]:
    specs: List[RunSpec] = []
    tr = base_cfg["training"]
    batch_size = int(tr["batch_size"])
    c_epochs = int(tr["cifar10_epochs"])
    m_epochs = int(tr["mnist_epochs"])
    prec_default = str(tr["precision"])
    anchors_c = base_cfg["anchors"]["cifar10"]
    anchors_m = base_cfg["anchors"]["mnist"]
    calib = _get_calibrated(calib_path, base_cfg)

    def add(spec: RunSpec) -> None:
        if exclude_optional and spec.optional_prunable:
            return
        specs.append(spec)

    if stage in ("all", "stage1_calibrate"):
        s1 = exp_cfg["stages"]["stage1_calibrate"]
        cal_seed = int(s1["seed"])
        edge_ep = int(s1["edge_epochs"])
        # Exp 0a: 3 anchor models x 5 LR x 2 WD = 30 runs
        for fam in ("mlp", "cnn", "vit"):
            for lr in exp_cfg["lr_grid_anchor"]:
                for wd in exp_cfg["wd_grid_anchor"]:
                    add(
                        RunSpec(
                            run_id=f"exp0a_{fam}_lr{lr:.0e}_wd{wd:.0e}_s{cal_seed}",
                            stage="stage1_calibrate",
                            group=f"exp0a_anchor_{fam}",
                            dataset="cifar10",
                            model_family=fam,
                            model_cfg=copy.deepcopy(anchors_c[fam]),
                            seed=cal_seed,
                            lr=float(lr),
                            weight_decay=float(wd),
                            epochs=edge_ep,
                            batch_size=batch_size,
                            precision=prec_default,
                            save_checkpoint=False,
                        )
                    )
        # Exp 0b: Extreme regimes (6 deep models + 3 10M models + 3 1% low-data) x 3 LRs = 36 runs
        # Note: Exp 0b uses 3-point grid [1e-4, 3e-4, 1e-3] for deep plain/nonorm or [3e-4, 1e-3, 3e-3]
        edge_lrs = exp_cfg["lr_grid_edge"][1:]
        deep_lrs = exp_cfg["lr_grid_edge"][:3]
        tiers = base_cfg["capacity_tiers"]
        edge_targets = [
            ("mlp_deep_plain", "mlp", {"family": "mlp", "width": 256, "depth": 32, "residual": False, "use_norm": True, "norm_type": "bn", "activation": "gelu"}, 1.0, "fp32", deep_lrs),
            ("mlp_deep_res", "mlp", {"family": "mlp", "width": 256, "depth": 32, "residual": True, "use_norm": True, "norm_type": "bn", "activation": "gelu"}, 1.0, "fp32", edge_lrs),
            ("cnn_deep_plain", "cnn", {"family": "cnn", "base_width": 32, "blocks_per_stage": 9, "residual": False, "use_norm": True}, 1.0, "fp32", deep_lrs),
            ("cnn_deep_res", "cnn", {"family": "cnn", "base_width": 32, "blocks_per_stage": 9, "residual": True, "use_norm": True}, 1.0, "fp32", edge_lrs),
            ("vit_deep_res", "vit", {"family": "vit", "patch_size": 4, "dim": 160, "depth": 12, "heads": 4, "mlp_ratio": 3.0, "use_pos_embed": True, "attn_residual": True, "mlp_residual": True, "use_norm": True}, 1.0, "fp32", edge_lrs),
            ("vit_deep_nores", "vit", {"family": "vit", "patch_size": 4, "dim": 160, "depth": 12, "heads": 4, "mlp_ratio": 3.0, "use_pos_embed": True, "attn_residual": False, "mlp_residual": False, "use_norm": True}, 1.0, "fp32", deep_lrs),
            ("mlp_10m", "mlp", {**copy.deepcopy(anchors_c["mlp"]), "width": tiers["10.0M"]["mlp_width"]}, 1.0, prec_default, deep_lrs),
            ("cnn_10m", "cnn", {**copy.deepcopy(anchors_c["cnn"]), "base_width": tiers["10.0M"]["cnn_width"]}, 1.0, prec_default, edge_lrs),
            ("vit_10m", "vit", {**copy.deepcopy(anchors_c["vit"]), "dim": tiers["10.0M"]["vit_dim"], "heads": tiers["10.0M"]["vit_heads"]}, 1.0, prec_default, deep_lrs),
            ("mlp_lowdata", "mlp", copy.deepcopy(anchors_c["mlp"]), 0.01, prec_default, edge_lrs),
            ("cnn_lowdata", "cnn", copy.deepcopy(anchors_c["cnn"]), 0.01, prec_default, edge_lrs),
            ("vit_lowdata", "vit", copy.deepcopy(anchors_c["vit"]), 0.01, prec_default, edge_lrs),
            # Exp 0c: Dedicated No-Norm deep calibration (4 models x 3 LRs = 12 runs)
            ("mlp_nonorm_plain", "mlp", {"family": "mlp", "width": 256, "depth": 32, "residual": False, "use_norm": False, "activation": "gelu"}, 1.0, "fp32", exp_cfg["stages"]["stage1_calibrate"]["no_norm_lr_grid"]),
            ("mlp_nonorm_res", "mlp", {"family": "mlp", "width": 256, "depth": 32, "residual": True, "use_norm": False, "activation": "gelu", "res_branch_scale": "inv_sqrt_blocks"}, 1.0, "fp32", exp_cfg["stages"]["stage1_calibrate"]["no_norm_lr_grid"]),
            ("cnn_nonorm_plain", "cnn", {"family": "cnn", "base_width": 32, "blocks_per_stage": 9, "residual": False, "use_norm": False}, 1.0, "fp32", exp_cfg["stages"]["stage1_calibrate"]["no_norm_lr_grid"]),
            ("cnn_nonorm_res", "cnn", {"family": "cnn", "base_width": 32, "blocks_per_stage": 9, "residual": True, "use_norm": False, "res_branch_scale": "inv_sqrt_blocks"}, 1.0, "fp32", exp_cfg["stages"]["stage1_calibrate"]["no_norm_lr_grid"]),
        ]
        for group_name, fam, mcfg, frac, prec, lrs in edge_targets:
            wd = float(calib[fam]["weight_decay"])
            total_steps = 10000 if frac < 1.0 else None
            for lr in lrs:
                add(
                    RunSpec(
                        run_id=f"exp0b_{group_name}_lr{lr:.0e}_s{cal_seed}",
                        stage="stage1_calibrate",
                        group=group_name,
                        dataset="cifar10",
                        model_family=fam,
                        model_cfg=mcfg,
                        seed=cal_seed,
                        lr=float(lr),
                        weight_decay=wd,
                        epochs=edge_ep,
                        batch_size=batch_size,
                        data_fraction=frac,
                        total_steps=total_steps,
                        eval_every_steps=(351 if total_steps else None),
                        select_checkpoint=("last" if frac < 1.0 else "best_val"),
                        precision=prec,
                        save_checkpoint=False,
                    )
                )

    if stage in ("all", "stage2_main"):
        s2 = exp_cfg["stages"]["stage2_main"]
        for fam in ("mlp", "cnn", "vit"):
            hp = calib[fam]
            for seed in s2["cifar10_seeds"]:
                add(
                    RunSpec(
                        run_id=f"exp1_cifar10_{fam}_s{seed}",
                        stage="stage2_main",
                        group="exp1_cifar10_anchor",
                        dataset="cifar10",
                        model_family=fam,
                        model_cfg=copy.deepcopy(anchors_c[fam]),
                        seed=int(seed),
                        lr=float(hp["lr"]),
                        weight_decay=float(hp["weight_decay"]),
                        epochs=c_epochs,
                        batch_size=batch_size,
                        precision=prec_default,
                        eval_shifts=True,
                        notes="Canonical anchor (~1M). Residual form differs across families; see Exp 4 for paired residual effect.",
                    )
                )
            for seed in s2["mnist_seeds"]:
                add(
                    RunSpec(
                        run_id=f"exp1_mnist_{fam}_s{seed}",
                        stage="stage2_main",
                        group="exp1_mnist_saturation",
                        dataset="mnist",
                        model_family=fam,
                        model_cfg=copy.deepcopy(anchors_m[fam]),
                        seed=int(seed),
                        lr=float(hp["lr"]),
                        weight_decay=float(hp["weight_decay"]),
                        epochs=m_epochs,
                        batch_size=batch_size,
                        augment=False,
                        precision=prec_default,
                        save_checkpoint=False,
                    )
                )
            for seed in s2["mnist_perm_seeds"]:
                add(
                    RunSpec(
                        run_id=f"exp1_mnist_perm_{fam}_s{seed}",
                        stage="stage2_main",
                        group="exp1_mnist_perm",
                        dataset="mnist",
                        model_family=fam,
                        model_cfg=copy.deepcopy(anchors_m[fam]),
                        seed=int(seed),
                        lr=float(hp["lr"]),
                        weight_decay=float(hp["weight_decay"]),
                        epochs=m_epochs,
                        batch_size=batch_size,
                        augment=False,
                        permutation="pixel",
                        precision=prec_default,
                        save_checkpoint=False,
                    )
                )

    if stage in ("all", "stage3_scaling"):
        s3 = exp_cfg["stages"]["stage3_scaling"]
        tiers = base_cfg["capacity_tiers"]
        for tier in s3["tiers"]:
            tc = tiers[tier]
            for fam in ("mlp", "cnn", "vit"):
                mcfg = copy.deepcopy(anchors_c[fam])
                if fam == "mlp":
                    mcfg["width"] = int(tc["mlp_width"])
                elif fam == "cnn":
                    mcfg["base_width"] = int(tc["cnn_width"])
                else:
                    mcfg["dim"] = int(tc["vit_dim"])
                    mcfg["heads"] = int(tc["vit_heads"])
                hp = _select_hparams(calib, fam, mcfg, 1.0, tier=tier)
                for seed in s3["seeds"]:
                    add(
                        RunSpec(
                            run_id=f"exp2_scale_{tier}_{fam}_s{seed}",
                            stage="stage3_scaling",
                            group=f"exp2_scale_{tier}",
                            dataset="cifar10",
                            model_family=fam,
                            model_cfg=mcfg,
                            seed=int(seed),
                            lr=float(hp["lr"]),
                            weight_decay=float(hp["weight_decay"]),
                            epochs=c_epochs,
                            batch_size=batch_size,
                            precision=prec_default,
                            save_checkpoint=False,
                        )
                    )

    if stage in ("all", "stage4_spatial"):
        s4 = exp_cfg["stages"]["stage4_spatial"]
        for ptype in s4["perm_5_types"]:
            for fam in ("mlp", "cnn", "vit"):
                hp = calib[fam]
                for seed in s4["perm_5_seeds"]:
                    add(
                        RunSpec(
                            run_id=f"exp3_perm_{ptype}_{fam}_s{seed}",
                            stage="stage4_spatial",
                            group=f"exp3_perm_{ptype}",
                            dataset="cifar10",
                            model_family=fam,
                            model_cfg=copy.deepcopy(anchors_c[fam]),
                            seed=int(seed),
                            lr=float(hp["lr"]),
                            weight_decay=float(hp["weight_decay"]),
                            epochs=c_epochs,
                            batch_size=batch_size,
                            permutation=ptype,
                            precision=prec_default,
                            save_checkpoint=False,
                        )
                    )
        for ptype in s4["perm_optional_types"]:
            for fam in ("mlp", "cnn", "vit"):
                hp = calib[fam]
                for seed in s4["perm_optional_seeds"]:
                    add(
                        RunSpec(
                            run_id=f"exp3_perm_{ptype}_{fam}_s{seed}",
                            stage="stage4_spatial",
                            group=f"exp3_perm_{ptype}",
                            dataset="cifar10",
                            model_family=fam,
                            model_cfg=copy.deepcopy(anchors_c[fam]),
                            seed=int(seed),
                            lr=float(hp["lr"]),
                            weight_decay=float(hp["weight_decay"]),
                            epochs=c_epochs,
                            batch_size=batch_size,
                            permutation=ptype,
                            precision=prec_default,
                            save_checkpoint=False,
                            optional_prunable=True,
                        )
                    )
        # No-aug baseline (for translation shift comparison against augmented anchor)
        for fam in ("mlp", "cnn", "vit"):
            hp = calib[fam]
            for seed in s4["no_aug_seeds"]:
                add(
                    RunSpec(
                        run_id=f"exp3_noaug_{fam}_s{seed}",
                        stage="stage4_spatial",
                        group="exp3_noaug",
                        dataset="cifar10",
                        model_family=fam,
                        model_cfg=copy.deepcopy(anchors_c[fam]),
                        seed=int(seed),
                        lr=float(hp["lr"]),
                        weight_decay=float(hp["weight_decay"]),
                        epochs=c_epochs,
                        batch_size=batch_size,
                        augment=False,
                        precision=prec_default,
                        save_checkpoint=False,
                        eval_shifts=True,
                    )
                )
        # ViT No-PE & Sanity check (No-PE + Patch-4 perm)
        vit_hp = calib["vit"]
        vit_nope = {**copy.deepcopy(anchors_c["vit"]), "use_pos_embed": False}
        for seed in s4["vit_no_pe_seeds"]:
            add(
                RunSpec(
                    run_id=f"exp3_vit_nope_s{seed}",
                    stage="stage4_spatial",
                    group="exp3_vit_nope",
                    dataset="cifar10",
                    model_family="vit",
                    model_cfg=vit_nope,
                    seed=int(seed),
                    lr=float(vit_hp["lr"]),
                    weight_decay=float(vit_hp["weight_decay"]),
                    epochs=c_epochs,
                    batch_size=batch_size,
                    precision=prec_default,
                    save_checkpoint=False,
                )
            )
        for seed in s4["vit_sanity_seeds"]:
            add(
                RunSpec(
                    run_id=f"exp3_vit_sanity_nope_patch4_s{seed}",
                    stage="stage4_spatial",
                    group="exp3_vit_sanity_nope_patch4",
                    dataset="cifar10",
                    model_family="vit",
                    model_cfg=vit_nope,
                    seed=int(seed),
                    lr=float(vit_hp["lr"]),
                    weight_decay=float(vit_hp["weight_decay"]),
                    epochs=c_epochs,
                    batch_size=batch_size,
                    permutation="patch4",
                    precision=prec_default,
                    save_checkpoint=False,
                    notes="Sanity check: ViT No-PE should be invariant to Patch-4 permutation.",
                )
            )
        for ps in s4["vit_patch_sizes"] + s4["vit_patch_optional"]:
            is_opt = ps in s4["vit_patch_optional"]
            mcfg = {**copy.deepcopy(anchors_c["vit"]), "patch_size": int(ps)}
            for seed in s4["vit_patch_seeds"]:
                add(
                    RunSpec(
                        run_id=f"exp3_vit_patch{ps}_s{seed}",
                        stage="stage4_spatial",
                        group=f"exp3_vit_patch{ps}",
                        dataset="cifar10",
                        model_family="vit",
                        model_cfg=mcfg,
                        seed=int(seed),
                        lr=float(vit_hp["lr"]),
                        weight_decay=float(vit_hp["weight_decay"]),
                        epochs=c_epochs,
                        batch_size=batch_size,
                        precision=prec_default,
                        save_checkpoint=False,
                        optional_prunable=is_opt,
                    )
                )
        # Step-matched data efficiency curve (last checkpoint to prevent Val leakage > Train size)
        tot_steps = int(s4["data_total_steps"])
        eval_steps = int(s4["data_eval_every_steps"])
        for frac in s4["data_fractions"]:
            pct = int(round(frac * 100))
            for fam in ("mlp", "cnn", "vit"):
                mcfg = copy.deepcopy(anchors_c[fam])
                hp = _select_hparams(calib, fam, mcfg, float(frac))
                for seed in s4["data_seeds"]:
                    add(
                        RunSpec(
                            run_id=f"exp3_data_{pct}pct_{fam}_s{seed}",
                            stage="stage4_spatial",
                            group=f"exp3_data_{pct}pct",
                            dataset="cifar10",
                            model_family=fam,
                            model_cfg=mcfg,
                            seed=int(seed),
                            lr=float(hp["lr"]),
                            weight_decay=float(hp["weight_decay"]),
                            epochs=c_epochs,
                            batch_size=batch_size,
                            data_fraction=float(frac),
                            total_steps=tot_steps,
                            eval_every_steps=eval_steps,
                            select_checkpoint="last",
                            precision=prec_default,
                            save_checkpoint=False,
                        )
                    )

    if stage in ("all", "stage5_depth_res"):
        s5 = exp_cfg["stages"]["stage5_depth_res"]
        seeds = [int(s) for s in s5["seeds"]]
        prec = str(s5["precision"])  # fp32 for exact gradient norms
        g_epochs = [int(e) for e in s5["grad_log_epochs"]]

        # MLP Depth x Residual (L=4 Plain reuses Exp 1a MLP; L=1 Plain=Res)
        mlp_w = int(s5["mlp"]["width"])
        for depth in s5["mlp"]["depths"]:
            modes = [False] if depth == 1 else [False, True]
            for res in modes:
                if depth == 4 and not res:
                    continue  # Reuses Exp 1a PlainMLP-L4
                tag = "res" if res else "plain"
                mcfg = {"family": "mlp", "width": mlp_w, "depth": int(depth), "residual": res, "use_norm": True, "norm_type": "bn", "activation": "gelu"}
                hp = _select_hparams(calib, "mlp", mcfg, 1.0)
                for seed in seeds:
                    add(
                        RunSpec(
                            run_id=f"exp4_mlp_d{depth}_{tag}_bn_s{seed}",
                            stage="stage5_depth_res",
                            group=f"exp4_mlp_d{depth}_{tag}_bn",
                            dataset="cifar10",
                            model_family="mlp",
                            model_cfg=mcfg,
                            seed=seed,
                            lr=float(hp["lr"]),
                            weight_decay=float(hp["weight_decay"]),
                            epochs=c_epochs,
                            batch_size=batch_size,
                            precision=prec,
                            log_grad_norms=True,
                            grad_log_epochs=g_epochs,
                            save_checkpoint=False,
                        )
                    )
        # MLP No-Norm controls
        for depth in s5["mlp"]["no_norm_depths"]:
            for res in (False, True):
                tag = "res" if res else "plain"
                mcfg = {"family": "mlp", "width": mlp_w, "depth": int(depth), "residual": res, "use_norm": False, "activation": "gelu", "res_branch_scale": "inv_sqrt_blocks"}
                hp = _select_hparams(calib, "mlp", mcfg, 1.0)
                for seed in seeds:
                    add(
                        RunSpec(
                            run_id=f"exp4_mlp_d{depth}_{tag}_nonorm_s{seed}",
                            stage="stage5_depth_res",
                            group=f"exp4_mlp_d{depth}_{tag}_nonorm",
                            dataset="cifar10",
                            model_family="mlp",
                            model_cfg=mcfg,
                            seed=seed,
                            lr=float(hp["lr"]),
                            weight_decay=float(hp["weight_decay"]),
                            epochs=c_epochs,
                            batch_size=batch_size,
                            precision=prec,
                            log_grad_norms=True,
                            grad_log_epochs=g_epochs,
                            save_checkpoint=False,
                        )
                    )

        # CNN Depth x Residual (uniform [32, 64, 128] width across 6n+2 depths)
        cnn_w = int(s5["cnn"]["base_width"])
        for bps in s5["cnn"]["blocks_per_stage"]:
            layers = 6 * int(bps) + 2
            for res in (False, True):
                tag = "res" if res else "plain"
                mcfg = {"family": "cnn", "base_width": cnn_w, "blocks_per_stage": int(bps), "residual": res, "use_norm": True}
                hp = _select_hparams(calib, "cnn", mcfg, 1.0)
                for seed in seeds:
                    add(
                        RunSpec(
                            run_id=f"exp4_cnn_d{layers}_{tag}_bn_s{seed}",
                            stage="stage5_depth_res",
                            group=f"exp4_cnn_d{layers}_{tag}_bn",
                            dataset="cifar10",
                            model_family="cnn",
                            model_cfg=mcfg,
                            seed=seed,
                            lr=float(hp["lr"]),
                            weight_decay=float(hp["weight_decay"]),
                            epochs=c_epochs,
                            batch_size=batch_size,
                            precision=prec,
                            log_grad_norms=True,
                            grad_log_epochs=g_epochs,
                            save_checkpoint=False,
                        )
                    )
        # CNN No-BN controls
        for bps in s5["cnn"]["no_norm_blocks_per_stage"]:
            layers = 6 * int(bps) + 2
            for res in (False, True):
                tag = "res" if res else "plain"
                mcfg = {"family": "cnn", "base_width": cnn_w, "blocks_per_stage": int(bps), "residual": res, "use_norm": False, "res_branch_scale": "inv_sqrt_blocks"}
                hp = _select_hparams(calib, "cnn", mcfg, 1.0)
                for seed in seeds:
                    add(
                        RunSpec(
                            run_id=f"exp4_cnn_d{layers}_{tag}_nonorm_s{seed}",
                            stage="stage5_depth_res",
                            group=f"exp4_cnn_d{layers}_{tag}_nonorm",
                            dataset="cifar10",
                            model_family="cnn",
                            model_cfg=mcfg,
                            seed=seed,
                            lr=float(hp["lr"]),
                            weight_decay=float(hp["weight_decay"]),
                            epochs=c_epochs,
                            batch_size=batch_size,
                            precision=prec,
                            log_grad_norms=True,
                            grad_log_epochs=g_epochs,
                            save_checkpoint=False,
                        )
                    )

        # ViT Depth x Residual (L=4 Full-Res reuses Exp 1a ViT)
        vcfg = s5["vit"]
        for depth in vcfg["depths"]:
            for full_res in (True, False):
                if depth == 4 and full_res:
                    continue  # Reuses Exp 1a ViT-L4
                tag = "fullres" if full_res else "nores"
                mcfg = {
                    "family": "vit",
                    "patch_size": int(vcfg["patch_size"]),
                    "dim": int(vcfg["dim"]),
                    "depth": int(depth),
                    "heads": int(vcfg["heads"]),
                    "mlp_ratio": float(vcfg["mlp_ratio"]),
                    "use_pos_embed": True,
                    "attn_residual": full_res,
                    "mlp_residual": full_res,
                    "pool": "cls",
                    "use_norm": True,
                }
                hp = _select_hparams(calib, "vit", mcfg, 1.0)
                for seed in seeds:
                    add(
                        RunSpec(
                            run_id=f"exp4_vit_d{depth}_{tag}_s{seed}",
                            stage="stage5_depth_res",
                            group=f"exp4_vit_d{depth}_{tag}",
                            dataset="cifar10",
                            model_family="vit",
                            model_cfg=mcfg,
                            seed=seed,
                            lr=float(hp["lr"]),
                            weight_decay=float(hp["weight_decay"]),
                            epochs=c_epochs,
                            batch_size=batch_size,
                            precision=prec,
                            log_grad_norms=True,
                            grad_log_epochs=g_epochs,
                            save_checkpoint=False,
                        )
                    )
        # Optional ViT sublayer residual ablation
        for depth in vcfg["sublayer_ablation_depths_optional"]:
            for sub_tag, attn_r, mlp_r in [("no_attn_res", False, True), ("no_mlp_res", True, False)]:
                mcfg = {
                    "family": "vit",
                    "patch_size": int(vcfg["patch_size"]),
                    "dim": int(vcfg["dim"]),
                    "depth": int(depth),
                    "heads": int(vcfg["heads"]),
                    "mlp_ratio": float(vcfg["mlp_ratio"]),
                    "use_pos_embed": True,
                    "attn_residual": attn_r,
                    "mlp_residual": mlp_r,
                    "pool": "cls",
                    "use_norm": True,
                }
                hp = _select_hparams(calib, "vit", mcfg, 1.0)
                for seed in seeds:
                    add(
                        RunSpec(
                            run_id=f"exp4_vit_d{depth}_{sub_tag}_s{seed}",
                            stage="stage5_depth_res",
                            group=f"exp4_vit_d{depth}_{sub_tag}",
                            dataset="cifar10",
                            model_family="vit",
                            model_cfg=mcfg,
                            seed=seed,
                            lr=float(hp["lr"]),
                            weight_decay=float(hp["weight_decay"]),
                            epochs=c_epochs,
                            batch_size=batch_size,
                            precision=prec,
                            log_grad_norms=True,
                            grad_log_epochs=g_epochs,
                            save_checkpoint=False,
                            optional_prunable=True,
                        )
                    )

    return specs


def update_calibrated_hparams(logs_dir: Path, calib_path: Path) -> None:
    """Pick highest best_val_acc (lr, wd) from Exp 0 logs without touching test accuracy."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for p in sorted(logs_dir.glob("exp0*/summary.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        groups.setdefault(rec["group"], []).append(rec)
    if not groups:
        return

    selected: Dict[str, Dict[str, float]] = {}
    for gname, items in groups.items():
        best = max(items, key=lambda r: r["best_val_acc"])
        key = gname.replace("exp0a_anchor_", "")
        selected[key] = {"lr": best["lr"], "weight_decay": best["weight_decay"], "best_val_acc": best["best_val_acc"]}

    calib_path.parent.mkdir(parents=True, exist_ok=True)
    calib_path.write_text(json.dumps({"selected": selected}, indent=2), encoding="utf-8")
    print(f"Updated calibrated hyperparameters in {calib_path} ({len(selected)} groups).")


def _worker_loop(
    worker_id: int,
    specs: List[RunSpec],
    base_cfg: Dict[str, Any],
    logs_dir: Path,
    gpu_id: int,
) -> None:
    import torch
    from src.data.datasets import load_dataset_splits
    from src.engine.trainer import run_single_experiment
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    cached_splits: Dict[str, Any] = {}
    for spec in specs:
        if spec.dataset not in cached_splits:
            cached_splits[spec.dataset] = load_dataset_splits(spec.dataset, base_cfg["data"])
        res = run_single_experiment(spec, cached_splits[spec.dataset], base_cfg, logs_dir, device)
        print(
            f"[W{worker_id}] {spec.run_id:42s} | val={res['best_val_acc']*100:5.2f}% | "
            f"test={res['test_acc']} | {res['train_seconds']:6.1f}s"
        )


STAGES = ("stage1_calibrate","stage2_main","stage3_scaling","stage4_spatial","stage5_depth_res")


def config_hash(spec, base):
    body = {"protocol": 2, "run": asdict(spec), "base": base}
    return hashlib.sha256(json.dumps(body,sort_keys=True,default=str).encode()).hexdigest()


def completed(spec, base, logs):
    folder = logs/spec.run_id
    f = folder/"summary.json"
    if not f.exists():
        return False
    a=json.loads(f.read_text(encoding="utf-8"))
    if a.get("config_hash") != config_hash(spec,base):
        # Keep previous experiments intact if a config changed.
        raise ValueError(f"{f}: config mismatch. Choose another --output for this experiment.")
    files=["train_log.jsonl"]
    if spec.log_grad_norms: files.append("grad_norms.json")
    if spec.save_checkpoint: files.append("selected.pt")
    if spec.stage != STAGES[0]: files.append("test_predictions.npz")
    return (a.get("actual_steps")==a.get("total_steps") and a.get("status")=="complete"
            and all((folder/fn).is_file() for fn in files))


def build_followup(base,ex,calib):
    """Prospective matched controls. Never included in the 407-run historical manifest."""
    specs=[]
    for s in build_stage_specs("stage5_depth_res",base,ex,calib):
        if s.group=="exp4_cnn_d56_res_bn":
            specs.append(replace(s,run_id=f"extra_d56_res_lr1e-3_s{s.seed}",stage="followup",
                         group="extra_d56_res_lr1e-3",lr=1e-3))
        if s.group=="exp4_cnn_d20_plain_nonorm":
            for lr in (1e-3,3e-4):
                specs.append(replace(s,run_id=f"extra_d20_plain_nonorm_lr{lr:.0e}_s{s.seed}",
                          stage="followup",group=f"extra_d20_plain_nonorm_lr{lr:.0e}",lr=lr,
                          grad_log_epochs=[1,2,3,4,5,6,7,8,10,20,40,60,80,100]))
    for s in build_stage_specs("stage2_main",base,ex,calib):
        if s.dataset=="cifar10" and s.seed in (17,37,73):
            specs.append(replace(s,run_id=f"extra_data100_{s.model_family}_s{s.seed}",stage="followup",
                         group="extra_data100",total_steps=35100,eval_every_steps=351,
                         select_checkpoint="last",eval_shifts=False,save_checkpoint=False))
    return specs


def execute(specs,base,logs,workers):
    if not specs:return
    import torch
    from src.data.datasets import load_dataset_splits
    for ds in sorted({s.dataset for s in specs}):
        load_dataset_splits(ds,base["data"])
    if workers <= 1 or len(specs) == 1:
        _worker_loop(0,specs,base,logs,0)
        return
    n=max(1,torch.cuda.device_count())
    ctx=torch.multiprocessing.get_context("spawn")
    pool=[ctx.Process(target=_worker_loop,args=(i,specs[i::workers],base,logs,i%n))
          for i in range(min(workers,len(specs)))]
    for job in pool:job.start()
    for job in pool:job.join()
    if any(job.exitcode for job in pool):
        raise RuntimeError("At least one training worker failed; see log above.")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=("all","anchor17","main","followup")+STAGES,default="all")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--exp-config",default="configs/experiments.yaml")
    parser.add_argument("--output",type=Path,default=Path("reproduction"))
    parser.add_argument("--calibration",type=Path,help="A frozen calibrated_hparams.json for an individual stage")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--exclude-optional",action="store_true")
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    base,ex=_load_yaml(args.base_config),_load_yaml(args.exp_config)
    logs=args.output/"logs"
    results=args.output/"results"
    chosen=results/"calibrated_hparams.json"
    stages=STAGES if args.stage=="all" else (args.stage,)
    total=0
    for stage in stages:
        # Build each stage only after stage 1 has returned and written its validation selections.
        if stage==STAGES[0]:
            path=results/"_initial_defaults_unused.json"
        elif chosen.exists() and (args.stage=="all" or not args.calibration):
            path=chosen
        else:
            path=args.calibration or Path("results/calibrated_hparams.json")
        if stage!="stage1_calibrate" and not path.exists() and not args.dry_run:
            raise FileNotFoundError(f"Missing {path}. Run --stage stage1_calibrate first.")
        if stage=="followup":
            planned=build_followup(base,ex,path)
        elif stage in ("anchor17","main"):
            planned=[s for s in build_stage_specs(STAGES[1],base,ex,path) if s.dataset=="cifar10"
                     and (stage=="main" or s.seed==17)]
        else:
            planned=build_stage_specs(stage,base,ex,path,exclude_optional=args.exclude_optional)
        total+=len(planned)
        pending=[s for s in planned if not completed(s,base,logs)]
        print(f"{stage}: planned={len(planned)}, pending={len(pending)}")
        if args.dry_run: continue
        logs.mkdir(parents=True,exist_ok=True)
        results.mkdir(parents=True,exist_ok=True)
        if stage!=STAGES[0] and path.resolve()!=chosen.resolve():
            chosen.write_bytes(path.read_bytes())
        execute(pending,base,logs,args.workers)
        if stage==STAGES[0]:
            update_calibrated_hparams(logs,chosen)
        aggregate_all(logs,results,base)
    print(f"Planned total: {total}")


if __name__ == "__main__":
    main()

