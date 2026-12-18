"""Aggregate JSONL/JSON logs into publication & exam-ready CSV tables with sample variance & 95% CI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml
import numpy as np

from src.eval.metrics import paired_bootstrap_ci, summarize_group


def _load_all_summaries(logs_dir: Path) -> List[Dict[str, Any]]:
    records = []
    for p in sorted(logs_dir.glob("*/summary.json")):
        records.append(json.loads(p.read_text(encoding="utf-8")))
    return records


def _summarize_rows(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    rows = []
    for key, sub in df.groupby(group_cols, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        if sub["seed"].duplicated().any() or any(sub[c].nunique(dropna=False)>1 for c in
             ["lr","weight_decay","precision_used","params","actual_steps","permutation","select_checkpoint"]):
            raise ValueError(f"Mixed protocols or duplicate seeds in {key}")
        acc_s = summarize_group(sub["test_acc"].to_numpy() * 100.0)
        val_s = summarize_group(sub["best_val_acc"].to_numpy() * 100.0)
        f1_s = summarize_group(sub["test_macro_f1"].to_numpy() * 100.0)
        nll_s = summarize_group(sub["test_nll"].to_numpy())
        ece_s = summarize_group(sub["test_ece"].to_numpy() * 100.0)
        row = {col: val for col, val in zip(group_cols, key)}
        row.update(
            {
                "n_runs": len(sub), "n_seeds": sub["seed"].nunique(),
                "params": int(sub["params"].iloc[0]),
                "flops": int(sub["flops"].iloc[0]),
                "val_acc_mean_pct": round(val_s["mean"], 4),
                "test_acc_mean_pct": round(acc_s["mean"], 4),
                "test_acc_sample_var_pp2": round(acc_s["sample_var"], 4),
                "test_acc_std_pp": round(acc_s["std"], 4),
                "macro_f1_mean_pct": round(f1_s["mean"], 4),
                "macro_f1_sample_var_pp2": round(f1_s["sample_var"], 4),
                "nll_mean": round(nll_s["mean"], 5),
                "nll_sample_var": round(nll_s["sample_var"], 6),
                "ece_mean_pct": round(ece_s["mean"], 4),
                "ece_sample_var_pp2": round(ece_s["sample_var"], 4),
                "train_sec_mean": round(float(sub["train_seconds"].mean()), 2),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_all(logs_dir: Path, results_dir: Path, base_cfg: Dict[str, Any]) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    records = _load_all_summaries(logs_dir)
    if not records:
        print("No completed runs found in logs/.")
        return

    flat_rows = []
    for r in records:
        mcfg = r.get("model_cfg", {})
        depth = mcfg.get("depth", 6 * mcfg.get("blocks_per_stage", 0) + 2 if r["model_family"] == "cnn" else None)
        if r["model_family"] == "cnn":
            res_flag = bool(mcfg.get("residual", True))
        elif r["model_family"] == "mlp":
            res_flag = bool(mcfg.get("residual", False))
        else:
            res_flag = bool(mcfg.get("attn_residual", True)) and bool(mcfg.get("mlp_residual", True))
        flat_rows.append(
            {
                "run_id": r["run_id"],
                "stage": r["stage"],
                "group": r["group"],
                "dataset": r["dataset"],
                "model_family": r["model_family"],
                "seed": r["seed"],
                "lr": r["lr"],
                "weight_decay": r["weight_decay"],
                "augment": r["augment"],
                "permutation": r["permutation"],
                "data_fraction": r["data_fraction"],
                "select_checkpoint": r["select_checkpoint"],
                "precision_used": r["precision_used"],
                "params": r["params"],
                "flops": r["flops"],
                "depth": depth,
                "attn_residual": mcfg.get("attn_residual"),
                "mlp_residual": mcfg.get("mlp_residual"),
                "actual_steps": r["actual_steps"],
                "n_train_samples": r["n_train_samples"],
                "residual": res_flag,
                "use_norm": bool(mcfg.get("use_norm", True)),
                "use_pos_embed": bool(mcfg.get("use_pos_embed", True)),
                "patch_size": mcfg.get("patch_size", None),
                "train_seconds": r["train_seconds"],
                "best_val_acc": r["best_val_acc"],
                "best_val_epoch": r["best_val_epoch"],
                "test_acc": r["test_acc"],
                "test_macro_f1": r["test_macro_f1"],
                "test_nll": r["test_nll"],
                "test_ece": r["test_ece"],
                "alt_best_val_test_acc": r.get("alt_best_val_test_acc"),
            }
        )

    runs_df = pd.DataFrame(flat_rows)
    runs_df.to_csv(results_dir / "runs.csv", index=False, encoding="utf-8-sig")

    # Separate search candidates from repeated trials of the same architecture.
    tune = runs_df[runs_df.stage == "stage1_calibrate"].copy()
    if not tune.empty:
        tune["n_seeds"] = tune.groupby("group")["seed"].transform("nunique")
        tune["n_candidates"] = tune.groupby("group")["run_id"].transform("size")
        tune["selected"] = tune.index.isin(tune.groupby("group")["best_val_acc"].idxmax())
        tune[["group","run_id","seed","lr","weight_decay","actual_steps","best_val_acc",
              "n_seeds","n_candidates","selected"]].to_csv(
              results_dir/"calibration.csv",index=False,encoding="utf-8-sig")
    formal = runs_df[runs_df.stage != "stage1_calibrate"]
    summary_df = _summarize_rows(formal, ["stage", "group", "dataset", "model_family"])
    summary_df.to_csv(results_dir / "summary_all.csv", index=False, encoding="utf-8-sig")

    # Paired bootstrap CI on Exp 1 CIFAR-10 anchor
    anchor_df = runs_df[runs_df["group"] == "exp1_cifar10_anchor"].sort_values("seed")
    if not anchor_df.empty:
        ci_rows = []
        by_fam = {fam: anchor_df[anchor_df["model_family"] == fam].set_index("seed")["test_acc"] for fam in ("cnn", "vit", "mlp")}
        n_boot = int(base_cfg["eval"]["bootstrap_resamples"])
        for a, b in [("cnn", "vit"), ("cnn", "mlp"), ("vit", "mlp")]:
            common = sorted(set(by_fam[a].index) & set(by_fam[b].index))
            if common:
                ci = paired_bootstrap_ci(
                    by_fam[a].loc[common].to_numpy() * 100.0,
                    by_fam[b].loc[common].to_numpy() * 100.0,
                    n_resamples=n_boot,
                )
                ci_rows.append({"pair": f"{a}_minus_{b}", "n_seeds": len(common), **ci})
        if ci_rows: pd.DataFrame(ci_rows).to_csv(results_dir / "bootstrap_ci.csv", index=False, encoding="utf-8-sig")

        # Sanity band warning check (bug detection only)
        bands = base_cfg["eval"]["sanity_bands"]
        for fam in ("cnn", "vit", "mlp"):
            sub = anchor_df[anchor_df["model_family"] == fam]
            if not sub.empty:
                mean_acc = float(sub["test_acc"].mean())
                lo, hi = bands[f"cifar10_{fam}"]
                if not (lo <= mean_acc <= hi):
                    print(f"[SANITY WARNING] cifar10_{fam} mean acc {mean_acc:.4f} outside reference band [{lo}, {hi}].")

    # Export layerwise gradient norms into flat CSV for Fig 6
    grad_rows = []
    for p in sorted(logs_dir.glob("*/grad_norms.json")):
        run_id = p.parent.name
        if not (p.parent / "summary.json").exists():
            continue
        meta = json.loads((p.parent / "summary.json").read_text(encoding="utf-8"))
        entries = json.loads(p.read_text(encoding="utf-8"))
        for ent in entries:
            for layer_name, gnorm in ent["grad_norms"].items():
                grad_rows.append(
                    {
                        "run_id": run_id,
                        "group": meta["group"],
                        "model_family": meta["model_family"],
                        "seed": meta["seed"],
                        "epoch": ent["epoch"],
                        "layer": layer_name,
                        "grad_norm": gnorm,
                    }
                )
    if grad_rows:
        pd.DataFrame(grad_rows).to_csv(results_dir / "grad_norms.csv", index=False, encoding="utf-8-sig")

    print(f"Aggregated {len(runs_df)} runs into {results_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--logs", default="logs")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    base_cfg = yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8"))
    aggregate_all(Path(args.logs), Path(args.results), base_cfg)


if __name__ == "__main__":
    main()

