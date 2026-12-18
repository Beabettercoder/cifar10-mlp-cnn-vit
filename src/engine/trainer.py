"""Training, validation, layerwise gradient logging, and test evaluation engine."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.datasets import (
    DataSplits,
    SpatialPermutation,
    augment_batch,
    build_permutation,
    nested_subset_indices,
    normalize_batch,
    shift_batch_zero_pad,
)
from src.eval.metrics import compute_classification_metrics
from src.models import build_model, count_parameters, estimate_flops


from src.spec import RunSpec

def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = lr


def _compute_layer_grad_norms(model: nn.Module) -> Dict[str, float]:
    norms: Dict[str, float] = {}
    for name, module in model.named_layer_groups():
        sq_sum = 0.0
        has_grad = False
        for p in module.parameters():
            if p.grad is not None:
                has_grad = True
                sq_sum += float(p.grad.detach().float().pow(2).sum().item())
        norms[name] = math.sqrt(sq_sum) if has_grad else 0.0
    return norms


@torch.no_grad()
def _evaluate_split(
    model: nn.Module,
    x_raw: torch.Tensor,
    y_true: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    perm: SpatialPermutation,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
) -> Tuple[float, float, np.ndarray]:
    model.eval()
    n = len(y_true)
    probs_list: List[np.ndarray] = []
    total_loss = 0.0
    total_correct = 0

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        xb = x_raw[start:end].to(device, non_blocking=True)
        yb = y_true[start:end].to(device, non_blocking=True)
        xb = perm.apply(normalize_batch(xb, mean, std))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, reduction="sum")
        probs = F.softmax(logits.float(), dim=-1)
        total_loss += float(loss.item())
        total_correct += int((logits.argmax(dim=-1) == yb).sum().item())
        probs_list.append(probs.cpu().numpy())

    return total_correct / n, total_loss / n, np.concatenate(probs_list, axis=0)


@torch.no_grad()
def _evaluate_shift_grid(
    model: nn.Module,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    perm: SpatialPermutation,
    shift_grid: List[int],
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
) -> Dict[str, float]:
    model.eval()
    results: Dict[str, float] = {}
    n = len(test_y)
    for dy in shift_grid:
        for dx in shift_grid:
            correct = 0
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                xb = test_x[start:end].to(device, non_blocking=True)
                yb = test_y[start:end].to(device, non_blocking=True)
                xb = perm.apply(shift_batch_zero_pad(xb, dx=dx, dy=dy, mean=mean, std=std))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(xb)
                correct += int((logits.argmax(dim=-1) == yb).sum().item())
            results[f"{dx},{dy}"] = correct / n
    return results


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def run_single_experiment(
    spec: RunSpec,
    splits: DataSplits,
    base_cfg: Dict[str, Any],
    output_dir: Path,
    device: torch.device,
    diagnostic_epochs: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute one training run with validation checkpointing; the calibration stage skips test inference."""
    run_dir = output_dir / spec.run_id
    summary_path = run_dir / "summary.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(spec.seed)
    ds_cfg = base_cfg["data"][spec.dataset]
    train_cfg = base_cfg["training"]
    eval_cfg = base_cfg["eval"]

    model = build_model(spec.model_cfg, ds_cfg).to(device)
    n_params = count_parameters(model)
    flops = estimate_flops(model, (splits.in_channels, splits.image_size, splits.image_size))

    perm = build_permutation(spec.permutation, splits.image_size, int(base_cfg["data"]["perm_seed"]))
    subset_idx = nested_subset_indices(splits.train_y, spec.data_fraction, seed=spec.seed)
    train_x = splits.train_x[subset_idx]
    train_y = splits.train_y[subset_idx]
    val_x = splits.val_x
    val_y = splits.val_y
    test_x = splits.test_x
    test_y = splits.test_y
    calibration = spec.stage == "stage1_calibrate"
    if device.type == "cuda":
        train_x = train_x.to(device)
        train_y = train_y.to(device)
        val_x = val_x.to(device)
        val_y = val_y.to(device)
        if not calibration:
            test_x = test_x.to(device)
            test_y = test_y.to(device)
    n_train = len(train_y)

    steps_per_epoch = max(1, math.ceil(n_train / spec.batch_size))
    if spec.total_steps is not None:
        total_steps = int(spec.total_steps)
        total_epochs = math.ceil(total_steps / steps_per_epoch)
    else:
        total_epochs = int(spec.epochs)
        total_steps = total_epochs * steps_per_epoch

    warmup_steps = int(round(total_steps * float(train_cfg["warmup_ratio"])))
    min_lr = float(train_cfg["min_lr"])
    grad_clip = float(train_cfg["grad_clip_norm"])
    use_bf16 = (spec.precision == "bf16") and (device.type == "cuda") and torch.cuda.is_bf16_supported()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=spec.lr,
        betas=tuple(train_cfg["betas"]),
        weight_decay=spec.weight_decay,
    )

    aug_gen = torch.Generator(device=device)
    aug_gen.manual_seed(spec.seed + 10007)
    shuffle_rng = torch.Generator()
    shuffle_rng.manual_seed(spec.seed + 20011)

    best_val_acc = -1.0
    best_step = 0
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None

    jsonl_lines: List[str] = []
    grad_records: List[Dict[str, Any]] = []
    global_step = 0
    eval_every = spec.eval_every_steps or steps_per_epoch
    grad_log_set = set(spec.grad_log_epochs)
    t_start = time.perf_counter()

    for epoch in range(1, (diagnostic_epochs or total_epochs) + 1):
        model.train()
        order = torch.randperm(n_train, generator=shuffle_rng)
        ep_loss = 0.0
        ep_correct = 0
        ep_seen = 0
        ep_grad_accum: Dict[str, float] = {}
        ep_grad_batches = 0
        capture_grad = spec.log_grad_norms and (epoch in grad_log_set)

        for start in range(0, n_train, spec.batch_size):
            if global_step >= total_steps:
                break
            idx = order[start : min(n_train, start + spec.batch_size)]
            xb = train_x[idx].to(device, non_blocking=True)
            yb = train_y[idx].to(device, non_blocking=True)

            if spec.augment:
                xb = augment_batch(xb, generator=aug_gen, padding=4, hflip=True)
            xb = perm.apply(normalize_batch(xb, splits.mean, splits.std))

            cur_lr = _cosine_lr(global_step, total_steps, warmup_steps, spec.lr, min_lr)
            _set_optimizer_lr(optimizer, cur_lr)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)

            if not torch.isfinite(loss):
                # Incomplete runs must never be mistaken for completed measurements.
                failure = dict(run_id=spec.run_id, epoch=epoch, step=global_step,
                               status="nonfinite_loss", lr=cur_lr)
                _atomic_write_text(run_dir/"failed.json", json.dumps(failure))
                raise FloatingPointError(f"{spec.run_id}: non-finite loss at {global_step}")
            loss.backward()
            if capture_grad:
                gn = _compute_layer_grad_norms(model)
                for k, v in gn.items():
                    ep_grad_accum[k] = ep_grad_accum.get(k, 0.0) + v
                ep_grad_batches += 1

            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            bs = len(yb)
            ep_loss += float(loss.item()) * bs
            ep_correct += int((logits.argmax(dim=-1) == yb).sum().item())
            ep_seen += bs
            global_step += 1

            # Step-based periodic evaluation (e.g., data-efficiency fixed-step curve)
            is_eval_step = (global_step % eval_every == 0) or (global_step == total_steps)
            if spec.eval_every_steps is not None and is_eval_step:
                val_acc, val_loss, _ = _evaluate_split(
                    model, val_x, val_y, splits.mean, splits.std, perm, spec.batch_size * 2, device, use_bf16
                )
                model.train()
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_step = global_step
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                rec = {
                    "epoch": epoch,
                    "step": global_step,
                    "lr": cur_lr,
                    "train_loss": ep_loss / max(1, ep_seen),
                    "train_acc": ep_correct / max(1, ep_seen),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                }
                jsonl_lines.append(json.dumps(rec))

        if capture_grad and ep_grad_batches > 0:
            avg_grads = {k: v / ep_grad_batches for k, v in ep_grad_accum.items()}
            grad_records.append({"epoch": epoch, "step": global_step, "grad_norms": avg_grads})

        # Standard epoch-based evaluation on Validation set ONLY
        if spec.eval_every_steps is None and ep_seen > 0:
            val_acc, val_loss, _ = _evaluate_split(
                model, val_x, val_y, splits.mean, splits.std, perm, spec.batch_size * 2, device, use_bf16
            )
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_step = global_step
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            rec = {
                "epoch": epoch,
                "step": global_step,
                "lr": _cosine_lr(max(0, global_step - 1), total_steps, warmup_steps, spec.lr, min_lr),
                "train_loss": ep_loss / ep_seen,
                "train_acc": ep_correct / ep_seen,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
            jsonl_lines.append(json.dumps(rec))

        if global_step >= total_steps:
            break

    train_seconds = time.perf_counter() - t_start
    # Stop before testing, while retaining the original 100-epoch scheduler.
    if diagnostic_epochs is not None:
        _atomic_write_text(run_dir / "train_log.jsonl", "\n".join(jsonl_lines) + "\n")
        _atomic_write_text(run_dir / "grad_norms.json", json.dumps(grad_records, indent=2))
        return {"steps": global_step, "status": "diagnostic"}
    last_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Do not expose any calibration candidate to the test set.
    chosen_state = last_state if (spec.select_checkpoint == "last" or best_state is None) else best_state
    model.load_state_dict({k: v.to(device) for k, v in chosen_state.items()})

    metrics = dict.fromkeys(("accuracy","macro_f1","nll","ece","ece_bins","confusion_matrix"))
    alt_best_val_test_acc = None
    if not calibration:
        _, _, test_probs = _evaluate_split(
            model, test_x, test_y, splits.mean, splits.std, perm, spec.batch_size * 2, device, use_bf16
        )
        metrics = compute_classification_metrics(
            test_probs, test_y.cpu().numpy(), num_classes=splits.num_classes,
            n_bins=int(eval_cfg["ece_bins"]),
        )
    # For the new protocol, a fixed-budget run reports only its last checkpoint.
    # The archived logs retain the earlier auxiliary evaluation for transparency.
    shift_results = None
    if spec.eval_shifts and not calibration:
        shift_results = _evaluate_shift_grid(
            model,
            test_x,
            test_y,
            splits.mean,
            splits.std,
            perm,
            list(eval_cfg["shift_grid"]),
            spec.batch_size * 2,
            device,
            use_bf16,
        )

    # Save artifacts atomically
    _atomic_write_text(run_dir / "train_log.jsonl", "\n".join(jsonl_lines) + ("\n" if jsonl_lines else ""))
    if grad_records:
        _atomic_write_text(run_dir / "grad_norms.json", json.dumps(grad_records, indent=2))
    if spec.save_checkpoint:
        ckpt_tmp = run_dir / "selected.pt.tmp"
        torch.save({"model_state": chosen_state, "spec": asdict(spec)}, ckpt_tmp)
        ckpt_tmp.replace(run_dir / "selected.pt")

    if not calibration:
        np.savez_compressed(
            run_dir / "test_predictions.npz",
            y_true=splits.test_y.cpu().numpy().astype(np.int64),
            y_pred=test_probs.argmax(axis=1).astype(np.int64),
            probs=test_probs.astype(np.float16),
        )
    

    summary = {
        "run_id": spec.run_id,
        "stage": spec.stage,
        "group": spec.group,
        "dataset": spec.dataset,
        "model_family": spec.model_family,
        "model_cfg": spec.model_cfg,
        "seed": spec.seed,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "epochs_planned": total_epochs,
        "total_steps": total_steps,
        "actual_steps": global_step,
        "batch_size": spec.batch_size,
        "augment": spec.augment,
        "permutation": spec.permutation,
        "data_fraction": spec.data_fraction,
        "n_train_samples": n_train,
        "select_checkpoint": spec.select_checkpoint,
        "precision_used": "bf16" if use_bf16 else "fp32",
        "params": n_params,
        "flops": flops,
        "train_seconds": round(train_seconds, 3),
        "best_val_acc": best_val_acc,
        "best_val_epoch": best_epoch,
        "best_val_step": best_step,
        "test_acc": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
        "test_nll": metrics["nll"],
        "test_ece": metrics["ece"],
        "ece_bins": metrics["ece_bins"],
        "confusion_matrix": metrics["confusion_matrix"],
        "alt_best_val_test_acc": alt_best_val_test_acc,
        "shift_grid_acc": shift_results,
        "optional_prunable": spec.optional_prunable,
        "notes": spec.notes,
    }
    from src.run_all import config_hash
    summary["config_hash"] = config_hash(spec, base_cfg)
    summary["torch_version"] = str(torch.__version__)
    summary["gpu"] = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    summary["cuda_version"] = torch.version.cuda
    summary["status"] = "complete"
    _atomic_write_text(summary_path, json.dumps(summary, indent=2))
    return summary

