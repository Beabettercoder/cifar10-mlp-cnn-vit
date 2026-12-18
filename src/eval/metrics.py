"""Evaluation metrics: Accuracy, Macro-F1, NLL, ECE, Confusion Matrix, Variance, and Bootstrap CI."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> Tuple[float, List[Dict]]:
    """Compute Expected Calibration Error and per-bin calibration curve statistics."""
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correctness = (preds == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    bins_info: List[Dict] = []

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(correctness[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
        else:
            avg_conf = float((lo + hi) / 2.0)
            avg_acc = 0.0
        bins_info.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": count,
                "avg_conf": avg_conf,
                "avg_acc": avg_acc,
            }
        )
    return float(ece), bins_info


def compute_classification_metrics(
    probs: np.ndarray, y_true: np.ndarray, num_classes: int = 10, n_bins: int = 15
) -> Dict:
    preds = probs.argmax(axis=1)
    acc = float((preds == y_true).mean())

    # Negative Log Likelihood
    eps = 1e-12
    true_probs = np.clip(probs[np.arange(len(y_true)), y_true], eps, 1.0)
    nll = float(-np.log(true_probs).mean())

    # Macro F1 and Confusion Matrix
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for yt, yp in zip(y_true, preds):
        cm[int(yt), int(yp)] += 1

    f1_per_class = []
    for c in range(num_classes):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        denom = 2.0 * tp + fp + fn
        f1_per_class.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = float(np.mean(f1_per_class))

    ece, ece_bins = compute_ece(probs, y_true, n_bins=n_bins)
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "nll": nll,
        "ece": ece,
        "ece_bins": ece_bins,
        "confusion_matrix": cm.tolist(),
    }


def summarize_group(values: Sequence[float]) -> Dict[str, float]:
    """Return mean, sample variance (ddof=1, required by exam), std, min, max."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean()) if n > 0 else float("nan")
    var = float(arr.var(ddof=1)) if n > 1 else float("nan")
    std = float(np.sqrt(var))
    return {
        "n": int(n),
        "mean": mean,
        "sample_var": var,
        "std": std,
        "min": float(arr.min()) if n > 0 else float("nan"),
        "max": float(arr.max()) if n > 0 else float("nan"),
    }


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 20261125,
) -> Dict[str, float]:
    """Compute paired bootstrap mean difference (A - B) and 95% confidence interval."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("Paired bootstrap inputs must have equal non-zero length")
    diffs = a - b
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_diff": float(diffs.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }

