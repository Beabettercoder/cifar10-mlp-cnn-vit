"""Stage-0 GPU benchmark: measures real seconds/epoch on the target machine before launching full sweeps."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
import yaml

from src.data.datasets import augment_batch, normalize_batch
from src.models import build_model, count_parameters, estimate_flops


def benchmark_model(
    name: str,
    model_cfg: Dict,
    ds_cfg: Dict,
    precision: str,
    batch_size: int,
    device: torch.device,
    warmup_epochs: int = 2,
    timed_epochs: int = 3,
) -> Dict:
    model = build_model(model_cfg, ds_cfg).to(device)
    n_params = count_parameters(model)
    flops = estimate_flops(model, (int(ds_cfg["in_channels"]), int(ds_cfg["image_size"]), int(ds_cfg["image_size"])))
    use_bf16 = (precision == "bf16") and (device.type == "cuda") and torch.cuda.is_bf16_supported()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)

    n_train = int(ds_cfg["train_size"])
    steps_per_epoch = (n_train + batch_size - 1) // batch_size
    dummy_x = torch.rand((batch_size, int(ds_cfg["in_channels"]), int(ds_cfg["image_size"]), int(ds_cfg["image_size"])), device=device)
    dummy_y = torch.randint(0, int(ds_cfg["num_classes"]), (batch_size,), device=device)
    mean = torch.tensor(ds_cfg["mean"], device=device).view(1, -1, 1, 1)
    std = torch.tensor(ds_cfg["std"], device=device).view(1, -1, 1, 1)
    gen = torch.Generator(device=device)

    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize()

    times: List[float] = []
    for ep in range(warmup_epochs + timed_epochs):
        t0 = time.perf_counter()
        for _ in range(steps_per_epoch):
            xb = normalize_batch(augment_batch(dummy_x, gen), mean, std)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = F.cross_entropy(model(xb), dummy_y)
            loss.backward()
            optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if ep >= warmup_epochs:
            times.append(dt)

    sec_per_epoch = sum(times) / len(times)
    return {
        "name": name,
        "precision": "bf16" if use_bf16 else "fp32",
        "params": n_params,
        "flops": flops,
        "sec_per_epoch": round(sec_per_epoch, 3),
        "est_100ep_min": round(sec_per_epoch * 100.0 / 60.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark real GPU throughput per model before running sweeps.")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--out", default="results/benchmark.json")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8"))
    ds_cfg = cfg["data"]["cifar10"]
    batch_size = int(cfg["training"]["batch_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Benchmarking on device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    probes = [
        ("MLP-1M (bf16)", cfg["anchors"]["cifar10"]["mlp"], "bf16"),
        ("ResCNN-14-1M (bf16)", cfg["anchors"]["cifar10"]["cnn"], "bf16"),
        ("ViT-L4-1M (bf16)", cfg["anchors"]["cifar10"]["vit"], "bf16"),
        ("CNN-10M (bf16)", {"family": "cnn", "base_width": 122, "blocks_per_stage": 2, "residual": True, "use_norm": True}, "bf16"),
        ("ViT-10M (bf16)", {"family": "vit", "patch_size": 4, "dim": 500, "depth": 4, "heads": 10, "mlp_ratio": 3.0}, "bf16"),
        ("MLP-32 (fp32)", {"family": "mlp", "width": 256, "depth": 32, "residual": True, "use_norm": True}, "fp32"),
        ("CNN-56 (fp32)", {"family": "cnn", "base_width": 32, "blocks_per_stage": 9, "residual": True, "use_norm": True}, "fp32"),
        ("ViT-12 (fp32)", {"family": "vit", "patch_size": 4, "dim": 160, "depth": 12, "heads": 4, "mlp_ratio": 3.0}, "fp32"),
    ]

    results = []
    for label, mcfg, prec in probes:
        res = benchmark_model(label, mcfg, ds_cfg, prec, batch_size, device)
        results.append(res)
        print(f"  {res['name']:22s} | params={res['params']:9,d} | {res['sec_per_epoch']:6.2f} s/ep | 100ep={res['est_100ep_min']:5.2f} min")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"device": str(device), "probes": results}, indent=2), encoding="utf-8")
    print(f"Saved benchmark report to {out_path}")


if __name__ == "__main__":
    main()

