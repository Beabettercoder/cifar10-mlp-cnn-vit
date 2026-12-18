# CIFAR-10 · MLP / CNN / ViT

PyTorch implementations of MLP, CNN and Vision Transformer for CIFAR-10 and MNIST. Experiments cover spatial permutations, translation, data efficiency, network depth and residual connections.

## Preview the training plan

Run from the repository root with Python 3.11.

```bash
python -m pip install -r requirements-audit.txt
python -m src.run_all --stage all --dry-run
```

## Train from scratch

Use a CUDA-compatible PyTorch environment. Torchvision downloads the datasets on first use. The full schedule starts with hyperparameter calibration and can take substantial GPU time.

```bash
python -m pip install -r requirements.txt
python tests/verify_repo.py
python -m src.run_all --stage all --output reproduction --workers 1
```

## Analysis and plots

Install Times New Roman and SimSun for the bilingual plots. The early training diagnostic runs additional short experiments.

```bash
python -m src.analysis.posthoc --logs reproduction/logs --results reproduction/results --seed 17
python -m src.analysis.paired --logs reproduction/logs --results reproduction/results
python -m src.analysis.early --output reproduction/results/early
python -m src.viz.make_figures --logs reproduction/logs --results reproduction/results --out reproduction/figures
```

This repository contains code and configuration only. Datasets, checkpoints, experimental results and original logs are excluded.
