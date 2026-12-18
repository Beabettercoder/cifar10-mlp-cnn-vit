# CIFAR-10 图像分类实验：MLP、CNN 与 ViT 对比

本项目使用 PyTorch 从头训练多层感知机（MLP）、卷积神经网络（CNN）和视觉 Transformer（ViT）。以 CIFAR-10 为主实验、MNIST 为对照，比较三类模型对图像空间结构的依赖，分析网络深度、残差连接和训练样本量对分类性能的影响。

## 核心源码

| 模块 | 文件 |
| --- | --- |
| 模型结构 | [MLP](src/models/mlp.py) · [CNN](src/models/cnn.py) · [ViT](src/models/vit.py) |
| 数据划分、增强与空间置乱 | [datasets.py](src/data/datasets.py) |
| 训练与梯度记录 | [trainer.py](src/engine/trainer.py) |
| 评价指标与统计汇总 | [metrics.py](src/eval/metrics.py) · [aggregate.py](src/eval/aggregate.py) |
| 实验配置与调度 | [基础配置](configs/base.yaml) · [实验配置](configs/experiments.yaml) · [run_all.py](src/run_all.py) |
| 配对分析与可视化 | [paired.py](src/analysis/paired.py) · [make_figures.py](src/viz/make_figures.py) |

## 复现实验

建议使用 Python 3.11 独立环境。以下命令均在仓库根目录执行。

### 1. 预览训练计划

```bash
python -m pip install -r requirements-audit.txt
python -m src.run_all --stage all --dry-run
```

预览命令只列出任务，不启动训练。默认五个阶段共安排 407 次训练，依次为超参数校准、主实验与对照、模型容量分析、空间扰动与数据效率实验、深度与残差消融。

### 2. 从原始数据开始训练

使用支持 CUDA 的 PyTorch 环境。首次运行时，torchvision 会下载数据集。完整训练需要较长的 GPU 时间，建议先核对上一步的任务清单。

```bash
python -m pip install -r requirements.txt
python tests/verify_repo.py
python -m src.run_all --stage all --output reproduction --workers 1
```

### 3. 分析结果与绘图

训练完成后，依次运行以下命令。前两条命令分析已有结果，第三条命令会额外启动短程训练，最后一条命令生成图表。绘制中英文图表前，请安装 Times New Roman 和宋体（SimSun）。

```bash
python -m src.analysis.posthoc --logs reproduction/logs --results reproduction/results --seed 17
python -m src.analysis.paired --logs reproduction/logs --results reproduction/results
python -m src.analysis.early --output reproduction/results/early
python -m src.viz.make_figures --logs reproduction/logs --results reproduction/results --out reproduction/figures
```

训练日志、统计结果和图表分别保存在 `reproduction/logs/`、`reproduction/results/` 和 `reproduction/figures/`。

公开仓库提供源码、配置和测试脚本，不包含数据集、模型权重、原始日志和实验结果。
