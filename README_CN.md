![PyGDA](docs/pygda_logo.png)

[安装](#安装) · [快速开始](#快速开始) · [项目文档](https://pygda.readthedocs.io/en/stable/) · [论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/a2c548b2ed3141400d86a235eaa6fad0-Paper-Datasets_and_Benchmarks_Track.pdf) · [English](README.md)

PyGDA 是一个基于 [PyTorch](https://pytorch.org/) 和 [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/en/latest/) 的图域适应 Python 库。它提供统一的 `fit()` 和 `predict()` 接口，支持节点分类、图分类，以及无源域和多源无源域等图域适应任务。

## 最新更新

- **2026 年 12 月** 新增 `GraphInflu`、`GraphRTA`、`DiffGDA` 和 `DFT`。
- **2026 年 11 月** 新增 `UAGA`、`PALA`、`ImGDA`、`ADAlign` 和 `SAGA`。

完整的模型与论文列表见[英文 README](README.md#reference)。

## 安装

请先在 Python 3 环境中安装与本机匹配的 PyTorch（≥ 1.13.1）、PyG（≥ 2.4.0）、`torch-sparse`（≥ 0.6.15）和 `torch-scatter`（≥ 2.1.0）。其他依赖见[英文安装说明](README.md#installation)。

```bash
pip install pygda
```

如果需要在本地修改源码，可以从仓库安装。

```bash
git clone https://github.com/pygda-team/pygda
cd pygda
pip install -e .
```

## 快速开始

下面以 `A2GNN` 将 `ACMv9` 的知识迁移到 `Citationv1` 为例，训练 10 轮演示流程。先从[数据集说明](data/README.md#datasets)下载 Citation 数据，在仓库根目录下把两个域的原始文件分别放到 `data/ACMv9/raw/` 和 `data/Citationv1/raw/`。

```python
import torch

from pygda.datasets import CitationDataset
from pygda.metrics import eval_macro_f1, eval_micro_f1
from pygda.models import A2GNN

source_data = CitationDataset("data/ACMv9", "ACMv9")[0]
target_data = CitationDataset("data/Citationv1", "Citationv1")[0]

model = A2GNN(
    in_dim=source_data.num_node_features,
    hid_dim=64,
    num_classes=int(source_data.y.max()) + 1,
    epoch=10,
    device="cuda:0" if torch.cuda.is_available() else "cpu",
)
model.fit(source_data, target_data)

logits, labels = model.predict(target_data)
preds = logits.argmax(dim=1)
print("Micro-F1:", eval_micro_f1(labels, preds))
print("Macro-F1:", eval_macro_f1(labels, preds))
```

## 新增模型

自定义模型可以继承 `BaseGDA`，并实现 `fit()`、`forward_model()` 和 `predict()`。接口说明见[项目文档](https://pygda.readthedocs.io/en/stable/)。

## 引用

如果 PyGDA 对你的研究或开发有帮助，欢迎引用 [Revisiting, Benchmarking and Understanding Unsupervised Graph Domain Adaptation](https://arxiv.org/abs/2407.11052)。

```bibtex
@inproceedings{liu2024revisiting,
title={Revisiting, Benchmarking and Understanding Unsupervised Graph Domain Adaptation},
author={Meihan Liu and Zhen Zhang and Jiachen Tang and Jiajun Bu and Bingsheng He and Sheng Zhou},
booktitle={The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
year={2024},
url={https://openreview.net/forum?id=ZsyFwzuDzD}
}
```

## 开发团队与致谢

该基准由 [Meihan](https://scholar.google.com/citations?user=9Unkk7gAAAAJ&hl=en) 在浙江大学攻读博士学位期间发起并开发。此后，中国矿业大学本科生 [Dezhi Yang](https://github.com/SHEEP07810) 为项目的后续开发、扩展和维护作出了重要贡献。

感谢所有推动项目发展、帮助改进 PyGDA 的贡献者。
