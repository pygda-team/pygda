<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pygda_tunan_dark.svg" />
    <img src="docs/pygda_tunan.png" alt="PyGDA · 图南" width="480" />
  </picture>
</p>

<h3>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pygda_tunan_title_dark.svg" />
    <img src="docs/pygda_tunan_title.svg" alt="PyGDA · 图南" width="240" />
  </picture>
</h3>

**面向图域适应的 Python 库**

*“背负青天而莫之夭阏者，而后乃今将图南。”*<br />
*——庄子《逍遥游》*

*“With the blue sky on its back and nothing standing in its way, the Peng sets its course for the South.”*<br />
*— Zhuangzi, Free and Easy Wandering*

[![PyPI 版本](https://img.shields.io/pypi/v/pygda?style=flat)](https://pypi.org/project/pygda/)
[![文档构建状态](https://readthedocs.org/projects/pygda/badge/?version=stable)](https://pygda.readthedocs.io/en/stable/?badge=stable)
[![MIT 许可证](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![欢迎贡献](https://img.shields.io/badge/contributions-welcome-brightgreen.svg?style=flat)](https://github.com/pygda-team/pygda/issues)

[安装](#安装) · [快速开始](#快速开始) · [项目文档](https://pygda.readthedocs.io/en/stable/) · [论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/a2c548b2ed3141400d86a235eaa6fad0-Paper-Datasets_and_Benchmarks_Track.pdf) · [English](README.md)

**为什么叫“图南”？**

PyGDA 的中文名“图南”取自庄子《逍遥游》。文中的大鹏从北冥振翅而起，飞往南冥。

“图南”中的“图”恰好也是 *graph* 的中文译名。正如大鹏跨越南北，PyGDA 也希望连接不同的图域，让知识从一个图域迁移到另一个图域。

PyGDA 是一个基于 [PyTorch](https://pytorch.org/) 和 [PyG](https://pytorch-geometric.readthedocs.io/en/latest/) 的**图域适应 Python 库**。它提供 [scikit-learn](https://scikit-learn.org/stable/) 风格的接口，便于训练图域适应模型。PyGDA 支持 **20 多种**图域适应模型，下面以 A2GNN 为例。

**用 5 行 PyGDA 代码完成图域适应**
```
from pygda.models import A2GNN

# choose a graph domain adaptation model
model = A2GNN(in_dim=num_features, hid_dim=args.nhid, num_classes=num_classes, device=args.device)

# train the model
model.fit(source_data, target_data)

# evaluate the performance
logits, labels = model.predict(target_data)
```
**PyGDA 的主要特性**
* **提供统一的 API 和完整的文档。**
* **支持 20 多种图域适应模型。**
* **通过小批量训练和采样高效处理大规模图数据。**
* **数据处理与 PyG 集成，兼容 PyG 数据结构。**

## :loudspeaker: 最新更新
**[2026 年 12 月]** 新增对 LGSA（跨尺度图域适应）、UGDACal（节点级置信度校准）和 GAGT（渐进式对抗图迁移）的支持。

**[2026 年 12 月]** 新增对 `GraphInflu`、`GraphRTA`、`DiffGDA` 和 `DFT` 的支持。

**[2026 年 11 月]** 新增 `UAGA`、`PALA`、`ImGDA`、`ADAlign` 和 `SAGA` 的源码实现。

**[2025 年 8 月]** 新增对近期图域适应模型的支持。
- 新增 2 个模型 `TDSS` 和 `DGSDA`。

**[2025 年 3 月]** 新增对多源无源域图域适应的支持。
- 执行多源无源域适应任务时，设置模型的 `num_src_domains` 参数。
```
model = GraphATA(in_dim=num_features, hid_dim=args.nhid, num_classes=num_classes, num_src_domains=n, device=args.device)
model.fit([source_data, source_data2, ...], target_data)
```

**[2024 年 12 月]** 新增对无源域图域适应的支持。
- 支持 `GTrans`、`SOGA` 和 `GraphCTA` 这 3 个模型。

**[2024 年 8 月]** 新增对图级域适应任务的支持。
- 支持 `A2GNN`、`AdaGCN`、`CWGCN`、`DANE`、`GRADE`、`SAGDA` 和 `UDAGCN` 这 7 个模型。
- 支持多个 TU 数据集，包括 `FRANKENSTEIN`、`Mutagenicity` 和 `PROTEINS`。
- 执行图级域适应任务时，将模型的 `mode` 参数设为 `graph`。
```
model = A2GNN(in_dim=num_features, hid_dim=args.nhid, num_classes=num_classes, mode='graph', device=args.device)
```

## 安装
运行 PyGDA 前，请单独安装 [PyTorch](https://pytorch.org/)、[PyG](https://pytorch-geometric.readthedocs.io/en/latest/)、[PyTorch Sparse](https://github.com/rusty1s/pytorch_sparse) 和 [PyTorch Scatter](https://github.com/rusty1s/pytorch_scatter)。

**所需依赖**

* torch>=1.13.1
* torch_geometric>=2.4.0
* torch_sparse>=0.6.15
* torch_scatter>=2.1.0
* python3
* scipy
* sklearn
* numpy
* cvxpy
* tqdm

**使用 pip 安装**
```
pip install pygda
```

或者

**本地开发安装**
```
git clone https://github.com/pygda-team/pygda
cd pygda
pip install -e .
```

## 快速开始

### 第 1 步 加载数据
```
from pygda.datasets import CitationDataset

source_dataset = CitationDataset(path, args.source)
target_dataset = CitationDataset(path, args.target)
```

### 第 2 步 构建模型
```
from pygda.models import A2GNN

model = A2GNN(in_dim=num_features, hid_dim=args.nhid, num_classes=num_classes, device=args.device)
```

### 第 3 步 训练模型
```
model.fit(source_data, target_data)
```

### 第 4 步 评估
```
from pygda.metrics import eval_micro_f1, eval_macro_f1

logits, labels = model.predict(target_data)
preds = logits.argmax(dim=1)
mi_f1 = eval_micro_f1(labels, preds)
ma_f1 = eval_macro_f1(labels, preds)
```

## 创建自定义图域适应模型
PyGDA 支持直接使用已有的图域适应模型，也提供了实现自定义模型的接口。
* 自定义模型应继承 ``BaseGDA``。
* 实现 ``fit()``、``forward_model()`` 和 ``predict()`` 方法。

## 参考文献

| **编号** | **论文** | **方法** | **会议或期刊** |
|--------|---------|:----------:|:--------------:|
| 01      | [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907)      |    Vanilla GCN     |   ICLR 2017    |
| 02      | [DANE: Domain Adaptive Network Embedding](https://www.ijcai.org/proceedings/2019/606)      |    DANE     |   IJCAI 2019    |
| 03      | [Adversarial Deep Network Embedding for Cross-network Node Classification](https://arxiv.org/abs/2002.07366) |    ACDNE     |   AAAI 2020    |
| 04      | [Unsupervised Domain Adaptive Graph Convolutional Networks](https://dl.acm.org/doi/10.1145/3366423.3380219)  |   UDAGCN   |    WWW 2020    |
| 05      | [Adversarial Separation Network for Cross-Network Node Classification](https://dl.acm.org/doi/abs/10.1145/3459637.3482228)  |    ASN    |  CIKM 2021  |
| 06      | [Graph Transfer Learning via Adversarial Domain Adaptation with Graph Convolution](https://arxiv.org/abs/1909.01541)  |    AdaGCN    | TKDE 2022 |
| 07      | [Non-IID Transfer Learning on Graphs](https://ojs.aaai.org/index.php/AAAI/article/view/26231)  |  GRADE   |   AAAI 2023    |
| 08      | [Graph Domain Adaptation via Theory-Grounded Spectral Regularization](https://openreview.net/forum?id=OysfLgrk8mk)  |   SpecReg    |   ICLR 2023    |
| 09      | [Structural Re-weighting Improves Graph Domain Adaptation](https://arxiv.org/abs/2306.03221) |   StruRW    |    ICML 2023    |
| 10      | [Improving Graph Domain Adaptation with Network Hierarchy](https://dl.acm.org/doi/10.1145/3583780.3614928)  | JHGDA |  CIKM 2023  |
| 11     | [Bridged-GNN: Knowledge Bridge Learning for Effective Knowledge Transfer](https://dl.acm.org/doi/10.1145/3583780.3614796)  |    KBL     |    CIKM 2023    |
| 12     | [Domain-adaptive Message Passing Graph Neural Network](https://www.sciencedirect.com/science/article/abs/pii/S0893608023002253)  |   DMGNN    |    NN 2023    |
| 13     | [Correntropy-Induced Wasserstein GCN: Learning Graph Embedding via Domain Adaptation](https://ieeexplore.ieee.org/document/10179964)  |   CWGCN    |    TIP 2023    |
| 14     | [SA-GDA: Spectral Augmentation for Graph Domain Adaptation](https://dl.acm.org/doi/10.1145/3581783.3612264)  |  SAGDA   |    MM 2023    |
| 15     | [Empowering Graph Representation Learning with Test-Time Graph Transformation](https://arxiv.org/abs/2210.03561)      |   GTrans   |   ICLR 2023    |
| 16     | [Graph Domain Adaptation: A Generative View](https://dl.acm.org/doi/10.1145/3631712)  |   DGDA   |    TKDD 2024    |
| 17     | [Rethinking Propagation for Unsupervised Graph Domain Adaptation](https://arxiv.org/abs/2402.05660)      |    A2GNN    |   AAAI 2024    |   
| 18     | [Pairwise Alignment Improves Graph Domain Adaptation](https://arxiv.org/abs/2403.01092)      |   PairAlign   |   ICML 2024    |
| 19     | [Structure Enhanced Prototypical Alignment for Unsupervised Cross-Domain Node Classification](https://www.sciencedirect.com/science/article/abs/pii/S0893608024003204)      |   SEPA   |   NN 2024    |
| 20     | [Source Free Unsupervised Graph Domain Adaptation](https://arxiv.org/abs/2112.00955)      |   SOGA   |   WSDM 2024    |
| 21     | [Collaborate to Adapt: Source-Free Graph Domain Adaptation via Bi-directional Adaptation](https://dl.acm.org/doi/10.1145/3589334.3645507)      |   GraphCTA   |   WWW 2024    |
| 22 | [Smoothness Really Matters: A Simple Yet Effective Approach for Unsupervised Graph Domain Adaptation](https://arxiv.org/abs/2412.11654) | TDSS | AAAI 2025 |
| 23 | [Open-Set Cross-Network Node Classification via Unknown-Excluded Adversarial Graph Domain Alignment](https://ojs.aaai.org/index.php/AAAI/article/view/34247) | UAGA | AAAI 2025 |
| 24 | [Aggregate to Adapt: Node-Centric Aggregation for Multi-Source-Free Graph Domain Adaptation](https://arxiv.org/pdf/2502.03033) | GraphATA | WWW 2025 |
| 25 | [Grasp the Key Takeaways from Source Domain for Few Shot Graph Domain Adaptation](https://dl.acm.org/doi/10.1145/3696410.3714743) | GraphInflu | WWW 2025 |
| 26 | [Disentangled Graph Spectral Domain Adaptation](https://openreview.net/forum?id=846O8wcn8K) | DGSDA | ICML 2025 |
| 27 | [PALA: Class-imbalanced Graph Domain Adaptation via Prototype-anchored Learning and Alignment](https://www.ijcai.org/proceedings/2025/356) | PALA | IJCAI 2025 |
| 28 | [Dual Prototype-Enhanced Contrastive Framework for Class-Imbalanced Graph Domain Adaptation](https://proceedings.neurips.cc/paper_files/paper/2025/hash/455b24e256981fb97f7a650993c35c98-Abstract-Conference.html) | ImGDA | NeurIPS 2025 |
| 29 | [Towards Unsupervised Open-Set Graph Domain Adaptation via Dual Reprogramming](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4d3525bc60ba1adc72336c0392d3d902-Abstract-Conference.html) | GraphRTA | NeurIPS 2025 |
| 30 | [Learning Adaptive Distribution Alignment with Neural Characteristic Function for Graph Domain Adaptation](https://openreview.net/forum?id=E22I6z7qFy) | ADAlign | ICLR 2026 |
| 31 | [SAGA: Structural Aggregation Guided Alignment with Dynamic View and Neighborhood Order Selection for Multiview Graph Domain Adaptation](https://openreview.net/forum?id=hC9Ny8iMLi) | SAGA | ICLR 2026 |
| 32 | [Learning Structure-Semantic Evolution Trajectories for Graph Domain Adaptation](https://openreview.net/forum?id=2v7k6Lv4ZU) | DiffGDA | ICLR 2026 |
| 33 | [Enhancing Node-Level Graph Domain Adaptation by Alleviating Local Dependency](https://dl.acm.org/doi/10.1145/3770854.3780221) | DFT | KDD 2026 |
| 34 | [UGDACal: Nodewise Calibrator for Unsupervised Graph Domain Adaptation](https://doi.org/10.1145/3799682.3840741) | UGDACal | CIKM 2026 |
| 35 | [Gradual Adversarial Graph Transfer: Stabilizing Alignment with Dual Transitional Domains](https://doi.org/10.1145/3799682.3840648) | GAGT | CIKM 2026 |
| 36 | [From Small to Large: Cross-Scale Graph Domain Adaptation via Local-Global Structural Alignment](https://openreview.net/forum?id=Sb0yr9VOw6) | LGSA | NeurIPS 2026 |

## 引用

如果 PyGDA 对你的研究或开发有帮助，欢迎引用 [Revisiting, Benchmarking and Understanding Unsupervised Graph Domain Adaptation](https://arxiv.org/abs/2407.11052)。

```
@inproceedings{liu2024revisiting,
title={Revisiting, Benchmarking and Understanding Unsupervised Graph Domain Adaptation},
author={Meihan Liu and Zhen Zhang and Jiachen Tang and Jiajun Bu and Bingsheng He and Sheng Zhou},
booktitle={The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
year={2024},
url={https://openreview.net/forum?id=ZsyFwzuDzD}
}
```

## 开发团队与致谢

该基准由 [Meihan](https://scholar.google.com/citations?user=9Unkk7gAAAAJ&hl=en) 在浙江大学攻读博士学位期间发起并开发。此后，中国矿业大学本科生 [Dezhi Yang](https://github.com/dezhi-research) 为项目的后续开发、扩展和维护作出了重要贡献。

感谢所有推动项目发展、帮助改进 PyGDA 的贡献者。
