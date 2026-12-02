# S²-MAS: A Society-Scale Multi-Agent Simulation Framework with a 500-Million-Persona Resource

[![arXiv Paper](https://img.shields.io/badge/arXiv-2610.27746-b31b1b?logo=arxiv)](https://arxiv.org/abs/2610.27746)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-YN%20Models-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/collections/ya9919/s-mas-models-yn)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/ya9919/s2-mas-synthetic-household-companion)
[![Synced (机器之心) Coverage](https://img.shields.io/badge/Synced%20%28%E6%9C%BA%E5%99%A8%E4%B9%8B%E5%BF%83%29-Coverage-0078D4)](https://mp.weixin.qq.com/s/7aATIcTRhA2hkn5qyFNOJg)
[![GitHub Stars](https://img.shields.io/github/stars/KataDavidXD/s2-mas?style=flat&logo=github)](https://github.com/KataDavidXD/s2-mas/stargazers)

S²-MAS combines a reusable population resource, learned decision policies and explicit financial accounting. The **YN family** comprises YN-322m, YN-421m, YN-4b and YN-9b, with suffixes identifying training variants and execution formats.

- **500M synthetic household personas** form the population resource.
- **12M distinct households** completed a paired purchase-funding application: 24M one-shot choices and 288M monthly ledger states in 3 h 59 min 17 s on 14 GPUs (8 H100 and 6 A100).
- **74.554% accuracy and 38.375% question-macro F1** for YN-421m-mlx on the 240,458-record common consumer-choice test.
- **1,060-household consumption experiment:** standalone 4B/9B policies, fully rational benchmarks, advice variants, group MAE, information-timing interventions and paired consumption–cash responses. Standalone 9B's annual MAE is 3.42% lower than the deterministic rational benchmark's, while its population mean is 19.7% below observed consumption.

**2 December 2026 replay revision** · [Full manuscript, working paper and source packages](https://github.com/KataDavidXD/s2-mas/releases/tag/paper-2026-12-02-4090d) · [Revised purchase-funding aggregates](https://github.com/KataDavidXD/s2-mas/tree/paper-2026-12-02-4090d/paper/source_data)

**1 December working paper** · [How Well Can S²-MAS Simulate Millions of Household Decisions, and at What Cost?](paper/S2_MAS_Paper.pdf) · [Editable source](paper/S2_MAS_Working_Paper_source.zip) · [LaTeX and figures](paper/) · [Aggregate results](paper/data/) · [中文](README_ZH.md)

Working paper · 1 December 2026 · 10 pages. The earlier framework manuscript is available as [arXiv v6](https://arxiv.org/abs/2610.27746v6).

![S²-MAS framework](paper/figures/F1.png)

![Household consumption experiment](paper/figures/household_scenario.png)

| Resource | Entry point and scope |
|---|---|
| Paper and scientific scripts | [Paper resources](paper/README.md), [aggregate figure code](paper/figure_code/) and [decision-model training and evaluation](reproduction/training/README.md) |
| Decision models | [Model catalog](resources/MODEL_CATALOG.md) and [YN model collection](https://huggingface.co/collections/ya9919/s-mas-models-yn); formerly `sharp-*`; old repository URLs redirect to the current `YN-*` entries |
| Synthetic companion | [Generation code, schema and terms](resources/public_companion/README.md); 2M independently constructed financial personas and 32k unlabelled inputs; [dataset](https://huggingface.co/datasets/ya9919/s2-mas-synthetic-household-companion) |
| Wikidata component | [CC0 knowledge files](resources/wikidata/README.md): 38 entities and 66 parent/type relations |

The 500M resource, 12M executed cohort and independently generated public companion have distinct roles. The controlled state-writeback benchmarks run up to 1,000 agents; the population application measures the preparation–inference–ledger pipeline. Reported decision throughput counts input tokens processed, not generated output tokens.

Public scientific plotting, training and evaluation scripts use [Apache-2.0](LICENSE). The GENESE/MAS engine implementation remains private. Companion data use [research-use data terms](resources/public_companion/LICENSE-DATA.md); Wikidata remains [CC0](resources/wikidata/LICENSE-CC0.md). Project models use [controlled research terms](resources/models/LICENSE-CONTROLLED-RESEARCH.md).

Research contact: [yl9919@connect.hku.hk](mailto:yl9919@connect.hku.hk).
