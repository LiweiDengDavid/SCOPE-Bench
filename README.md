# Content Depth Matters in Short-Video Recommendation: Rethinking the Attention Economy

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/get-started/locally/)
[![arXiv](https://img.shields.io/badge/arXiv-2608.13990-b31b1b.svg)](https://arxiv.org/abs/2608.13990)
[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://arxiv.org/abs/2608.13990)

Official PyTorch implementation of **Content Depth Matters in Short-Video Recommendation: Rethinking the Attention Economy** (**SCOPE-Bench**, **ICLR 2027**).

<p align="center">
  <a href="https://openreview.net/profile?id=~Liwei_Deng3"><b>Liwei Deng</b></a><sup>1</sup>
  &nbsp;·&nbsp;
  <a href="https://openreview.net/profile?id=~Jing_Jiang6"><b>Jing Jiang</b></a><sup>1</sup>
  &nbsp;·&nbsp;
  <a href="https://openreview.net/profile?id=~Zhiwei_Li5"><b>Zhiwei Li</b></a><sup>1</sup>
  &nbsp;·&nbsp;
  <a href="https://openreview.net/profile?id=~Allison_Clarke2"><b>Allison Clarke</b></a><sup>2</sup>
  &nbsp;·&nbsp;
  <a href="https://openreview.net/profile?id=~Yang_Wang134"><b>Yang Wang</b></a><sup>2</sup>
  &nbsp;·&nbsp;
  <a href="https://openreview.net/profile?id=~Guodong_Long1"><b>Guodong Long</b></a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> University of Technology Sydney<br>
  <sup>2</sup> Department of Health, Disability and Ageing
</p>

📄 [Paper](https://arxiv.org/pdf/2608.13990) · [arXiv](https://arxiv.org/abs/2608.13990) · [Project page](https://liweidengdavid.github.io/SCOPE-Bench/)

## 🔥 News

- **[2026-12]** 🎉 **SCOPE-Bench has been accepted to ICLR 2027!** We thank the reviewers and area chairs for their constructive feedback. With this acceptance, we release the CDS annotation code, the prepared training bundles, and the full Qwen CDS scores.

## 🎯 Overview

**SCOPE-Bench** (**S**hort-video **CO**ntent de**P**th **E**valuation Benchmark) measures short-video content depth from two complementary perspectives:

- **Item level:** **Content Depth Score (CDS)** measures how deeply a video presents and develops information using a seven-level rubric.
- **Recommendation-list level:** **List-wise Content Depth Score (LCDS)** measures the content depth of a top-k recommendation list, supporting cognitive-aware recommender-system evaluation beyond engagement alone.

CDS captures informational and reasoning depth; it does not assess factual correctness, safety, or other independent dimensions of content quality.

<p align="center">
  <img src="assets/Overview_a.png" alt="Workflow of CDS annotation" width="100%">
</p>
<p align="center"><em>(a) Item-level CDS annotation workflow.</em></p>

<p align="center">
  <img src="assets/Overview_b.png" alt="Workflow of cognitive-aware recommender-system evaluation" width="100%">
</p>
<p align="center"><em>(b) Recommendation-list-level content-aware evaluation workflow.</em></p>

A single experiment reports:

- engagement-oriented metrics: **Recall**, **NDCG**, and **Precision**;
- content-depth metrics: **A-LCDS** and **E-LCDS**.

All metrics share the same top-k settings (`[10, 20, 50]` by default). The repository includes data preparation, CDS annotation, model training, hyperparameter search, and unified evaluation.

## 📊 Benchmark

SCOPE-Bench extends the open-source ShortVideo dataset with CDS annotations for its 150K videos. The source datasets reported in the paper contain:

| Dataset           | Users | Items   | Interactions |
| ----------------- | ----- | ------- | ------------ |
| ShortVideoSampled | 6,654 | 31,496  | 128,105      |
| ShortVideoFull    | 10,000 | 153,561 | 1,007,746    |

The downloadable training bundles apply click-positive filtering and retain users with at least four positive interactions; their post-filter statistics and split details are documented in [datasets/README.md](datasets/README.md).

The paper reports benchmark results for 13 representative baselines: **BPR, LightGCN, NCF, VBPR, BM3, DiffMM, GRCN, REARM, FREEDOM, MGCN, LGMRec, LATTICE,** and **FITMM**. Beyond this paper-facing suite, the repository provides **54 model implementations** spanning centralized ID-only, centralized multimodal, federated ID-only, federated multimodal, and sequential recommendation. See [docs/models.md](docs/models.md) for the complete list and model references.

`configs/datasets/ShortVideoFull.yaml` provides the HPO-tuned defaults for all
13 paper-facing baselines. These model-specific settings are applied
automatically when a baseline is run on `ShortVideoFull`; explicit command-line
or configuration overrides still take precedence.

## 📂 Project Structure

```text
SCOPE-Bench/
├── configs/                # Dataset and model configurations
├── core/                   # Training, evaluation, HPO, and metrics
├── datasets/               # Prepared benchmark datasets
├── models/                 # Recommendation models
├── scoring/                # CDS annotation pipeline
├── scripts/                # Data preparation and validation tools
├── main.py                 # Single-model entry point
└── run_scope_baselines.sh  # Primary benchmark launcher
```



## 📝 Installation

```bash
git clone https://github.com/LiweiDengDavid/SCOPE-Bench.git
cd SCOPE-Bench

python -m venv .venv
source .venv/bin/activate

# Install the PyTorch build appropriate for your CUDA environment first.
pip install torch torchvision
pip install -e ".[torch,multimodal,scoring,hpo]"
```



## 👉 Data Preparation

Download the benchmark artifacts and source dataset from:

- Original WWW2025 ShortVideo dataset: [tsinghua-fib-lab/ShortVideo_dataset](https://github.com/tsinghua-fib-lab/ShortVideo_dataset)
- Prepared benchmark bundles (`ShortVideoSampled/`, `ShortVideoFull/`), alignment-corrected item metadata (`items_final_fixed.json`), and full Qwen CDS scores (`cds_scores/Qwen3_7_Max_CDS_scores.jsonl`): [LiweiDeng/SCOPE-Bench on Hugging Face](https://huggingface.co/datasets/LiweiDeng/SCOPE-Bench)
- CDS annotation and scoring code: [`scoring/`](scoring/README.md)

> [!IMPORTANT]
> SCOPE-Bench builds upon the WWW2025 ShortVideo dataset. During data preparation, we observed that a small portion of the ASR transcripts in the public release were not aligned with their corresponding videos. We therefore manually reviewed and corrected the affected alignments and provide a harmonized, benchmark-ready version of the data. We recommend using this prepared release when reproducing SCOPE-Bench results. The corresponding preprocessing and alignment steps are documented in [docs/dataset_repair.md](docs/dataset_repair.md).

Place the downloaded artifacts at:

```text
datasets/ShortVideoSampled/
datasets/ShortVideoFull/
scoring/results/Qwen3_7_Max_CDS_scores.jsonl
```

Validate the dataset before training:

```bash
python scripts/validate_short_video_bundle.py --datasets ShortVideoSampled
```



## 🚀 Quick Start

Train and evaluate one model:

```bash
python main.py \
  --model LightGCN \
  --dataset ShortVideoSampled \
  --max_epochs 500 \
  --gpu_id 0
```

Run all primary baselines:

```bash
GPU=0 bash run_scope_baselines.sh
```

Or run a selected subset:

```bash
MODELS="BPR LightGCN NCF VBPR BM3" EPOCHS=100 GPU=0 \
bash run_scope_baselines.sh
```

Each run writes `Recall@K`, `NDCG@K`, `Precision@K`, `A-LCDS@K`, and `E-LCDS@K` to the same logs and result files under:

```text
outputs/results/<MODEL>/<DATASET>/<TYPE>/
```

For advanced usage, see [model details](docs/models.md), [configuration](docs/Tutorial/02-configuration.md), [hyperparameter optimization](docs/Tutorial/04-hpo.md), [LCDS evaluation](docs/Tutorial/08-lcds.md), and the [CDS annotation guide](scoring/README.md).

## 🤝 Acknowledgements

SCOPE-Bench is built upon the original [ShortVideo dataset](https://github.com/tsinghua-fib-lab/ShortVideo_dataset). Its implementation also draws upon and takes inspiration from [MMRec](https://github.com/enoche/MMRec), [RecBole](https://github.com/RUCAIBox/RecBole), [Tenrec](https://github.com/yuangh-x/2022-NIPS-Tenrec), and [FedVLR](https://github.com/mtics/FedVLR). We sincerely thank their authors and contributors for making these valuable resources publicly available.

## 🌟 Citation

If you find SCOPE-Bench useful, please consider citing our work and giving this repository a star ⭐.

```bibtex
@misc{deng2026contentdepthmattersshortvideo,
      title={Content Depth Matters in Short-Video Recommendation: Rethinking the Attention Economy},
      author={Liwei Deng and Jing Jiang and Zhiwei Li and Yang Wang and Guodong Long},
      year={2026},
      eprint={2608.13990},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2608.13990},
}
```

## 📄 License

The code is released under the [MIT License](LICENSE). Dataset and model artifacts remain subject to their original licenses and terms.
