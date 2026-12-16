<h1 align="center">SAPGD · IEEE TMM</h1>
<p align="center"><strong>Semantic Abstraction Pyramid with Geodesic Denoising<br>for Zero-Shot Composed Image Retrieval</strong></p>
<p align="center">Weixin Xu · Zhenyu Yang · Yiping Meng · Bing Wang · Shengsheng Qian · Changsheng Xu</p>
<p align="center">
  <a href="#news">📰 News</a> ·
  <a href="#overview">🔎 Overview</a> ·
  <a href="#results">📊 Results</a> ·
  <a href="#getting-started">🚀 Getting Started</a> ·
  <a href="#evaluation">🧪 Evaluation</a> ·
  <a href="#citation">📖 Citation</a>
</p>

## News

- **December 13, 2026** · 🎉 SAPGD has been accepted for publication in **IEEE Transactions on Multimedia (TMM)**.

## Overview

Given a reference image and an edit such as *“has more boxes and they are on the grass”*, SAPGD retrieves images that preserve the relevant subject and reflect the requested change. It requires no training on composed image retrieval examples.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="A pizza box example illustrates six levels of caption abstraction, independent text edits, query fusion, hard-negative selection and geodesic denoising.">
</p>

1. **Build a semantic abstraction pyramid.** Start from one detailed reference description. Remove details progressively to create five more captions. Apply the requested edit independently at every level.
2. **Compose the query.** Give shorter edits more weight, combine their text embeddings, and isolate the positive changes between each original and edited caption. Fuse these signals with the reference embedding.
3. **Refine the ranking.** Shortlist candidates using the embedding width, identify a middle band of hard negatives, and use their shared direction to denoise the query before retrieving again.

The repository includes caption generation, conversion of existing annotations, retrieval, benchmark writers, and offline tests. The [reproduction guide](docs/reproduction.md) explains the data layout, prompts, hyperparameters and evaluation protocols.

## Results

The following percentages are from Tables I and II of the accepted manuscript. Historical submission files and caption caches are under verification and are excluded from this code release.

### CIRCO test

| Backbone | mAP@5 | mAP@10 | mAP@25 | mAP@50 |
|:--|--:|--:|--:|--:|
| ViT-L/14 | 26.46 | 27.97 | 30.51 | 31.51 |
| ViT-G/14 | **35.77** | **37.13** | **39.74** | **40.86** |

### CIRR test

| Backbone | R@1 | R@5 | R@10 | R@50 | Subset R@1 | Subset R@2 | Subset R@3 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| ViT-L/14 | 30.07 | 61.06 | 73.06 | 91.21 | 67.08 | 84.96 | 93.37 |
| ViT-G/14 | **41.18** | **70.46** | **81.11** | **94.89** | **75.78** | **90.48** | **96.17** |

### FashionIQ validation

Each pair gives Recall@10 and Recall@50. The average weights all three categories equally.

| Backbone | Shirt | Dress | Toptee | Average |
|:--|:--:|:--:|:--:|:--:|
| ViT-L/14 | 34.20 / 52.01 | 25.63 / 47.15 | 33.10 / 53.75 | 30.98 / 50.97 |
| ViT-G/14 | **47.35 / 65.80** | **43.33 / 65.00** | **52.63 / 72.77** | **47.77 / 67.86** |

## Getting Started

Use Python 3.10 or newer. The CPU demo operates on synthetic embeddings. It needs no benchmark data, model downloads or API key.

```bash
git clone https://github.com/Wei-Xin-Xu/SAPGD.git
cd SAPGD
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m sapgd.demo
python -m pytest -q
```

For image retrieval, install the OpenCLIP extra and prepare the [official splits and caption files](docs/reproduction.md#data-layout).

```bash
python -m pip install -e ".[retrieval]"
python -m sapgd.retrieve --dataset circo --root data/CIRCO \
  --captions data/captions/circo-test.jsonl --backbone L
```

Each JSONL record pairs a query ID and reference image ID with six original captions and six edits. You can [generate captions](docs/reproduction.md#generate-captions) or [convert existing annotations](docs/reproduction.md#convert-existing-annotations). Retrieval from cached captions makes no language-model API calls.

## Evaluation

The commands below assume the layout in the [reproduction guide](docs/reproduction.md). Use `--backbone G` for the larger model. Feature caches and result directories are separated by backbone.

```bash
python -m sapgd.retrieve --dataset cirr --root data/CIRR \
  --captions data/captions/cirr-test1.jsonl --backbone L

for category in shirt dress toptee; do
  python -m sapgd.retrieve --dataset fashioniq --category "$category" \
    --root data/FashionIQ --captions "data/captions/fashioniq-$category-val.jsonl" \
    --backbone L
done
python -m sapgd.fashioniq outputs/L
```

| Benchmark | Default output for ViT-L/14 | Evaluation |
|:--|:--|:--|
| CIRCO | `outputs/L/circo-test.json` | Submit the top 50 images per query to [CIRCO](https://circo.micc.unifi.it/evaluation). |
| CIRR | `outputs/L/cirr-recall.json` and `outputs/L/cirr-recall_subset.json` | Submit the full and subset files separately to [CIRR](https://cirr.zheyuanliu.me/evaluate). |
| FashionIQ | `outputs/L/fashioniq-<category>-metrics.json` | Compute Recall@10 and Recall@50 locally from the validation labels. |

CIRR uses an image term for the full gallery and a separate text-only composition for the subset. The reference image is excluded from both final rankings. [Protocol details and ablations](docs/reproduction.md#retrieval-settings)

## Citation

```bibtex
@article{xu2026sapgd,
  title   = {{SAPGD}: Semantic Abstraction Pyramid with Geodesic Denoising for Zero-Shot Composed Image Retrieval},
  author  = {Xu, Weixin and Yang, Zhenyu and Meng, Yiping and Wang, Bing and Qian, Shengsheng and Xu, Changsheng},
  journal = {IEEE Transactions on Multimedia},
  year    = {2026},
  note    = {Accepted for publication}
}
```

## Acknowledgments and License

Our implementation builds on the semantic editing approach of [SEIZE](https://github.com/yzy-bupt/SEIZE). We thank the maintainers of [OpenCLIP](https://github.com/mlfoundations/open_clip), [LAVIS](https://github.com/salesforce/LAVIS), [CIRCO](https://github.com/miccunifi/CIRCO), [CIRR](https://github.com/Cuberick-Orion/CIRR) and [FashionIQ](https://github.com/XiaoxiaoGuo/fashion-iq).

The original code is released under the [MIT License](LICENSE). The paper, its figure, dataset content and third-party model weights remain subject to their respective terms.
