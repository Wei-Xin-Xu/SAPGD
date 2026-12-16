<h1 align="center">SAPGD · IEEE TMM</h1>
<p align="center"><strong>Semantic Abstraction Pyramid with Geodesic Denoising<br>for Zero-Shot Composed Image Retrieval</strong></p>
<p align="center">Weixin Xu · Zhenyu Yang · Yiping Meng · Bing Wang · Shengsheng Qian · Changsheng Xu</p>
<p align="center">
  <a href="#news">📰 News</a> ·
  <a href="#overview">🔎 Overview</a> ·
  <a href="#results">📊 Results</a> ·
  <a href="data/README.md">📦 Data</a> ·
  <a href="#getting-started">🚀 Getting Started</a> ·
  <a href="#build-the-caption-pyramid">📝 Captioning</a> ·
  <a href="#run-retrieval">🔍 Retrieval</a> ·
  <a href="#evaluation">🧪 Evaluation</a> ·
  <a href="#citation">📖 Citation</a>
</p>

## News

- **December 17, 2026** · Released [caption pyramids and verified predictions](data/README.md) with a [step-by-step retrieval guide](#getting-started).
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

Tables I and II of the accepted manuscript report the following percentages. See the [file-by-file verification notes](data/README.md) for the official responses and the provenance of each released ranking.

### CIRCO test

The official evaluator reproduced all four scores for each archived file. Download the predictions for [ViT-L/14](data/predictions/circo-vit-l-14.json) or [ViT-G/14](data/predictions/circo-vit-g-14.json).

| Backbone | mAP@5 | mAP@10 | mAP@25 | mAP@50 |
|:--|--:|--:|--:|--:|
| ViT-L/14 | 26.46 | 27.97 | 30.51 | 31.51 |
| ViT-G/14 | **35.77** | **37.13** | **39.74** | **40.86** |

### CIRR test

[Download verified CIRR rankings](data/README.md#cirr-test1). For ViT-G/14, use the [combined JSONL](data/predictions/cirr-vit-g-14.jsonl) for analysis or submit the [full](data/predictions/cirr-vit-g-14-recall.json) and [subset](data/predictions/cirr-vit-g-14-recall_subset.json) JSON files separately. Both rankings were rebuilt from the [six-level captions](data/captions/cirr-test1.jsonl) and checked on the official evaluator.

| Backbone | R@1 | R@5 | R@10 | R@50 | Subset R@1 | Subset R@2 | Subset R@3 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| ViT-L/14 | 30.07 | 61.06 | 73.06 | 91.21 | 67.08 | 84.96 | 93.37 |
| ViT-G/14 | **41.18** | **70.46** | **81.11** | **94.89** | **75.78** | **90.48** | **96.17** |

### FashionIQ validation

Each pair gives Recall@10 and Recall@50. The average weights all three categories equally. Download [shirt](data/captions/fashioniq-shirt-val.jsonl), [dress](data/captions/fashioniq-dress-val.jsonl) and [toptee](data/captions/fashioniq-toptee-val.jsonl) captions. See the [hit counts and tie handling](data/README.md#fashioniq-validation) for both backbones.

| Backbone | Shirt | Dress | Toptee | Average |
|:--|:--:|:--:|:--:|:--:|
| ViT-L/14 | 34.20 / 52.01 | 25.63 / 47.15 | 33.10 / 53.75 | 30.98 / 50.97 |
| ViT-G/14 | **47.35 / 65.80** | **43.33 / 65.00** | **52.63 / 72.77** | **47.77 / 67.86** |

## Getting Started

Choose your starting point.

| What you have | Where to start | What you need |
|:--|:--|:--|
| A reported score to check | [Verified submissions](data/README.md) | Download the corresponding JSON and use the official evaluator. No model is needed. |
| Six original and six edited captions per query | [Prepare the split](#prepare-the-split), then [run retrieval](#run-retrieval) | Official images and annotations, caption JSONL and OpenCLIP |
| Original images and edit instructions | [Build the caption pyramid](#build-the-caption-pyramid) | InstructBLIP for reference captions and a language model for abstraction and editing |
| Enriched annotations from an earlier run | [Convert existing annotations](docs/reproduction.md#convert-existing-annotations) | Official split and enriched JSON array |

### Install and test

Use Bash and Python 3.10–3.12. Run commands from the repository root. The demo ranks synthetic image embeddings on CPU. The tests make no model downloads or API requests.

```bash
git clone https://github.com/Wei-Xin-Xu/SAPGD.git
cd SAPGD
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test,retrieval]"
python -m sapgd.demo
python -m pytest -q
```

### Prepare the split

Download the images and unmodified annotations for [CIRCO](https://github.com/miccunifi/CIRCO), [CIRR](https://github.com/Cuberick-Orion/CIRR) or [FashionIQ](https://github.com/XiaoxiaoGuo/fashion-iq). Follow the [directory tree](docs/reproduction.md#data-layout). Keep generated captions separate from official query files. A single reference image can have several different edits.

| Split | Required query file | Queries | Gallery |
|:--|:--|--:|--:|
| CIRCO test | `data/CIRCO/annotations/test.json` | 800 | 123,403 |
| CIRR test1 | `data/CIRR/cirr/captions/cap.rc2.test1.json` | 4,148 | 2,315 |
| FashionIQ shirt | `data/FashionIQ/captions/cap.shirt.val.json` | 2,038 | 6,346 |
| FashionIQ dress | `data/FashionIQ/captions/cap.dress.val.json` | 2,017 | 3,817 |
| FashionIQ toptee | `data/FashionIQ/captions/cap.toptee.val.json` | 1,961 | 5,373 |

Select **one** configuration below in your shell. The following examples use these variables for every stage. Change the FashionIQ category and repeat the steps for each of the three splits.

```bash
# CIRCO test
SPLIT=(--dataset circo --root data/CIRCO)
TAG=circo-test
```

```bash
# CIRR test1
SPLIT=(--dataset cirr --root data/CIRR)
TAG=cirr-test1
```

```bash
# FashionIQ validation
CATEGORY=shirt  # shirt, dress or toptee
SPLIT=(--dataset fashioniq --root data/FashionIQ --category "$CATEGORY")
TAG="fashioniq-$CATEGORY-val"
```

Check the query IDs, reference images, gallery index and file paths before loading a model. Omit `--images` if you only want to validate annotations or saved rankings.

```bash
python -m sapgd.check "${SPLIT[@]}" --images
```

## Build the caption pyramid

Skip this section if you already have [aligned six-level JSONL](data/README.md#caption-pyramids). The example writes new files to `data/generated/` so the source files remain intact.

### 1. Describe each reference image

Install [LAVIS with InstructBLIP](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip) in a separate Python 3.10 environment. Follow the provider's instructions to obtain the Vicuna v1.1 7B weights. Set `llm_model` in LAVIS's [Vicuna configuration](https://github.com/salesforce/LAVIS/blob/main/lavis/configs/models/blip2/blip2_instruct_vicuna7b.yaml) to your local weight directory. The commands below assume the LAVIS checkout is next to SAPGD.

```bash
git clone https://github.com/salesforce/LAVIS.git ../LAVIS
python3.10 -m venv .venv-lavis
.venv-lavis/bin/python -m pip install -e ../LAVIS
.venv-lavis/bin/python -c "from lavis.models import load_model_and_preprocess"
```

Run a single reference first. Inspect the first JSONL line, then resume without the limit. Each distinct reference produces one `reference` and `caption` pair. The images stay on your machine.

```bash
DESC="data/generated/$TAG-descriptions.jsonl"
.venv-lavis/bin/python -m sapgd.generate describe "${SPLIT[@]}" \
  --device cuda --output "$DESC" --limit 1
head -n 1 "$DESC"
.venv-lavis/bin/python -m sapgd.generate describe "${SPLIT[@]}" \
  --device cuda --output "$DESC"
```

### 2. Abstract the description and edit each level

Use the original retrieval environment for this step. The editor receives one detailed caption, progressively removes details and applies the query modification independently to each of the six descriptions.

| Level | What changes |
|:--|:--|
| `full` | Keep the detailed description from InstructBLIP. |
| `L-4` | Remove brands, model names, materials and finishes. |
| `L-3` | Remove colors, lighting and time-of-day cues. |
| `L-2` | Drop exact sizes, angles, counts and other numeric details. |
| `L-1` | Drop secondary objects and peripheral context. |
| `L-0` | Keep the subject, defining action or attribute and a short setting when useful. |

**This step uses a paid text API.** Set `OPENAI_API_KEY` through your environment or secret manager. The study used GPT-4o at temperature 0.2. Choose a model available to your account that supports Chat Completions and JSON output. Each query uses seven calls before retries, one for abstraction and six for editing. For CIRCO test, that is 5,600 calls for a fresh split.

```bash
source .venv/bin/activate
python -m pip install -e ".[editing]"
MODEL=gpt-4o
CAPTIONS="data/generated/$TAG.jsonl"
python -m sapgd.generate edit "${SPLIT[@]}" --descriptions "$DESC" \
  --output "$CAPTIONS" --model "$MODEL" --limit 1
head -n 1 "$CAPTIONS" | python -m json.tool
```

Review `original`, `edited` and the available `noise_tables` in order. The two caption arrays contain six strings each. To finish the remaining queries, rerun the same command without the limit.

```bash
python -m sapgd.generate edit "${SPLIT[@]}" --descriptions "$DESC" \
  --output "$CAPTIONS" --model "$MODEL"
python -m sapgd.check "${SPLIT[@]}" --captions "$CAPTIONS"
```

Both generation commands resume completed records. Keep the adjacent `.run.json` files. Use new paths after changing the split, generator or model. A failed query restarts at the abstraction step. Sampling, prompts and model revisions can affect new captions.

## Run retrieval

### 3. Validate the input and choose a backbone

If you generated captions above, skip the next code block and keep `CAPTIONS` as set. To use an existing file, set `CAPTIONS` to its path. The [data guide](data/README.md) lists the available files and their verification status. For a released split, the file name follows the split tag.

```bash
CAPTIONS="data/captions/$TAG.jsonl"
```

The historical files may contain blank edits. Use `--allow-empty-edits` only when reproducing those files. For new outputs, keep strict validation. The example below uses the clean defaults and enables the flag for the archived inputs.

```bash
EXTRA=()
case "$CAPTIONS" in
  data/captions/circo-test.jsonl|data/captions/cirr-test1.jsonl)
    EXTRA=(--allow-empty-edits) ;;
esac
python -m sapgd.check "${SPLIT[@]}" --captions "$CAPTIONS" "${EXTRA[@]}"
```

### 4. Encode the gallery, compose the query and rank

The first run loads the OpenCLIP checkpoint and encodes the gallery. Later runs reuse the image index under `.cache/sapgd/`. For each query, the retriever encodes the twelve captions, fuses the reference and text features, mines hard negatives and applies geodesic denoising. No language-model service is used during retrieval.

```bash
BACKBONE=L  # L for ViT-L/14 or G for ViT-bigG/14
DEVICE=cuda  # use cpu if needed
RUN=outputs
python -m sapgd.retrieve "${SPLIT[@]}" --captions "$CAPTIONS" \
  --backbone "$BACKBONE" --device "$DEVICE" --batch-size 32 \
  --cache .cache/sapgd --output "$RUN" "${EXTRA[@]}"
```

Change `BACKBONE` to `G` and repeat the retrieval command for the larger model. Use a different `RUN` directory when comparing caption files or settings. Each run records the input hashes and settings next to its predictions. Reduce `--batch-size` if image encoding runs out of memory. See [parameters and caching](docs/reproduction.md#retrieval-settings).

## Evaluation

### 5. Check and score the output

Run the block for your benchmark. Only the ranking JSON files go to the official evaluators. Keep captions, model settings and run records locally.

**CIRCO test** · Verify the 800 lists of 50 image IDs. Submit `circo-test.json` at the [official evaluator](https://circo.micc.unifi.it/evaluation) and read mAP@5, 10, 25 and 50 from the email receipt.

```bash
python -m sapgd.check --dataset circo --root data/CIRCO \
  --predictions "$RUN/$BACKBONE/circo-test.json"
```

**CIRR test1** · Validate the full and subset rankings, then submit each JSON separately to [CIRR](https://cirr.zheyuanliu.me/evaluate). The full pass includes the reference feature. The subset pass omits that term and returns three members of the query group. The reference image is excluded from both results.

```bash
python -m sapgd.check --dataset cirr --root data/CIRR \
  --predictions "$RUN/$BACKBONE/cirr-recall.json" \
                "$RUN/$BACKBONE/cirr-recall_subset.json"
```

The same command in step 4 also writes `cirr-rankings.jsonl`. Match its `id` with the caption file to inspect a query, the six pairs of captions and both rankings. For example, run the following from the repository root to read the first pair in the released G file.

```bash
python - <<'PY'
import json
from pathlib import Path

data = Path("data")
with (data / "predictions/cirr-vit-g-14.jsonl").open(encoding="utf-8") as stream:
    result = json.loads(next(stream))
with (data / "captions/cirr-test1.jsonl").open(encoding="utf-8") as stream:
    row = next(r for r in map(json.loads, stream) if r["id"] == result["id"])
print(row["id"], row["reference"])
for level, before, after in zip(
    ("full", "L-4", "L-3", "L-2", "L-1", "L-0"), row["original"], row["edited"]
):
    print(level, before, "->", after)
print(result["recall"][:5], result["recall_subset"])
PY
```

**FashionIQ validation** · Each retrieval writes `fashioniq-<category>-rankings.json` and `fashioniq-<category>-metrics.json`. Compute the unweighted category means after running shirt, dress and toptee with the same backbone. The command averages full-precision Recall@10 and Recall@50 before rounding. Preserve the gallery order and use the full CPU distance sort. Ties at rank 10 can affect dress scores on different platforms.

```bash
python -m sapgd.fashioniq "$RUN/$BACKBONE"
```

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
