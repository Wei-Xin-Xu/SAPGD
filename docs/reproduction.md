# Reproducing SAPGD

[Back to the main page](../README.md) · [Data](#data-layout) · [Caption generation](#generate-captions) · [Conversion](#convert-existing-annotations) · [Retrieval](#retrieval-settings)

## Data layout

Obtain images and annotations from [CIRCO](https://github.com/miccunifi/CIRCO), [CIRR](https://github.com/Cuberick-Orion/CIRR) and [FashionIQ](https://github.com/XiaoxiaoGuo/fashion-iq). Keep the original splits intact. Pass the corresponding benchmark folder to `--root`. For FashionIQ, replace `<category>` with `shirt`, `dress` or `toptee`.

```text
data/
├── CIRCO/
│   ├── annotations/test.json
│   └── COCO2017_unlabeled/
│       ├── annotations/image_info_unlabeled2017.json
│       └── unlabeled2017/
├── CIRR/
│   ├── cirr/
│   │   ├── captions/cap.rc2.test1.json
│   │   └── image_splits/split.rc2.test1.json
│   └── test1/
├── FashionIQ/
│   ├── captions/cap.<category>.val.json
│   ├── image_splits/split.<category>.val.json
│   └── images/
└── captions/
    ├── circo-test.jsonl
    ├── cirr-test1.jsonl
    └── fashioniq-<category>-val.jsonl
```

The split maps determine the gallery. Each CIRR image path is relative to the CIRR root. The FashionIQ loader expects PNG files. Check the [caption inventory](../data/README.md#caption-pyramids) for available files. The tree shows expected input paths for all benchmarks. To use them, go directly to the [retrieval commands](../README.md#getting-started). For CIRCO and CIRR, keep `--allow-empty-edits` to preserve the blank edits in the archive. The two optional workflows below write to separate paths so you can compare new captions with the archived files.

### Caption format

Store one UTF-8 JSON object per line. Both arrays go from the most detailed level to the most abstract one. Here is a synthetic record.

```json
{"id":"0","reference":"101","original":["A red ceramic cup stands on a small desk by a sunlit window.","A red cup stands on a small desk by a sunlit window.","A cup stands on a small desk by a window.","A cup stands on a desk by a window.","A cup stands on a desk.","A cup stands."],"edited":["A blue ceramic cup stands on a small desk by a sunlit window.","A blue cup stands on a small desk by a sunlit window.","A blue cup stands on a small desk by a window.","A blue cup stands on a desk by a window.","A blue cup stands on a desk.","A blue cup stands."]}
```

| Field | Meaning |
|:--|:--|
| `id` | String form of the CIRCO `id`, CIRR `pairid` or zero-based FashionIQ row number within a category |
| `reference` | Gallery identifier of the reference image |
| `original` | The detailed caption and five abstractions, ordered `full`, `L-4`, `L-3`, `L-2`, `L-1`, `L-0` |
| `edited` | One edited caption for each original, in matching order |

The optional `noise_tables` field stores six lists in the same order. A list contains the saved span, reason and action when available. An empty list means that the editor recorded no changes. A null entry means that the archive has no table for that level. Retrieval only uses the original and edited text.

A reference image may appear in several queries. The loader checks both the query ID and the reference ID. It rejects repeated IDs, missing queries, mismatched references and malformed levels.

## Generate captions

### 1. Describe the reference images

Use an environment with [Salesforce LAVIS](https://github.com/salesforce/LAVIS), its InstructBLIP Vicuna-7B configuration and the required model weights. Follow the model provider's access and installation instructions. The image captioner runs locally. It requires substantial memory, so use a separate environment if its dependencies conflict with retrieval.

From the repository root, run the following command in that environment.

```bash
python -m sapgd.generate describe --dataset circo --root data/CIRCO \
  --output data/captions/circo-descriptions.jsonl --device cuda
```

The command writes one description per distinct reference. You can also supply a file of your own with one record like `{"reference":"101","caption":"A red cup stands on a desk."}` per image.

### 2. Abstract and edit

Install the optional language-model client. Configure `OPENAI_API_KEY` in the current environment through your local secret manager. Keep credentials outside the repository.

**This step sends text to the model API and may incur charges.** It sends the reference description, its abstractions and the requested modification. Images stay local. A completed query uses one abstraction request and six editing requests, plus any retries. Start with one query.

```bash
python -m pip install -e ".[editing]"
python -m sapgd.generate edit --dataset circo --root data/CIRCO \
  --descriptions data/captions/circo-descriptions.jsonl \
  --output data/captions/circo-regenerated.jsonl --model gpt-4o --limit 1
```

Rerun without `--limit 1` to finish the split. Each command skips completed records in its output file. Use a fresh file when changing the model, prompts or split. If a request fails midway through a query, the next run restarts that query. For CIRR use `--dataset cirr --root data/CIRR`. For FashionIQ add the category, for example `--dataset fashioniq --root data/FashionIQ --category dress`.

The study used five beams for InstructBLIP and GPT-4o at temperature 0.2. The release provides cleaned prompt templates and a compact worked example in [generate.py](../sapgd/generate.py). Regeneration can differ from the historical text because of sampling, prompts and model revisions. Preserve the caption file when comparing retrieval configurations.

## Convert existing annotations

If you already have enriched annotations, convert them without model inference or network access. Provide a clean official split under `--root` and a separate enriched JSON array as `--input`.

```bash
python -m sapgd.convert --dataset circo --root data/CIRCO \
  --input data/enriched/circo.json --output data/captions/circo-converted.jsonl --save-edits
```

Each enriched row must retain the native query fields and supply `blip2_caption_InstructBLIP`, `gpt4o_5levels` and `noise_fix`. For each level, `noise_fix[level]["revised_caption"]` holds the edited caption. The converter verifies the reference, requested edit, and any group or target against the official split. Use `--save-edits` to preserve available edit tables alongside the four required fields.

Conversion fails on conflicting IDs and empty edits by default. To reproduce a legacy run, `--keep-last` uses the last occurrence of each query ID and checks it against the clean split. `--allow-empty-edits` preserves blank captions as empty strings. Pass the same empty-edit flag to retrieval if you use this option. No text is imputed.

An existing enriched CIRR array may contain repeated query IDs and missing revisions. Use a clean, unique test1 split for the benchmark root. Inspect the duplicate and blank counts before accepting the conversion.

```bash
python -m sapgd.convert --dataset cirr --root data/CIRR \
  --input data/enriched/cirr.json --output data/captions/cirr-converted.jsonl \
  --keep-last --allow-empty-edits --save-edits
python -m sapgd.check --dataset cirr --root data/CIRR \
  --captions data/captions/cirr-converted.jsonl --allow-empty-edits
```

## Retrieval settings

The implementation follows the experimental scripts for level fusion and hard-negative mining. All image and text features are normalized. Long descriptions are split at periods when they exceed the tokenizer's content budget. Each caption is represented by the normalized average of its normalized sentence vectors.

| Dataset | Text α | Increment β | Length γ | Step λ | Normalize each positive increment |
|:--|--:|--:|--:|--:|:--:|
| CIRCO | 0.59 | 0.23 | 0.69 | 0.65 | No |
| CIRR | 0.56 | 0.29 | 0.84 | 0.87 | Yes |
| FashionIQ | 0.48 | 0.27 | 0.40 | 1.09 | Yes |

The reference coefficient is `1 − α − β`. The CIRR subset pass omits this term and keeps α and β unchanged. Both passes select hard negatives from the full gallery. The subset pass then restricts the final ranking to the supplied group. The optional `--shared-subset-query` flag uses the same composed query for both rankings and writes its results to a separate directory.

| Flag | OpenCLIP model | Pretrained weights |
|:--|:--|:--|
| `--backbone L` | `ViT-L-14` | `openai` |
| `--backbone G` | `ViT-bigG-14` | `laion2b_s39b_b160k` |

The table documents the archived implementation. CIRR and FashionIQ normalize nonzero positive increments before averaging. All benchmarks normalize the resulting direction. For the sorted shortlist the implementation takes indices strictly between the samples nearest the two cluster boundaries, using `left + 1 : right` in Python.

The shortlist size follows the actual feature width of the loaded encoder, including ties at the cutoff. The archived feature matrices have 768 columns for L and 1,280 for G. The code uses the checkpoint output directly, without truncation. The images are padded to a target aspect ratio of 1.25, resized and center-cropped to 224 × 224.

The manuscript describes a 1,024-dimensional G embedding. The archived G gallery and the released OpenCLIP checkpoint both use 1,280 coordinates. The code retains all 1,280.

The first run reads all gallery images. Later runs reuse the `.npz` files under `.cache/sapgd/`. The cache records ordered image IDs and a preprocessing tag. Choose a new `--cache` directory if image contents change under the same IDs. Reduce `--batch-size` if image encoding exceeds device memory. The full gallery must still fit on the chosen device. Use `--device cpu` for CPU execution.

## Evaluation checklist

- **CIRCO test** has 800 queries. The output is one JSON object mapping query IDs to 50 ranked image IDs each. The 220-query validation split is separate.
- **CIRR test1** has 4,148 pairs. The full-gallery file contains 50 image IDs per pair. The subset file contains 3. The files have different `metric` fields and both use `version` equal to `rc2`.
- **FashionIQ validation** has 2,038 shirt, 2,017 dress and 1,961 toptee queries. For each cutoff, take the arithmetic mean of the three category recalls. Run `python -m sapgd.fashioniq outputs/L` after all three categories have finished to average before rounding. For a comparison with the main table, preserve the validation gallery order. The archived script used the full CPU distance sort. See [the exact hit counts and tied queries](../data/README.md#fashioniq-validation).

The package writes local files only. For hidden test labels, use the official links in the [evaluation table](../README.md#evaluation). Upload the prediction JSON files only. The caption JSONL files are inputs to retrieval.

## Code map

| Module | Responsibility |
|:--|:--|
| [check.py](../sapgd/check.py) | Validate split membership, caption coverage, gallery paths and rankings |
| [provenance.py](../sapgd/provenance.py) | Record split and input hashes, guard against mismatched restarts |
| [benchmarks.py](../sapgd/benchmarks.py) | Split readers and query alignment |
| [generate.py](../sapgd/generate.py) | Reference descriptions, progressive abstraction and editing |
| [convert.py](../sapgd/convert.py) | Legacy caption export |
| [encoders.py](../sapgd/encoders.py) | Image preprocessing, text pooling and embedding caches |
| [method.py](../sapgd/method.py) | Length weighting, positive increments, mining and geodesic denoising |
| [retrieve.py](../sapgd/retrieve.py) | Ranking, submission files and local FashionIQ metrics |
| [fashioniq.py](../sapgd/fashioniq.py) | Macro averages across all three categories |
