# SAPGD evaluation files

[Run retrieval](../README.md#run-retrieval) · [Caption schema](../docs/reproduction.md#caption-format) · [Official scores](scores.json) · [SHA-256](SHA256SUMS)

The six JSON files listed in the CIRCO and CIRR tables were submitted to the official test servers. Each score matches the corresponding main-table entry at the reported precision. An **archived** file preserves the historical rankings byte for byte. A **recomputed** file was produced from the saved captions and gallery features during release verification. All scores are percentages.

## CIRCO test

| File | Origin | mAP@5 | mAP@10 | mAP@25 | mAP@50 |
|:--|:--|--:|--:|--:|--:|
| [ViT-L/14](predictions/circo-vit-l-14.json) | Archived | 26.46 | 27.97 | 30.51 | 31.51 |
| [ViT-G/14](predictions/circo-vit-g-14.json) | Archived | 35.77 | 37.13 | 39.74 | 40.86 |

Each JSON object maps 800 query IDs to 50 ranked image IDs. To recheck a file, upload it to the [CIRCO evaluator](https://circo.micc.unifi.it/evaluation) and read the four mAP values from the response.

## CIRR test1

| File | Origin | Metric | Official values |
|:--|:--|:--|:--|
| [ViT-L/14 full](predictions/cirr-vit-l-14-recall.json) | Archived | R@1, 5, 10, 50 | 30.072 / 61.060 / 73.060 / 91.205 |
| [ViT-L/14 subset](predictions/cirr-vit-l-14-recall_subset.json) | Recomputed | Subset R@1, 2, 3 | 67.084 / 84.964 / 93.373 |
| [ViT-G/14 full](predictions/cirr-vit-g-14-recall.json) | Recomputed | R@1, 5, 10, 50 | 41.181 / 70.458 / 81.108 / 94.892 |
| [ViT-G/14 subset](predictions/cirr-vit-g-14-recall_subset.json) | Recomputed | Subset R@1, 2, 3 | 75.783 / 90.482 / 96.169 |

Use the [CIRR evaluator](https://cirr.zheyuanliu.me/evaluate) twice per backbone. The full ranking contains 50 images for each of 4,148 queries. The subset ranking contains three group members per query. Keep the `rc2` header and the appropriate `metric` in both files. The table preserves the server's three decimal places. For comparison with the manuscript, round the displayed values to two places using decimal half-up rounding.

For local analysis, the [combined ViT-G/14 JSONL](predictions/cirr-vit-g-14.jsonl) joins both rankings by query. Each line contains `id`, `recall` (50 image IDs) and `recall_subset` (three IDs). Match `id` to the [caption JSONL](captions/cirr-test1.jsonl) to inspect the original and edited text for that query. Submit only the two JSON files to the server.

## Caption pyramids

Each UTF-8 JSONL record contains a query ID, a reference image ID, six original captions and their six edited counterparts. The order is `full`, `L-4`, `L-3`, `L-2`, `L-1`, `L-0`. The parallel `noise_tables` field preserves the available edit spans, reasons and actions. A null table indicates that the archive contains no edit log at that level. Retrieval uses the text arrays. The text inputs are shared across backbones.

| File | Queries | Saved edits with span annotations | Blank edited captions |
|:--|--:|--:|--:|
| [CIRCO test](captions/circo-test.jsonl) | 800 | 8,580 | 1 |
| [CIRR test1](captions/cirr-test1.jsonl) | 4,148 | 63,249 | 24 |
| [FashionIQ shirt](captions/fashioniq-shirt-val.jsonl) | 2,038 | 24,276 | 0 |
| [FashionIQ dress](captions/fashioniq-dress-val.jsonl) | 2,017 | 0 | 0 |
| [FashionIQ toptee](captions/fashioniq-toptee-val.jsonl) | 1,961 | 23,538 | 0 |

The dress archive contains all six original descriptions and six revisions per query. It has no separate span annotations, so its six `noise_tables` entries are null. The caption text is unchanged.

### How the inputs were checked

- **CIRCO** · Re-encoding the six original and six edited captions with ViT-L/14 and using the archived gallery reproduced the first result for all 800 queries. Of 40,000 ranked positions, 39,970 matched the archived file. The [official evaluator](https://circo.micc.unifi.it/evaluation) returned the same four mAP values for the newly computed ViT-L/14 rankings. With ViT-G/14, all 800 first results and 39,959 of 40,000 positions matched. The four ViT-G/14 scores above are for the archived submission. The recomputed ViT-G/14 ranking was compared locally only.
- **CIRR** · The source array had 4,655 rows. The historical loader kept the last occurrence of each pair ID. The resulting 4,148 queries were checked against the official references, edit instructions and groups. With ViT-L/14, 207,175 of 207,400 full-gallery positions matched the archived file. A second full-gallery submission of the recomputed file reproduced all five server scores at three decimal places. The separate subset pass reproduced all three reported scores. The ViT-G/14 files are the exact outputs of the two new passes. Their seven main-table scores were verified on the server.
- **Missing edits** · For the two test splits, use `--allow-empty-edits` to encode historical blanks as empty strings. No replacement captions were generated.

These comparisons use the saved gallery features and newly encoded text. They do not establish byte-for-byte reproducibility from fresh caption generation. The caption files are retrieval inputs.

## FashionIQ validation

We re-encoded the original and edited captions from the three files above with both backbones and ranked the saved galleries. Each category and both macro averages match Table II at two decimal places. The [validation counts](fashioniq-validation.json) include a SHA-256 digest for each input.

| Backbone | Category | Hits at 10 | R@10 (%) | Hits at 50 | R@50 (%) |
|:--|:--|--:|--:|--:|--:|
| ViT-L/14 | shirt | 697 / 2,038 | 34.20 | 1,060 / 2,038 | 52.01 |
| ViT-L/14 | dress | 517 / 2,017 | 25.63 | 951 / 2,017 | 47.15 |
| ViT-L/14 | toptee | 649 / 1,961 | 33.10 | 1,054 / 1,961 | 53.75 |
| ViT-G/14 | shirt | 965 / 2,038 | 47.35 | 1,341 / 2,038 | 65.80 |
| ViT-G/14 | dress | 874 / 2,017 | 43.33 | 1,311 / 2,017 | 65.00 |
| ViT-G/14 | toptee | 1,032 / 1,961 | 52.63 | 1,427 / 1,961 | 72.77 |

The archived evaluation script sorts the full CPU distance matrix with `torch.argsort(1 - similarity, dim=-1)`. Different gallery IDs can have identical embeddings. In the dress split, ties span rank 10 for query 1980 with L and for queries 311, 1077 and 1980 with G. The verification used GNU libstdc++ 11 `std::sort` on the recomputed distances, consistent with the [PyTorch 2.1 CPU sort implementation](https://github.com/pytorch/pytorch/blob/v2.1.0/aten/src/ATen/native/cpu/SortingKernel.cpp). The original gallery order is essential. The default [argsort](https://docs.pytorch.org/docs/stable/generated/torch.argsort.html) may order ties differently across platforms.

## Local checks

Run the following from the repository root. The tests compare file digests, validate IDs and records, and check the rounding of the saved server responses. The commands do not submit files or contact the evaluators.

```bash
python -m pytest -q tests/test_release.py
```

With the official query and gallery annotations in place, also check membership, reference exclusion and the subset constraints.

```bash
python -m sapgd.check --dataset circo --root data/CIRCO \
  --captions data/captions/circo-test.jsonl --allow-empty-edits \
  --predictions data/predictions/circo-*.json
python -m sapgd.check --dataset cirr --root data/CIRR \
  --captions data/captions/cirr-test1.jsonl --allow-empty-edits \
  --predictions data/predictions/cirr-*.json
```

The [MIT license](../LICENSE) covers the original code. Follow the applicable dataset and model terms when using these files.
