# SAPGD evaluation files

[Run retrieval](../README.md#run-retrieval) · [Caption schema](../docs/reproduction.md#caption-format) · [Official scores](scores.json) · [SHA-256](SHA256SUMS)

The prediction files below were submitted to the official test servers. Each score matches the corresponding main-table entry at the reported precision. An **archived** file preserves the historical rankings byte for byte. A **recomputed** file was produced from the saved captions and gallery features during release verification. All scores are percentages.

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

Use the [CIRR evaluator](https://cirr.zheyuanliu.me/evaluate) twice per backbone. The full ranking contains 50 images for each of 4,148 queries. The subset ranking contains three group members per query. Keep the `rc2` header and the appropriate `metric` in both files. The table preserves the server's three decimal places. For comparison with the manuscript, round the displayed values to two places using decimal half-up rounding.

## Caption pyramids

Each UTF-8 JSONL record contains a query ID, a reference image ID, six original captions and their six edited counterparts. The order is `full`, `L-4`, `L-3`, `L-2`, `L-1`, `L-0`. The parallel `noise_tables` field preserves the available edit spans, reasons and actions. A null table indicates that the archive contains no edit log at that level. Retrieval uses the text arrays. The text inputs are shared across backbones.

| File | Queries | Saved edits with span annotations | Blank edited captions |
|:--|--:|--:|--:|
| [CIRCO test](captions/circo-test.jsonl) | 800 | 8,580 | 1 |
| [CIRR test1](captions/cirr-test1.jsonl) | 4,148 | 63,249 | 24 |

### How the inputs were checked

- **CIRCO** · Re-encoding the six original and six edited captions with ViT-L/14 and using the archived gallery reproduced the first result for all 800 queries. Of 40,000 ranked positions, 39,970 matched the archived file. The [official evaluator](https://circo.micc.unifi.it/evaluation) returned the same four mAP values for the newly computed rankings.
- **CIRR** · The source array had 4,655 rows. The historical loader kept the last occurrence of each pair ID. The resulting 4,148 queries were checked against the official references, edit instructions and groups. With ViT-L/14, 207,175 of 207,400 full-gallery positions matched the archived file. The separate subset pass reproduced all three reported scores.
- **Missing edits** · For the two test splits, use `--allow-empty-edits` to encode historical blanks as empty strings. No replacement captions were generated.

These comparisons use the saved gallery features and newly encoded text. They do not establish byte-for-byte reproducibility from fresh caption generation. The ranking files are in the JSON format accepted by the servers. The caption files are retrieval inputs.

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
