# SAPGD data

## Submission files

The [`predictions/`](predictions/) directory contains the JSON files for the CIRCO and CIRR evaluation servers.

| Benchmark | ViT-L/14 | ViT-G/14 |
|:--|:--|:--|
| CIRCO test | [`circo-vit-l-14.json`](predictions/circo-vit-l-14.json) | [`circo-vit-g-14.json`](predictions/circo-vit-g-14.json) |
| CIRR test1 · Full gallery | [`cirr-vit-l-14-recall.json`](predictions/cirr-vit-l-14-recall.json) | [`cirr-vit-g-14-recall.json`](predictions/cirr-vit-g-14-recall.json) |
| CIRR test1 · Subset | [`cirr-vit-l-14-recall_subset.json`](predictions/cirr-vit-l-14-recall_subset.json) | [`cirr-vit-g-14-recall_subset.json`](predictions/cirr-vit-g-14-recall_subset.json) |

Submit the two CIRR JSON files separately. The [combined CIRR ViT-G/14 JSONL](predictions/cirr-vit-g-14.jsonl) contains both rankings per query for local analysis.

## Caption pyramids

The JSONL files in [`captions/`](captions/) contain one query per line. The `original` array holds the six original captions. The `edited` array holds the corresponding revisions in the same order, from `full` through `L-4`, `L-3`, `L-2`, `L-1` and `L-0`. Available edit annotations are in `noise_tables`.

| Dataset | Original and edited captions |
|:--|:--|
| CIRCO test | [`circo-test.jsonl`](captions/circo-test.jsonl) |
| CIRR test1 | [`cirr-test1.jsonl`](captions/cirr-test1.jsonl) |
| FashionIQ shirt | [`fashioniq-shirt-val.jsonl`](captions/fashioniq-shirt-val.jsonl) |
| FashionIQ dress | [`fashioniq-dress-val.jsonl`](captions/fashioniq-dress-val.jsonl) |
| FashionIQ toptee | [`fashioniq-toptee-val.jsonl`](captions/fashioniq-toptee-val.jsonl) |

[Caption format](../docs/reproduction.md#caption-format) · [Run retrieval](../README.md#run-retrieval)
