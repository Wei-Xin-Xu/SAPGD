"""Check a benchmark split, optional caption file and rankings before running models."""

from __future__ import annotations

import argparse
from pathlib import Path

from .benchmarks import Benchmark, dataset_arguments, load_benchmark, load_levels, read_json


def check_predictions(bench: Benchmark, path: Path) -> None:
    rows = read_json(path)
    if not isinstance(rows, dict):
        raise ValueError("Expected a single JSON object")
    width = 50
    if bench.name == "cirr":
        metric = rows.pop("metric", None)
        if rows.pop("version", None) != "rc2" or metric not in {"recall", "recall_subset"}:
            raise ValueError("Expected CIRR rc2 recall or recall_subset")
        if metric == "recall_subset":
            width = 3
    if rows.keys() != {q.id for q in bench.queries}:
        raise ValueError("Prediction IDs do not match the split")
    for q in bench.queries:
        ids = rows[q.id]
        if (
            not isinstance(ids, list)
            or len(ids) != width
            or any(not isinstance(i, str) or i not in bench.images for i in ids)
            or len(set(ids)) != width
            or q.reference in ids
            or (width == 3 and not set(ids).issubset(q.group))
        ):
            raise ValueError(f"Invalid ranking for query {q.id} in {path.name}")
    print(f"{path.name}: {len(rows)} queries x {width} valid predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_arguments(parser)
    parser.add_argument("--captions", type=Path)
    parser.add_argument("--predictions", type=Path, nargs="+", help="Ranking JSON files")
    parser.add_argument("--allow-empty-edits", action="store_true")
    parser.add_argument("--images", action="store_true", help="Check that all gallery files exist")
    args = parser.parse_args()
    bench = load_benchmark(args.dataset, args.root, args.category)
    print(f"{bench.tag}: {len(bench.queries)} queries, {len(bench.images)} images")
    if args.captions:
        rows = load_levels(args.captions, bench, allow_empty=args.allow_empty_edits)
        blanks = sum(not t.strip() for row in rows.values() for t in row["edited"])
        print(f"{len(rows)} aligned six-level records, {blanks} blank edits")
    for path in args.predictions or []:
        check_predictions(bench, path)
    if args.images:
        missing = [p for p in bench.images.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing images, starting with {missing[0]}")
        print("All gallery files present")


if __name__ == "__main__":
    main()
