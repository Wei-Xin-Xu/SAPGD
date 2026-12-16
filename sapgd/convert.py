"""Convert enriched benchmark annotations to the compact six-level JSONL schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmarks import (
    LEVELS,
    Benchmark,
    dataset_arguments,
    load_benchmark,
    read_json,
    validate_levels,
)


def convert(
    rows: list[dict], bench: Benchmark, *, keep_last: bool = False, allow_empty: bool = False
):
    """Check annotation identities against a clean split before dropping extra fields."""
    records = {}
    for i, r in enumerate(rows):
        if bench.name == "circo":
            qid, ref, edit = str(r["id"]), str(r["reference_img_id"]), r["relative_caption"]
        elif bench.name == "cirr":
            qid, ref, edit = str(r["pairid"]), r["reference"], r["caption"]
        else:
            qid, ref, edit = str(i), r["candidate"], " and ".join(r["captions"])
        if qid in records and not keep_last:
            raise ValueError(f"Duplicate query {qid}. Resolve the duplicate annotations first.")
        records[qid] = (ref, edit, r)
    if set(records) != {q.id for q in bench.queries}:
        raise ValueError("Query IDs do not match the official split")
    result = []
    for q in bench.queries:
        ref, edit, r = records[q.id]
        if (
            (ref, edit) != (q.reference, q.edit)
            or (q.target and q.target != r["target"])
            or (q.group and set(q.group) != set(r["img_set"]["members"]))
        ):
            raise ValueError(f"Annotation identity mismatch for query {q.id}")
        item = {
            "id": q.id,
            "reference": ref,
            "original": [r["blip2_caption_InstructBLIP"], *r["gpt4o_5levels"]],
            "edited": [r["noise_fix"][key].get("revised_caption", "") for key in LEVELS],
        }
        validate_levels(item, allow_empty)
        result.append(item)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_arguments(parser)
    parser.add_argument("--input", type=Path, required=True, help="Enriched annotation JSON array")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--keep-last", action="store_true", help="Keep the final row per repeated ID"
    )
    parser.add_argument(
        "--allow-empty-edits", action="store_true", help="Preserve missing edits as empty strings"
    )
    args = parser.parse_args()
    bench = load_benchmark(args.dataset, args.root, args.category)
    rows = read_json(args.input)
    items = convert(rows, bench, keep_last=args.keep_last, allow_empty=args.allow_empty_edits)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    missing = sum(not s.strip() for r in items for s in r["edited"])
    print(
        f"Exported {len(items)} queries. Collapsed {len(rows) - len(items)} duplicates. Empty edits: {missing}."
    )


if __name__ == "__main__":
    main()
