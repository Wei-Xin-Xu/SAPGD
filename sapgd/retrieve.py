"""Run SAPGD on cached caption pyramids and write benchmark-specific results."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .benchmarks import Benchmark, dataset_arguments, load_benchmark, load_levels
from .encoders import BACKBONES, encode_text, gallery_vectors, load_clip
from .method import SETTINGS, compose, rank, refine, word_count
from .provenance import bind_run, checksum, split_digest


def fashioniq_order(
    queries: torch.Tensor, gallery: torch.Tensor, references: list[int]
) -> torch.Tensor:
    """Preserve the validation script's CPU distance sort, including tied scores."""
    cfg = SETTINGS["fashioniq"]
    if len(queries) != len(references):
        raise ValueError("Each query needs a reference index")
    gallery = gallery.float().cpu()
    queries = F.normalize(queries.float(), dim=-1).cpu()
    refined = torch.stack([refine(q, gallery, ref, cfg) for q, ref in zip(queries, references)])
    similarity = refined @ gallery.T
    similarity[torch.arange(len(references)), references] = -1.0
    # Different gallery IDs can have identical vectors. Partial selection can
    # change which of those IDs appears at rank 10 in the dress split.
    return torch.argsort(1 - similarity, dim=-1)[:, :50]


@torch.inference_mode()
def retrieve(
    bench: Benchmark,
    levels: dict[str, dict],
    gallery: torch.Tensor,
    text_encoder,
    *,
    shared_subset_query: bool = False,
) -> tuple[dict, dict]:
    """Return top-50 rankings and, for CIRR, a separate top-three group ranking."""
    cfg = SETTINGS[bench.name]
    names = list(bench.images)
    positions = {k: i for i, k in enumerate(names)}
    if len(names) != len(gallery) or len(names) < 51:
        raise ValueError("Expected one vector per gallery item and at least 51 images")
    full, subset = {}, {}
    fashion_queries, references = [], []
    for i, q in enumerate(bench.queries, start=1):
        record = levels[q.id]
        text = text_encoder(record["original"] + record["edited"])
        original, edited = text.split(6)
        lengths = torch.tensor([word_count(s) for s in record["edited"]], device=text.device)
        ref = positions[q.reference]
        args = (gallery[ref], original, edited, lengths, cfg)
        query = compose(*args)
        if bench.name == "fashioniq":
            fashion_queries.append(query)
            references.append(ref)
        else:
            scores = rank(query, gallery, ref, cfg)
            ids = scores.topk(50).indices.tolist()
            full[q.id] = [names[j] for j in ids]

        if bench.name == "cirr":
            # Mine over the full gallery for both passes, then restrict the second ranking.
            if not shared_subset_query:
                no_ref = compose(*args, include_reference=False)
                scores = rank(no_ref, gallery, ref, cfg)
            members = [positions[name] for name in q.group if name != q.reference]
            best = scores[members].topk(3).indices.tolist()
            subset[q.id] = [names[members[j]] for j in best]
        if i % 100 == 0:
            stage = "Composed" if fashion_queries else "Ranked"
            print(f"{stage} {i} / {len(bench.queries)} queries", flush=True)
    if fashion_queries:
        indices = fashioniq_order(torch.stack(fashion_queries), gallery, references)
        for q, ids in zip(bench.queries, indices.tolist()):
            full[q.id] = [names[j] for j in ids]
    return full, subset


def save_json(path: Path, obj: dict) -> None:
    """Write atomically so that an interrupted run leaves no partial submission."""
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"Wrote {path}")


def save_cirr_jsonl(path: Path, full: dict, subset: dict) -> None:
    """Join the two CIRR passes by pair ID for local analysis."""
    if full.keys() != subset.keys():
        raise ValueError("CIRR ranking IDs do not match")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for key in sorted(full, key=int):
            row = {"id": key, "recall": full[key], "recall_subset": subset[key]}
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    tmp.replace(path)
    print(f"Wrote {path}")


def save_results(bench: Benchmark, full: dict, subset: dict, output: Path) -> None:
    if set(full) != {q.id for q in bench.queries}:
        raise ValueError("Incomplete rankings")
    if bench.name == "cirr":
        if set(full) != set(subset):
            raise ValueError("Missing CIRR subset predictions")
        for metric, predictions in [("recall", full), ("recall_subset", subset)]:
            save_json(
                output / f"cirr-{metric}.json", {"version": "rc2", "metric": metric, **predictions}
            )
        save_cirr_jsonl(output / "cirr-rankings.jsonl", full, subset)
    elif bench.name == "circo":
        save_json(output / "circo-test.json", full)
    else:
        scores = {
            f"R@{k}": 100.0 * sum(q.target in full[q.id][:k] for q in bench.queries) / len(full)
            for k in (10, 50)
        }
        save_json(output / f"{bench.tag}-rankings.json", full)
        save_json(output / f"{bench.tag}-metrics.json", scores)
        print("  ".join(f"{name} = {value:.2f}%" for name, value in scores.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_arguments(parser)
    parser.add_argument("--captions", type=Path, required=True, help="Aligned six-level JSONL file")
    parser.add_argument("--backbone", choices=BACKBONES, default="L")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cache", type=Path, default=Path(".cache/sapgd"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=32, help="Image encoding batch size")
    parser.add_argument(
        "--allow-empty-edits",
        action="store_true",
        help="Encode blank historical edits as empty strings",
    )
    parser.add_argument(
        "--shared-subset-query",
        action="store_true",
        help="CIRR ablation using the full-gallery query for the subset",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.shared_subset_query and args.dataset != "cirr":
        parser.error("--shared-subset-query applies only to CIRR")
    bench = load_benchmark(args.dataset, args.root, args.category)
    records = load_levels(args.captions, bench, allow_empty=args.allow_empty_edits)
    target = args.output / args.backbone
    if args.shared_subset_query:
        target = target / "shared-query"
    metadata = {
        "dataset": bench.tag,
        "split_sha256": split_digest(bench),
        "captions_sha256": checksum(args.captions),
        "backbone": args.backbone,
        "encoder": list(BACKBONES[args.backbone]),
        "settings": asdict(SETTINGS[bench.name]),
        "shared_subset_query": args.shared_subset_query,
    }
    bind_run(
        target / f"{bench.tag}-run.json",
        metadata,
        [p for p in target.glob(f"{bench.tag}-*") if p.suffix in {".json", ".jsonl"}],
    )
    model, tokenizer = load_clip(args.backbone, args.device)
    gallery = gallery_vectors(bench, model, args.backbone, args.device, args.cache, args.batch_size)

    def encoder(captions):
        return encode_text(model, tokenizer, captions, args.device)

    full, subset = retrieve(
        bench, records, gallery, encoder, shared_subset_query=args.shared_subset_query
    )
    save_results(bench, full, subset, target)


if __name__ == "__main__":
    main()
