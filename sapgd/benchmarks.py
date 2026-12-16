"""Read the official query splits and enforce one ordered caption pyramid per query."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

DATASETS = ("circo", "cirr", "fashioniq")
CATEGORIES = ("dress", "shirt", "toptee")
LEVELS = ("full", "L-4", "L-3", "L-2", "L-1", "L-0")


@dataclass(frozen=True)
class Query:
    id: str
    reference: str
    edit: str
    group: tuple[str, ...] = ()
    target: str | None = None


@dataclass
class Benchmark:
    name: str
    images: dict[str, Path]
    queries: list[Query]
    category: str | None = None

    @property
    def tag(self) -> str:
        return f"{self.name}-{self.category}" if self.category else self.name

    def check(self) -> None:
        if not self.images or not self.queries:
            raise ValueError("Empty gallery or query split")
        ids = set()
        for q in self.queries:
            if q.id in ids:
                raise ValueError(f"Duplicate query {q.id}. Load the unmodified benchmark split.")
            ids.add(q.id)
            if q.reference not in self.images or (q.target and q.target not in self.images):
                raise ValueError(f"Missing reference or target for query {q.id}")
            if self.name == "cirr":
                members = set(q.group)
                if len(members - {q.reference}) < 3 or not members <= self.images.keys():
                    raise ValueError(f"Invalid CIRR group for query {q.id}")


def dataset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--root", type=Path, required=True, help="Benchmark root directory")
    parser.add_argument("--category", choices=CATEGORIES, help="Required for FashionIQ")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_benchmark(dataset: str, root: Path, category: str | None = None) -> Benchmark:
    """Keep the original split order. FashionIQ has no pair ID, so use its row index."""
    if (dataset == "fashioniq") != (category is not None):
        raise ValueError("Specify a category only for FashionIQ, where it is required")
    if dataset == "circo":
        coco = root / "COCO2017_unlabeled"
        gallery = read_json(coco / "annotations/image_info_unlabeled2017.json")["images"]
        images = {str(r["id"]): coco / "unlabeled2017" / r["file_name"] for r in gallery}
        queries = [
            Query(str(q["id"]), str(q["reference_img_id"]), q["relative_caption"])
            for q in read_json(root / "annotations/test.json")
        ]
    elif dataset == "cirr":
        split = read_json(root / "cirr/image_splits/split.rc2.test1.json")
        images = {k: root / v for k, v in split.items()}
        queries = [
            Query(str(q["pairid"]), q["reference"], q["caption"], tuple(q["img_set"]["members"]))
            for q in read_json(root / "cirr/captions/cap.rc2.test1.json")
        ]
    elif dataset == "fashioniq" and category in CATEGORIES:
        names = read_json(root / f"image_splits/split.{category}.val.json")
        images = {k: root / "images" / f"{k}.png" for k in names}
        rows = read_json(root / f"captions/cap.{category}.val.json")
        queries = [
            Query(str(i), r["candidate"], " and ".join(r["captions"]), target=r["target"])
            for i, r in enumerate(rows)
        ]
    else:
        raise ValueError(f"Unsupported benchmark or category: {dataset}, {category}")
    bench = Benchmark(dataset, images, queries, category)
    bench.check()
    return bench


def json_lines(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Expected one JSON object at line {line_no}")
                yield row


def validate_levels(row: dict, allow_empty: bool = False) -> None:
    """Both arrays run from the most detailed caption to the most abstract one."""
    if "noise_tables" in row:
        tables = row["noise_tables"]
        if (
            not isinstance(tables, list)
            or len(tables) != len(LEVELS)
            or any(
                t is not None
                and (not isinstance(t, list) or any(not isinstance(entry, dict) for entry in t))
                for t in tables
            )
        ):
            raise ValueError(f"Invalid edit records for query {row.get('id')}")
    for key in ("original", "edited"):
        captions = row.get(key)
        if not isinstance(captions, list) or len(captions) != len(LEVELS):
            raise ValueError(f"Expected six {key} strings for query {row.get('id')}")
        for level, text in zip(LEVELS, captions):
            if not isinstance(text, str) or (
                not text.strip() and not (allow_empty and key == "edited")
            ):
                raise ValueError(f"Invalid {key} caption for query {row.get('id')} at {level}")


def load_levels(
    path: Path, benchmark: Benchmark, *, allow_empty: bool = False, partial: bool = False
) -> dict[str, dict]:
    """Join by ID and verify the reference to catch stale or permuted caches."""
    expected = {q.id: q.reference for q in benchmark.queries}
    rows = {}
    for row in json_lines(path):
        qid = str(row["id"])
        if qid in rows:
            raise ValueError(f"Duplicate caption record {qid}")
        if qid not in expected or str(row["reference"]) != expected[qid]:
            raise ValueError(f"Caption cache does not match the split at query {qid}")
        validate_levels(row, allow_empty)
        rows[qid] = row
    if not partial and len(rows) != len(expected):
        raise ValueError(f"Missing {len(expected) - len(rows)} caption records")
    return rows
