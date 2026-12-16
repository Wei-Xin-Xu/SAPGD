"""Keep run metadata separate from caption records and official prediction files."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from .benchmarks import Benchmark, read_json


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def split_digest(bench: Benchmark) -> str:
    """Bind query edits, IDs, targets, groups and gallery order without saving paths."""
    payload = [bench.tag, [asdict(q) for q in bench.queries], list(bench.images)]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def bind_run(path: Path, metadata: dict, outputs: list[Path]) -> None:
    """Allow a matching restart and prevent accidental mixing of different runs."""
    if path.exists():
        if read_json(path) != metadata:
            raise ValueError(f"Inputs or settings changed for {path.name}. Choose a new --output.")
        return
    if any(p.exists() and p.stat().st_size for p in outputs):
        raise ValueError("Existing output has no provenance. Choose a new --output.")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)
        stream.write("\n")


def bind_generation(path: Path, bench: Benchmark, stage: str, model: str) -> None:
    bind_run(
        path.with_name(path.name + ".run.json"),
        {
            "stage": stage,
            "model": model,
            "split_sha256": split_digest(bench),
            "generator_sha256": checksum(Path(__file__).with_name("generate.py")),
        },
        [path],
    )
