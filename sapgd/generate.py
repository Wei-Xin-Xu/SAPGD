"""Describe reference images locally, then build and edit the six caption levels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmarks import (
    Benchmark,
    Query,
    dataset_arguments,
    json_lines,
    load_benchmark,
    load_levels,
    validate_levels,
)
from .provenance import bind_generation

PROMPTS = {
    "circo": "Write a detailed description. Don't describe something that isn't in the picture.",
    "cirr": (
        "Give a detailed English description of only the visible content. Include verifiable "
        "objects, precise colors, materials, relative positions, lighting, and actions. "
        "Avoid guesses. Return only the description."
    ),
    "fashioniq": (
        "Write a detailed description. Only describe what is in the picture. "
        "Do not guess or imagine unseen details. Use fewer than 75 words."
    ),
}

ABSTRACT = """Create five shorter English descriptions by successively deleting details.
Keep only facts in the supplied source. Use the previous level for each next step.
1. Remove brands, models, material names and finishes.
2. Remove colors, lighting and time-of-day cues.
3. Remove measurements, orientation angles, counts and other numeric qualifiers.
4. Drop secondary objects and peripheral details while preserving the subject.
5. Keep the subject class, key action or attribute and a brief setting if relevant.
Return a JSON object with a single key "levels" containing five strings in this order."""

EDIT = """Revise a reference caption to satisfy the modification. Keep unaffected details.
Identify conflicting spans. Replace a value, compose an additional attribute, blur an
overly specific concept, or concretize a vague one as needed. Check the resulting
description again for contradictions. Use only information from the two inputs.
Return one JSON object with "noise_table" (a list of span, action and reason records)
and "revised_caption" (a single English string)."""

# The example shows how an increasingly general description still identifies the subject.
EXAMPLE_SOURCE = "A red ceramic teapot sits beside two cups on a tray in a sunlit kitchen."
EXAMPLE_LEVELS = [
    "A red teapot sits beside two cups on a tray in a sunlit kitchen.",
    "A teapot sits beside two cups on a tray in a kitchen.",
    "A teapot sits beside cups on a tray in a kitchen.",
    "A teapot sits on a tray in a kitchen.",
    "A teapot sits in a kitchen.",
]


def generate_levels(query: Query, source: str, complete) -> dict:
    """Make one abstraction call followed by independent edits of all six descriptions."""
    abstract = complete(
        ABSTRACT, {"source": source}, ({"source": EXAMPLE_SOURCE}, {"levels": EXAMPLE_LEVELS})
    )
    levels = abstract.get("levels")
    if (
        not isinstance(levels, list)
        or len(levels) != 5
        or not all(isinstance(s, str) and s.strip() for s in levels)
    ):
        raise ValueError(f"The language model returned malformed levels for {query.id}")
    original = [source, *levels]
    edited = []
    tables = []
    example = (
        {"caption": EXAMPLE_SOURCE, "modification": "make the teapot blue"},
        {
            "noise_table": [
                {"span": "red", "action": "Replace", "reason": "The requested color is blue."}
            ],
            "revised_caption": EXAMPLE_SOURCE.replace("red", "blue"),
        },
    )
    for caption in original:
        result = complete(EDIT, {"caption": caption, "modification": query.edit}, example)
        edited.append(result["revised_caption"])
        tables.append(result.get("noise_table"))
    item = {"id": query.id, "reference": query.reference, "original": original, "edited": edited}
    if any(t is not None for t in tables):
        item["noise_tables"] = tables
    validate_levels(item)
    return item


def read_descriptions(path: Path, bench: Benchmark) -> dict[str, str]:
    """A single reference description can serve several different modification queries."""
    descriptions = {}
    for r in json_lines(path):
        ref = str(r["reference"])
        caption = r["caption"]
        if (
            ref not in bench.images
            or ref in descriptions
            or not isinstance(caption, str)
            or not caption.strip()
        ):
            raise ValueError(f"Invalid or duplicate description for {ref}")
        descriptions[ref] = caption
    return descriptions


def append(path: Path, record: dict):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def describe(bench: Benchmark, path: Path, device: str, limit: int | None):
    import torch
    from lavis.models import load_model_and_preprocess
    from PIL import Image

    bind_generation(path, bench, "describe", "blip2_vicuna_instruct/vicuna7b")
    done = read_descriptions(path, bench) if path.exists() else {}
    refs = dict.fromkeys(q.reference for q in bench.queries if q.reference not in done)
    pending = list(refs)[:limit]
    if not pending:
        return
    model, processors, _ = load_model_and_preprocess(
        name="blip2_vicuna_instruct",
        model_type="vicuna7b",
        is_eval=True,
        device=torch.device(device),
    )
    low, high = (20, 200) if bench.name == "fashioniq" else (40, 180)
    with torch.inference_mode():
        for i, ref in enumerate(pending, 1):
            with Image.open(bench.images[ref]) as image:
                pixels = processors["eval"](image.convert("RGB")).unsqueeze(0).to(device)
            text = model.generate(
                {"image": pixels, "prompt": PROMPTS[bench.name]},
                min_length=low,
                max_length=high,
                num_beams=5,
                num_captions=1,
            )[0]
            if not text.strip():
                raise ValueError(f"Empty image description for {ref}")
            append(path, {"reference": ref, "caption": text})
            print(f"Described {i}/{len(pending)} references", flush=True)


def edit(bench: Benchmark, source: Path, output: Path, model: str, limit: int | None):
    from openai import OpenAI

    descriptions = read_descriptions(source, bench)
    bind_generation(output, bench, "edit", model)
    done = load_levels(output, bench, partial=True) if output.exists() else {}
    for row in done.values():
        if row["original"][0] != descriptions.get(row["reference"]):
            raise ValueError("A reference description changed. Choose a new --output.")
    pending = [q for q in bench.queries if q.id not in done][:limit]
    if not pending:
        return
    if any(q.reference not in descriptions for q in pending):
        raise ValueError(
            "Missing reference descriptions. Finish the describe step or reduce --limit."
        )
    client = OpenAI(timeout=60, max_retries=3)

    def complete(instructions, payload, example):
        response = client.chat.completions.create(
            model=model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": json.dumps(example[0])},
                {"role": "assistant", "content": json.dumps(example[1])},
                {"role": "user", "content": json.dumps(payload)},
            ],
        )
        return json.loads(response.choices[0].message.content)

    for i, q in enumerate(pending, 1):
        append(output, generate_levels(q, descriptions[q.reference], complete))
        print(f"Edited {i}/{len(pending)} queries", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    local = commands.add_parser(
        "describe", help="Describe reference images with local InstructBLIP"
    )
    api = commands.add_parser("edit", help="Send caption and edit text to the model API (billable)")
    for sub in (local, api):
        dataset_arguments(sub)
        sub.add_argument("--output", type=Path, required=True, help="Resumable JSONL output")
        sub.add_argument("--limit", type=int, help="Maximum number of new records to write")
    local.add_argument("--device", default="cuda")
    api.add_argument("--descriptions", type=Path, required=True)
    api.add_argument("--model", default="gpt-4o")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    bench = load_benchmark(args.dataset, args.root, args.category)
    if args.stage == "describe":
        describe(bench, args.output, args.device, args.limit)
    else:
        edit(bench, args.descriptions, args.output, args.model, args.limit)


if __name__ == "__main__":
    main()
