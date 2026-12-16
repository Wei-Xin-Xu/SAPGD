"""Check released inputs and official scores without downloading images or weights."""

import hashlib
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from sapgd.benchmarks import json_lines, read_json, validate_levels
from sapgd.retrieve import save_cirr_jsonl

DATA = Path(__file__).resolve().parents[1] / "data"
EXPECTED = {
    "circo-vit-l-14.json": ["26.46", "27.97", "30.51", "31.51"],
    "circo-vit-g-14.json": ["35.77", "37.13", "39.74", "40.86"],
    "cirr-vit-g-14-recall.json": ["41.18", "70.46", "81.11", "94.89"],
    "cirr-vit-g-14-recall_subset.json": ["75.78", "90.48", "96.17"],
    "cirr-vit-l-14-recall.json": ["30.07", "61.06", "73.06", "91.21"],
    "cirr-vit-l-14-recall_subset.json": ["67.08", "84.96", "93.37"],
}
CAPTIONS = {
    "circo-test": (800, 1, 8580),
    "cirr-test1": (4148, 24, 63249),
    "fashioniq-dress-val": (2017, 0, 0),
    "fashioniq-shirt-val": (2038, 0, 24276),
    "fashioniq-toptee-val": (1961, 0, 23538),
}


def test_release_checksums():
    expected = {f"predictions/{name}" for name in EXPECTED}
    expected.add("predictions/cirr-vit-g-14.jsonl")
    expected.add("fashioniq-validation.json")
    expected.update(f"captions/{name}.jsonl" for name in CAPTIONS)
    for line in (DATA / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, path = line.split()
        expected.remove(path)
        assert hashlib.sha256((DATA / path).read_bytes()).hexdigest() == digest
    assert not expected


def test_release_inputs_and_scores():
    """Check the recorded server responses and the files associated with them."""
    scores = read_json(DATA / "scores.json")
    assert scores.keys() == EXPECTED.keys()
    references = {}
    for name, counts in CAPTIONS.items():
        refs = {}
        empty = edits = 0
        for row in json_lines(DATA / "captions" / f"{name}.jsonl"):
            assert set(row) == {"id", "reference", "original", "edited", "noise_tables"}
            assert row["id"].isdigit() and row["id"] not in refs
            assert re.fullmatch(r"[A-Za-z0-9-]+", row["reference"])
            refs[row["id"]] = row["reference"]
            validate_levels(row, allow_empty=bool(counts[1]))
            empty += sum(not s.strip() for s in row["edited"])
            assert len(row["noise_tables"]) == 6
            if name == "fashioniq-dress-val":
                assert row["noise_tables"] == [None] * 6
            for table in row["noise_tables"]:
                for entry in table or []:
                    assert set(entry) <= {"span", "action", "reason"}
                    edits += 1
        assert (len(refs), empty, edits) == counts
        references[name] = refs

    for filename, expected_scores in EXPECTED.items():
        rows = read_json(DATA / "predictions" / filename)
        subset = filename.endswith("_subset.json")
        if filename.startswith("cirr"):
            assert rows.pop("metric") == ("recall_subset" if subset else "recall")
            assert rows.pop("version") == "rc2"
            refs = references["cirr-test1"]
            pattern = r"test1-\d+-\d+-img[01]"
            metrics = (
                ("Rsubset@1", "Rsubset@2", "Rsubset@3")
                if subset
                else ("R@1", "R@5", "R@10", "R@50")
            )
        else:
            refs = references["circo-test"]
            pattern = r"\d+"
            metrics = ("mAP@5", "mAP@10", "mAP@25", "mAP@50")
        assert rows.keys() == refs.keys()
        for query, ids in rows.items():
            assert len(set(ids)) == len(ids) == (3 if subset else 50)
            assert all(re.fullmatch(pattern, image) for image in ids)
            assert refs[query] not in ids
        reported = [
            str(Decimal(scores[filename][k]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            for k in metrics
        ]
        assert reported == expected_scores


def test_cirr_combined_rankings(tmp_path):
    """The analysis file must be a lossless join of the two server inputs."""
    directory = DATA / "predictions"
    full = read_json(directory / "cirr-vit-g-14-recall.json")
    subset = read_json(directory / "cirr-vit-g-14-recall_subset.json")
    captions = {row["id"] for row in json_lines(DATA / "captions/cirr-test1.jsonl")}
    for row in json_lines(directory / "cirr-vit-g-14.jsonl"):
        query = row["id"]
        captions.remove(query)
        assert row == {"id": query, "recall": full[query], "recall_subset": subset[query]}
    assert not captions
    for rankings in (full, subset):
        rankings.pop("metric")
        rankings.pop("version")
    path = tmp_path / "cirr-rankings.jsonl"
    save_cirr_jsonl(path, full, subset)
    assert path.read_bytes() == (directory / "cirr-vit-g-14.jsonl").read_bytes()


def test_fashioniq_caption_hits():
    """Check raw hit counts against Table II before and after macro averaging."""
    counts = read_json(DATA / "fashioniq-validation.json")
    expected = {
        "L": [(34.20, 52.01), (25.63, 47.15), (33.10, 53.75), (30.98, 50.97)],
        "G": [(47.35, 65.80), (43.33, 65.00), (52.63, 72.77), (47.77, 67.86)],
    }
    assert set(counts) == {"shirt", "dress", "toptee"}
    for model, paper in expected.items():
        values = []
        for category in ("shirt", "dress", "toptee"):
            item = counts[category]
            tag = f"fashioniq-{category}-val"
            assert item["captions"] == f"{tag}.jsonl"
            caption = DATA / "captions" / item["captions"]
            assert hashlib.sha256(caption.read_bytes()).hexdigest() == item["sha256"]
            n = item["queries"]
            assert n == CAPTIONS[tag][0]
            values.append(tuple(100 * item[model][f"hits@{k}"] / n for k in (10, 50)))
        values.append(tuple(sum(group) / 3 for group in zip(*values)))
        assert [tuple(round(v, 2) for v in pair) for pair in values] == paper
