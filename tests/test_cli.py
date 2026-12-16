"""Exercise the public entry points without downloading model weights."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sapgd import retrieve
from sapgd.benchmarks import CATEGORIES
from sapgd.fashioniq import macro_average


def test_retrieval_cli_with_cached_gallery(tmp_path, monkeypatch):
    names = [str(i) for i in range(60)]
    (tmp_path / "captions").mkdir()
    (tmp_path / "image_splits").mkdir()
    (tmp_path / "captions/cap.dress.val.json").write_text(
        json.dumps([{"candidate": "0", "target": "2", "captions": ["a different color", "blue"]}])
    )
    (tmp_path / "image_splits/split.dress.val.json").write_text(json.dumps(names))
    source = tmp_path / "levels.jsonl"
    source.write_text(
        json.dumps({"id": "0", "reference": "0", "original": ["red"] * 6, "edited": ["blue"] * 6})
    )
    tag = "fashioniq-dress-L-pad125-224-v1"
    np.savez(tmp_path / f"{tag}.npz", names=names, config=tag, vectors=np.eye(60, dtype="float32"))

    class SyntheticTokenizer:
        def encode(self, text):
            return [text]

        def __call__(self, texts, context_length):
            return torch.tensor([2 if t == "blue" else 0 for t in texts])

    model = SimpleNamespace(encode_text=lambda t: torch.eye(60)[t])
    monkeypatch.setattr(retrieve, "load_clip", lambda *args: (model, SyntheticTokenizer()))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "retrieve",
            "--dataset",
            "fashioniq",
            "--category",
            "dress",
            "--captions",
            str(source),
            "--root",
            str(tmp_path),
            "--cache",
            str(tmp_path),
            "--output",
            str(tmp_path),
            "--device",
            "cpu",
        ],
    )
    retrieve.main()
    result = json.loads((tmp_path / "L/fashioniq-dress-rankings.json").read_text())
    assert result["0"][0] == "2" and "0" not in result["0"]
    assert json.loads((tmp_path / "L/fashioniq-dress-metrics.json").read_text()) == {
        "R@10": 100,
        "R@50": 100,
    }


def test_category_average(tmp_path):
    for category, (r10, r50) in zip(CATEGORIES, [(25.63, 47.15), (34.20, 52.01), (33.10, 53.75)]):
        (tmp_path / f"fashioniq-{category}-metrics.json").write_text(
            json.dumps({"R@10": r10, "R@50": r50})
        )
    scores = macro_average(tmp_path)
    assert round(scores["R@10"], 2) == 30.98
    assert round(scores["R@50"], 2) == 50.97
    (tmp_path / "fashioniq-dress-metrics.json").write_text('{"R@10":-1,"R@50":50}')
    with pytest.raises(ValueError, match="percentages"):
        macro_average(tmp_path)
