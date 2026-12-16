"""Exercise resumable generation and ranking checks with small local fixtures."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from sapgd.benchmarks import Benchmark, Query, load_levels
from sapgd.check import check_predictions
from sapgd.generate import describe, edit
from sapgd.provenance import bind_run


def test_generation_restart(tmp_path, monkeypatch):
    image = tmp_path / "a.png"
    Image.new("RGB", (12, 12)).save(image)
    bench = Benchmark("circo", {"1": image}, [Query("0", "1", "make it blue")])
    desc = tmp_path / "descriptions.jsonl"
    levels = tmp_path / "levels.jsonl"

    def load(**kwargs):
        assert kwargs["model_type"] == "vicuna7b"
        model = SimpleNamespace(generate=lambda *args, **kw: ["a red teapot"])
        return model, {"eval": lambda im: torch.ones(3, 12, 12)}, None

    monkeypatch.setitem(sys.modules, "lavis", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "lavis.models", SimpleNamespace(load_model_and_preprocess=load)
    )
    describe(bench, desc, "cpu", 1)
    describe(bench, desc, "cpu", None)
    assert len(desc.read_text().splitlines()) == 1
    calls = []

    def complete(**kwargs):
        calls.append(kwargs)
        result = (
            {"levels": ["a teapot"] * 5}
            if len(calls) == 1
            else {"revised_caption": "blue", "noise_table": [{"span": "red"}]}
        )
        message = SimpleNamespace(content=json.dumps(result))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    api = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kw: api))
    edit(bench, desc, levels, "mock", 1)
    edit(bench, desc, levels, "mock", None)
    assert len(calls) == 7
    assert load_levels(levels, bench)["0"]["edited"] == ["blue"] * 6
    assert load_levels(levels, bench)["0"]["noise_tables"] == [[{"span": "red"}]] * 6
    with pytest.raises(ValueError, match="settings changed"):
        edit(bench, desc, levels, "different", None)
    changed = replace(bench, queries=[Query("0", "1", "make it yellow")])
    with pytest.raises(ValueError, match="settings changed"):
        edit(changed, desc, levels, "mock", None)
    desc.write_text(json.dumps({"reference": "1", "caption": "a different teapot"}))
    with pytest.raises(ValueError, match="description changed"):
        edit(bench, desc, levels, "mock", None)
    assert len(calls) == 7


def test_protect_rankings(tmp_path):
    path = tmp_path / "run.json"
    rankings = tmp_path / "rankings.json"
    rankings.write_text("{}")
    with pytest.raises(ValueError, match="no provenance"):
        bind_run(path, {"id": 1}, [rankings])
    bind_run(path, {"id": 1}, [])
    bind_run(path, {"id": 1}, [rankings])
    with pytest.raises(ValueError, match="settings changed"):
        bind_run(path, {"id": 2}, [rankings])


def test_ranking_membership(tmp_path):
    group = ("a", "b", "c", "d")
    query = Query("0", "a", "change it", group)
    bench = Benchmark("cirr", {k: tmp_path / k for k in "abcde"}, [query])
    file = tmp_path / "subset.json"
    for names in ("bcd", "bce", "bbb", "abc", "bc"):
        file.write_text(json.dumps({"version": "rc2", "metric": "recall_subset", "0": list(names)}))
        if names == "bcd":
            check_predictions(bench, file)
        else:
            with pytest.raises(ValueError, match="Invalid ranking"):
                check_predictions(bench, file)
