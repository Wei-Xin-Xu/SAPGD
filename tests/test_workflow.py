"""Offline end-to-end checks using a tiny synthetic benchmark and deterministic encoders."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch.nn import functional as F

from sapgd.benchmarks import LEVELS, load_benchmark, load_levels, read_json
from sapgd.convert import convert
from sapgd.encoders import encode_text, gallery_vectors, sentence_chunks, target_pad
from sapgd.generate import generate_levels, read_descriptions
from sapgd.retrieve import fashioniq_order, retrieve, save_results


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def split(root, dataset):
    names = [str(i) for i in range(64)]
    if dataset == "circo":
        write(
            root / "COCO2017_unlabeled/annotations/image_info_unlabeled2017.json",
            {"images": [{"id": int(k), "file_name": f"{k}.jpg"} for k in names]},
        )
        write(
            root / "annotations/test.json",
            [{"id": 17, "reference_img_id": 0, "relative_caption": "make it blue"}],
        )
    if dataset == "cirr":
        write(root / "cirr/image_splits/split.rc2.test1.json", {k: f"test1/{k}.png" for k in names})
        write(
            root / "cirr/captions/cap.rc2.test1.json",
            [
                {
                    "pairid": 17,
                    "reference": "0",
                    "caption": "make it blue",
                    "img_set": {"members": names[:6]},
                }
            ],
        )
    if dataset == "fashioniq":
        write(root / "image_splits/split.dress.val.json", names)
        write(
            root / "captions/cap.dress.val.json",
            [{"candidate": "0", "target": "2", "captions": ["blue", "longer"]}],
        )
    return load_benchmark(dataset, root, "dress" if dataset == "fashioniq" else None)


def cache_row(q):
    return {
        "id": q.id,
        "reference": q.reference,
        "original": ["red coat"] * 6,
        "edited": ["blue coat"] * 6,
    }


@pytest.mark.parametrize("dataset", ["circo", "cirr", "fashioniq"])
def test_output_contract(tmp_path, dataset):
    bench = split(tmp_path, dataset)
    q = bench.queries[0]
    file = tmp_path / "captions.jsonl"
    write(file, cache_row(q))
    records = load_levels(file, bench)
    gen = torch.Generator().manual_seed(54)
    gallery = F.normalize(torch.randn(64, 32, generator=gen), dim=-1)

    def encoder(texts):
        return torch.stack([gallery[0 if t.startswith("red") else 2] for t in texts])

    full, subset = retrieve(bench, records, gallery, encoder)
    assert len(set(full[q.id])) == 50
    assert q.reference not in full[q.id]
    save_results(bench, full, subset, tmp_path)
    if dataset == "cirr":
        assert read_json(tmp_path / "cirr-rankings.jsonl") == {
            "id": q.id,
            "recall": full[q.id],
            "recall_subset": subset[q.id],
        }
        for metric in ("recall", "recall_subset"):
            produced = read_json(tmp_path / f"cirr-{metric}.json")
            assert produced["metric"] == metric and produced["version"] == "rc2"
            assert set(produced) == {"version", "metric", "17"}
        assert len(set(subset[q.id])) == 3
        assert set(subset[q.id]) <= set(q.group) - {q.reference}
    elif dataset == "circo":
        assert read_json(tmp_path / "circo-test.json") == full
    else:
        assert read_json(tmp_path / "fashioniq-dress-metrics.json") == {
            "R@10": 100.0,
            "R@50": 100.0,
        }


def test_cirr_recomputes_subset_without_reference(tmp_path, monkeypatch):
    bench = split(tmp_path, "cirr")
    row = cache_row(bench.queries[0])
    calls = []

    def fake_rank(query, gallery, reference, cfg):
        calls.append(query)
        order = [0.0, 4.0, 3.0, 2.0, 1.0, 0.0] if query[0] > 0 else [0.0, 0.0, 1.0, 2.0, 3.0, 4.0]
        return torch.tensor(order + [0.0] * 58)

    monkeypatch.setattr("sapgd.retrieve.rank", fake_rank)
    gallery = torch.eye(64)

    def encoder(_):
        return gallery[1].repeat(12, 1)

    _, sub = retrieve(bench, {"17": row}, gallery, encoder)
    assert len(calls) == 2 and sub["17"] == ["5", "4", "3"]
    _, sub = retrieve(bench, {"17": row}, gallery, encoder, shared_subset_query=True)
    assert len(calls) == 3 and sub["17"] == ["1", "2", "3"]


def test_converter_keeps_only_six_caption_pairs(tmp_path):
    bench = split(tmp_path, "cirr")
    raw = read_json(tmp_path / "cirr/captions/cap.rc2.test1.json")[0]
    raw.update(
        blip2_caption_InstructBLIP="red coat",
        gpt4o_5levels=["red coat"] * 5,
        noise_fix={key: {"revised_caption": "blue coat", "other_field": "extra"} for key in LEVELS},
    )
    with pytest.raises(ValueError, match="Duplicate"):
        convert([raw, raw], bench)
    rows = convert([dict(raw, caption="older entry"), raw], bench, keep_last=True)
    assert rows == [cache_row(bench.queries[0])]
    with pytest.raises(ValueError, match="identity"):
        convert([dict(raw, reference="wrong")], bench)
    raw["noise_fix"]["L-0"].pop("revised_caption")
    with pytest.raises(ValueError, match="L-0"):
        convert([raw], bench)
    assert convert([raw], bench, allow_empty=True)[0]["edited"][-1] == ""
    del raw["noise_fix"]["L-0"]
    raw["noise_fix"]["full"]["noise_table"] = [{"span": "red", "reason": "change color"}]
    with pytest.raises(ValueError, match="L-0"):
        convert([raw], bench)
    rich = convert([raw], bench, allow_empty=True, save_edits=True)[0]
    assert rich["edited"][-1] == ""
    assert rich["noise_tables"][0][0]["span"] == "red"
    assert rich["noise_tables"][-1] is None


def test_caption_validation_and_generation(tmp_path):
    bench = split(tmp_path, "circo")
    q = bench.queries[0]
    file = tmp_path / "levels.jsonl"
    row = cache_row(q)
    calls = []

    def complete(instructions, payload, example):
        calls.append(payload)
        return (
            {"levels": ["red coat"] * 5}
            if "source" in payload
            else {"revised_caption": "blue coat"}
        )

    assert generate_levels(q, "red coat", complete) == row
    assert len(calls) == 7
    assert all(call["modification"] == q.edit for call in calls[1:])
    with pytest.raises(ValueError, match="malformed"):
        generate_levels(q, "red coat", lambda *args: {"levels": "bad"})
    write(file, {"reference": "0", "caption": "red coat"})
    assert read_descriptions(file, bench) == {"0": "red coat"}
    write(file, dict(row, reference="wrong"))
    with pytest.raises(ValueError, match="does not match"):
        load_levels(file, bench)
    file.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        load_levels(file, bench)
    file.write_text("")
    with pytest.raises(ValueError, match="Missing"):
        load_levels(file, bench)


def test_token_budget_and_sentence_pooling():
    class Tokenizer:
        def encode(self, text):
            return text.split()

        def __call__(self, parts, context_length):
            assert parts == ["a.", "b c", "d e"]
            return torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]])

    tok = Tokenizer()
    model = SimpleNamespace(context_length=5, encode_text=lambda x: x)
    assert sentence_chunks("short caption.", tok, 5) == ["short caption."]
    result = encode_text(model, tok, ["a.", "b c. d e."], "cpu")
    torch.testing.assert_close(result, F.normalize(torch.tensor([[1.0, 0.0], [1.0, 1.0]]), dim=-1))


def test_gallery_cache_guards_and_padding(tmp_path):
    assert target_pad(Image.new("L", (100, 40))).size == (100, 80)
    assert target_pad(Image.new("RGB", (40, 100))).size == (80, 100)
    bench = split(tmp_path, "circo")
    f = tmp_path / "circo-L-pad125-224-v1.npz"
    np.savez(f, config=f.stem, names=list(bench.images), vectors=np.ones((64, 2)))
    g = gallery_vectors(bench, None, "L", "cpu", tmp_path, 8)
    torch.testing.assert_close(g.norm(dim=-1), torch.ones(64))
    np.savez(f, config=f.stem, names=list(reversed(bench.images)), vectors=np.ones((64, 2)))
    with pytest.raises(ValueError, match="Stale"):
        gallery_vectors(bench, None, "L", "cpu", tmp_path, 8)


def test_fashioniq_sorts_all_distances_with_ties(monkeypatch):
    """Use the reference CPU operation without assuming a platform-specific tie order."""
    monkeypatch.setattr("sapgd.retrieve.refine", lambda query, *args: query)
    gallery = torch.eye(64)
    gallery[1:15] = gallery[0].clone()
    queries = gallery[[0, 16]]
    similarity = queries @ gallery.T
    similarity[0, 0] = similarity[1, 16] = -1.0
    expected = torch.argsort(1 - similarity, dim=-1)[:, :50]
    actual = fashioniq_order(queries, gallery, [0, 16])
    assert torch.equal(actual, expected)
    assert 0 not in actual[0] and 16 not in actual[1]
