"""Numerical checks for the fusion, mining and denoising stages."""

import pytest
import torch
from torch.nn import functional as F

from sapgd.method import (
    SETTINGS,
    boundaries,
    compose,
    denoise,
    length_weights,
    mine,
    rank,
    word_count,
)


def test_length_bias_and_degenerate_lengths():
    assert word_count("A 2-door, red car.") == 5
    assert torch.allclose(length_weights(torch.zeros(6), 0.7), torch.ones(6) / 6)
    w = length_weights(torch.arange(6, 0, -1), 0.7)
    assert torch.isclose(w.sum(), torch.tensor(1.0))
    assert (w[1:] > w[:-1]).all()


@pytest.mark.parametrize("dataset", list(SETTINGS))
@pytest.mark.parametrize("include_reference", [True, False])
def test_fusion_matches_explicit_level_loop(dataset, include_reference):
    cfg = SETTINGS[dataset]
    gen = torch.Generator().manual_seed(4)
    p = F.normalize(torch.randn(13, 32, generator=gen), dim=1)
    ref = p[0]
    before, after = p[1:7], p[7:]
    after[0] = before[0]
    lengths = torch.tensor([40, 28, 17, 12, 8, 4]).float()
    weights = torch.softmax(-cfg.gamma * (lengths - lengths.mean()) / (lengths.std() + 1e-6), 0)
    averaged = F.normalize(sum(w * v for w, v in zip(weights, after)), dim=0)
    increments = []
    for old, new in zip(before, after):
        delta = torch.relu(new - old)
        if delta.any():
            increments.append(delta / delta.norm() if dataset != "circo" else delta)
    direction = F.normalize(torch.stack(increments).mean(0), dim=0)
    out = cfg.alpha * averaged + cfg.beta * direction
    if include_reference:
        out = out + (1 - cfg.alpha - cfg.beta) * ref
    actual = compose(ref, before, after, lengths, cfg, include_reference=include_reference)
    torch.testing.assert_close(actual, F.normalize(out, dim=0))


def test_unchanged_caption_and_invalid_shape():
    caption = torch.tensor([[1.0, 0.0]]).repeat(6, 1)
    lengths = torch.ones(6)
    q = compose(caption[0], caption, caption, lengths, SETTINGS["circo"])
    torch.testing.assert_close(q, caption[0])
    with pytest.raises(ValueError, match="six pairs"):
        compose(caption[0], caption[:-1], caption, lengths, SETTINGS["circo"])


def test_cluster_boundaries_and_ties():
    scores = torch.cat([torch.linspace(s, s - 0.1, 10) for s in [1.0, 0.5, 0.0]])
    left, right = boundaries(scores)
    assert 9 <= left <= 10 and 19 <= right <= 20
    assert mine(scores, 30).tolist() == list(range(left + 1, right))
    assert mine(torch.ones(32), 24).numel() == 0
    # A tie at the top-D threshold brings one extra sample into the short-list.
    tied = torch.tensor([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 3.0, 1.0])
    assert mine(tied, 8).tolist() == [4, 5]


def test_angular_update_and_empty_band():
    q = torch.tensor([0.8, 0.6])
    vec = torch.tensor([1.0, 0.0])
    negatives = vec.repeat(3, 1)
    assert torch.equal(denoise(q, negatives[:0], 0.6), q)
    assert torch.equal(denoise(vec, negatives, 0.6), vec)
    update = denoise(q, negatives, 0.6)
    assert torch.isclose(update.norm(), torch.tensor(1.0))
    assert update @ vec < q @ vec
    angle = 0.6 * torch.acos(q @ vec)
    reference = F.normalize(
        torch.cos(angle) * q + torch.sin(angle) * torch.tensor([0.0, 1.0]), dim=0
    )
    torch.testing.assert_close(update, reference)


@pytest.mark.parametrize("dataset", list(SETTINGS))
def test_reference_is_always_excluded(dataset):
    gallery = torch.eye(8)
    scores = rank(gallery[4], gallery, 4, SETTINGS[dataset])
    assert torch.isneginf(scores[4])
    assert torch.isfinite(scores).sum() == 7
