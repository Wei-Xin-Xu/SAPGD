"""Feature-level SAPGD, independent of the captioner and the CLIP backbone."""

import re
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class Settings:
    """Weights for text, positive increments, length preference and geodesic step."""

    alpha: float
    beta: float
    gamma: float
    step: float
    normalize_each_increment: bool
    exclude_reference_during_mining: bool


# Keep the dataset-specific conventions used by the experimental scripts.
SETTINGS = {
    "circo": Settings(0.59, 0.23, 0.69, 0.65, False, False),
    "cirr": Settings(0.56, 0.29, 0.84, 0.87, True, True),
    "fashioniq": Settings(0.48, 0.27, 0.40, 1.09, True, False),
}


def word_count(text: str) -> int:
    """Count words before tokenization, including numbers."""
    return len(re.findall(r"\b\w+\b", text))


def length_weights(lengths: Tensor, gamma: float) -> Tensor:
    """Compute length-aware weights across the six levels of a single query."""
    sizes = lengths.float().clamp_min(1)
    standardized = (sizes - sizes.mean()) / (sizes.std() + 1e-6)
    return torch.softmax(-gamma * standardized, dim=0)


def compose(
    reference: Tensor,
    original: Tensor,
    edited: Tensor,
    lengths: Tensor,
    cfg: Settings,
    *,
    include_reference: bool = True,
) -> Tensor:
    """Fuse one unit image vector and two aligned [6, D] unit caption matrices."""
    if original.shape != edited.shape or original.shape != (6, reference.numel()):
        raise ValueError("Expected six pairs of captions with the same width as the image")
    if lengths.shape != (6,):
        raise ValueError("Supply one word count for each of the six edits")
    weights = length_weights(lengths, cfg.gamma)
    text = F.normalize((weights[:, None] * edited).sum(0), dim=0)
    increments = (edited - original).clamp_min(0)
    if cfg.normalize_each_increment:
        increments = F.normalize(increments, dim=1)
    # Unchanged levels have no direction. If every level is unchanged, keep zero.
    nonzero = increments[increments.any(dim=1)]
    delta = F.normalize(nonzero.mean(dim=0), dim=0) if len(nonzero) else torch.zeros_like(text)
    # The CIRR subset protocol drops the image term while keeping both text weights.
    visual = (1 - cfg.alpha - cfg.beta) * reference if include_reference else 0.0
    return F.normalize(visual + cfg.alpha * text + cfg.beta * delta, dim=0)


def boundaries(scores: Tensor) -> tuple[int, int]:
    """Locate the two nearest samples to midpoints between sorted cluster centers."""
    third = scores.numel() // 3
    if scores.numel() < 20:
        return third, 2 * third
    points = scores.detach().cpu().numpy().reshape(-1, 1)
    if np.unique(points).size < 3:
        return 0, 0
    clusters = KMeans(n_clusters=3, n_init="auto", random_state=0).fit(points)
    high, mid, low = np.sort(clusters.cluster_centers_.ravel())[::-1]
    left = (scores - (high + mid) / 2).abs().argmin().item()
    right = (scores - (mid + low) / 2).abs().argmin().item()
    return min(left, right), max(left, right)


def mine(scores: Tensor, dimension: int) -> Tensor:
    """Keep the top D scores including ties, then select the intermediate band."""
    eligible = int(torch.isfinite(scores).sum())
    if eligible < 3:
        return scores.new_empty(0, dtype=torch.long)
    k = min(eligible, dimension)
    cutoff = scores.kthvalue(scores.numel() - k + 1).values
    count = int((scores >= cutoff - 1e-12).sum())
    values, indices = scores.topk(count)
    left, right = boundaries(values)
    # The research code excludes both samples closest to the decision boundaries.
    return indices[left + 1 : right]


def denoise(query: Tensor, negatives: Tensor, step: float) -> Tensor:
    """Rotate a unit query away from the max/median direction of hard negatives."""
    if not len(negatives) or step == 0:
        return query
    maximum = negatives.max(dim=0).values
    median = negatives.median(dim=0).values
    direction = F.normalize((maximum + median) / 2, dim=0)
    cosine = (query @ direction).clamp(-1, 1)
    orthogonal = query - cosine * direction
    if orthogonal.norm() <= 1e-8:
        return query
    angle = step * torch.arccos(cosine)
    update = torch.cos(angle) * query + torch.sin(angle) * F.normalize(orthogonal, dim=0)
    return F.normalize(update, dim=0)


def refine(query: Tensor, gallery: Tensor, reference: int, cfg: Settings) -> Tensor:
    """Mine intermediate negatives and apply one geodesic update."""
    scores = query @ gallery.T
    if cfg.exclude_reference_during_mining:
        scores[reference] = -torch.inf
    chosen = mine(scores, gallery.shape[1])
    return denoise(query, gallery[chosen], cfg.step)


def rank(query: Tensor, gallery: Tensor, reference: int, cfg: Settings) -> Tensor:
    """Return scores for the complete gallery. The reference cannot be retrieved."""
    refined = refine(query, gallery, reference, cfg)
    final = refined @ gallery.T
    final[reference] = -torch.inf
    return final
