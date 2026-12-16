"""A reproducible CPU example of the feature-level pipeline. No downloads or API calls."""

import torch
from torch.nn import functional as F

from .method import SETTINGS, compose, length_weights, mine, rank


def main():
    generator = torch.Generator().manual_seed(42)
    gallery = F.normalize(torch.randn(96, 48, generator=generator), dim=-1)
    reference = 0
    original = F.normalize(
        gallery[reference] + 0.10 * torch.randn(6, 48, generator=generator), dim=-1
    )
    edited = F.normalize(
        0.2 * original + gallery[7] + 0.03 * torch.randn(6, 48, generator=generator), dim=-1
    )
    lengths = torch.tensor([48, 31, 20, 13, 8, 4])
    cfg = SETTINGS["circo"]
    query = compose(gallery[reference], original, edited, lengths, cfg)
    indices = mine(query @ gallery.T, gallery.shape[1])
    scores = rank(query, gallery, reference, cfg)
    weights = length_weights(lengths, cfg.gamma)
    print("Weights from detailed to abstract", [round(x, 3) for x in weights.tolist()])
    print("Number of hard negatives", len(indices))
    print("Top five synthetic image IDs", scores.topk(5).indices.tolist())


if __name__ == "__main__":
    main()
