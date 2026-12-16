"""OpenCLIP adapters and a gallery cache that keeps image IDs with the vectors."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from .benchmarks import Benchmark

BACKBONES = {
    "L": ("ViT-L-14", "openai"),
    "G": ("ViT-bigG-14", "laion2b_s39b_b160k"),
}


def target_pad(image: Image.Image, ratio: float = 1.25) -> Image.Image:
    """Pad the shorter side symmetrically before CLIP's square center crop."""
    width, height = image.size
    side = max(width, height) / ratio
    pad = (max(0, int((side - width) / 2)), max(0, int((side - height) / 2)))
    return ImageOps.expand(image.convert("RGB"), border=pad, fill=0)


def preprocessing():
    from torchvision import transforms as T

    return T.Compose(
        [
            target_pad,
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ]
    )


def load_clip(backbone: str, device: str):
    import open_clip

    name, weights = BACKBONES[backbone]
    model, _, _ = open_clip.create_model_and_transforms(name, pretrained=weights, device=device)
    return model.float().eval(), open_clip.get_tokenizer(name)


def sentence_chunks(text: str, tokenizer, context: int) -> list[str]:
    """Preserve punctuation for short captions. Split overflow at periods."""
    if hasattr(tokenizer, "encode") and len(tokenizer.encode(text)) <= context - 2:
        return [text]
    return [s.strip() for s in re.split(r"\.\s*", text) if s.strip()] or [text]


@torch.inference_mode()
def encode_text(model, tokenizer, captions: list[str], device: str) -> torch.Tensor:
    """Batch all sentences of one query, then pool within each caption."""
    context = getattr(model, "context_length", 77)
    chunks = [sentence_chunks(s, tokenizer, context) for s in captions]
    pieces = [s for chunk in chunks for s in chunk]
    tokens = tokenizer(pieces, context_length=context).to(device)
    embeddings = F.normalize(model.encode_text(tokens).float(), dim=-1)
    groups = embeddings.split([len(c) for c in chunks])
    return F.normalize(torch.stack([g.mean(0) for g in groups]), dim=-1)


@torch.inference_mode()
def gallery_vectors(
    bench: Benchmark, model, backbone: str, device: str, cache: Path, batch_size: int
) -> torch.Tensor:
    """Use only a matching backbone and ordered image list. Never load pickled arrays."""
    names = list(bench.images)
    tag = f"{bench.tag}-{backbone}-pad125-224-v1"
    file = cache / f"{tag}.npz"
    if file.exists():
        with np.load(file, allow_pickle=False) as data:
            if data["names"].tolist() != names or data["config"].item() != tag:
                raise ValueError(f"Stale gallery cache: {file}. Choose a fresh cache directory.")
            vectors = torch.from_numpy(data["vectors"]).float()
    else:
        preprocess = preprocessing()
        parts = []
        for start in range(0, len(names), batch_size):
            batch = []
            for name in names[start : start + batch_size]:
                with Image.open(bench.images[name]) as image:
                    batch.append(preprocess(image))
            part = model.encode_image(torch.stack(batch).to(device))
            parts.append(part.float().cpu())
            if start % (batch_size * 100) == 0:
                print(f"Indexed {start + len(batch)} / {len(names)} images", flush=True)
        vectors = torch.cat(parts)
    if (
        vectors.ndim != 2
        or len(vectors) != len(names)
        or not torch.isfinite(vectors).all()
        or (vectors.norm(dim=-1) == 0).any()
    ):
        raise ValueError("Invalid gallery embeddings")
    if not file.exists():
        cache.mkdir(exist_ok=True, parents=True)
        tmp = file.with_suffix(".tmp.npz")
        np.savez(tmp, vectors=vectors.numpy(), names=np.asarray(names), config=tag)
        tmp.replace(file)
    return F.normalize(vectors.to(device), dim=-1)
