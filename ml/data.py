"""Load EuroSAT RGB and the train/val/test splits.

Images are packed into one uint8 array so training doesn't re-read 27,000 JPEGs every epoch.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "data" / "EuroSAT_RGB"
CACHE = ROOT / "data" / "cache.npz"
CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet statistics,
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)   # which the pretrained models expect


def label_of(name: str) -> int:
    return CLASSES.index(name.rsplit("_", 1)[0])


def _pack():
    if not CACHE.exists():
        names = sorted(p.name for p in IMAGES.glob("*/*.jpg"))
        assert len(names) == 27000, f"expected 27,000 images, found {len(names)}"
        x = np.stack([np.asarray(Image.open(IMAGES / n.rsplit("_", 1)[0] / n).convert("RGB")) for n in names])
        np.savez(CACHE, names=np.array(names), x=x)
    z = np.load(CACHE)
    return z["names"], z["x"]


def split_names(split: str, kind: str = "spatial") -> list[str]:
    return (ROOT / "splits" / f"{kind}-{split}.txt").read_text().split()


def load(split: str, kind: str = "spatial"):
    """Return (names, images as uint8 N x 3 x 64 x 64, labels)."""
    all_names, x = _pack()
    row = {n: i for i, n in enumerate(all_names)}
    names = split_names(split, kind)
    idx = np.array([row[n] for n in names])
    return names, torch.from_numpy(x[idx]).permute(0, 3, 1, 2).contiguous(), torch.tensor([label_of(n) for n in names])


def prepare(x: torch.Tensor, size: int) -> torch.Tensor:
    """uint8 images -> normalised, resized model input. The web app repeats exactly this."""
    x = x.float() / 255
    if size != x.shape[-1]:
        x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return (x - MEAN) / STD
