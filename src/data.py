"""Paths, constants and loaders for the ShadowTransfer data in data/raw/<city>/<split>/{images,masks}/."""
import os
import numpy as np
from PIL import Image

PROJECT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAW = os.path.join(PROJECT, "data", "raw")
OUT = os.environ.get("SHADOW_OUT", PROJECT)    # set SHADOW_OUT to write outputs elsewhere (smoke tests)
FIGS = os.path.join(OUT, "figures")
RESULTS = os.path.join(OUT, "results")
DOCS = os.path.join(OUT, "docs")

CITIES = ["chicago", "miami", "phoenix"]
SPLITS = ["train", "val", "test"]
SEED = 0          # one seed for every random choice in the project


def list_files(city, split):
    """Sorted image file names for one city and split."""
    return sorted(f for f in os.listdir(os.path.join(RAW, city, split, "images")) if f.endswith(".png"))


def load_mask(city, split, name):
    """Boolean shadow mask (True = shadow). Masks are stored as 0 / 255."""
    return np.array(Image.open(os.path.join(RAW, city, split, "masks", name))) > 127


def load_pair(city, split, name):
    """(RGB uint8 array 384x384x3, boolean shadow mask 384x384)."""
    img = np.array(Image.open(os.path.join(RAW, city, split, "images", name)).convert("RGB"))
    return img, load_mask(city, split, name)


def choose(city, split, n, seed=SEED):
    """A reproducible random subset of n file names (different per city)."""
    names = list_files(city, split)
    rng = np.random.default_rng([seed, CITIES.index(city), SPLITS.index(split)])
    return sorted(rng.choice(names, size=min(n, len(names)), replace=False))


def load_split(city, split, limit=None, seed=None):
    """Load images and masks. With limit and seed, a random subset; with limit only, the first files."""
    names = list_files(city, split)
    if limit is not None:
        names = choose(city, split, limit, seed) if seed is not None else names[:limit]
    pairs = [load_pair(city, split, n) for n in names]
    return names, np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])
