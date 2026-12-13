"""SDNET2018 tiles, the ImageNet ResNet-18 that reads them, and Lecture 15's hand-made filter.

SDNET2018 (Maguire, Dorafshan & Thomas, 2018; CC BY 4.0) from ``scripts/fetch_sdnet2018.sh``:
230 photographs of bridge decks, walls, and pavements, cut into 56,092 tiles of 256 px, each
labelled cracked or not. ``scripts/derive_sdnet2018.py`` writes the tile index and the cached
ResNet-18 features; it is standalone, so ``load`` checks that the cache's recorded
preprocessing is the one ``preprocess`` applies here.

Also here, for Lectures 15 and 16: ImageNet's channel statistics, and the 3 x 3 "darker than its
neighbours" filter.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, ViT_B_16_Weights, resnet18
from torchvision.models.resnet import ResNet
from torchvision.transforms.v2 import functional as tvf

from common import DATA_DIR, require

RAW = DATA_DIR / "raw" / "sdnet2018" / "SDNET2018"
TILES_CSV = DATA_DIR / "derived" / "sdnet2018_tiles.csv"
FEATURES = DATA_DIR / "derived" / "sdnet2018_resnet18.npy"
SURFACES: tuple[str, ...] = ("deck", "wall", "pavement")
SPLIT: tuple[float, float] = (0.6, 0.8)  # cumulative share of each surface's photos: train, val
COLS: int = 18  # tiles per row of a photograph
SIZE: int = 224  # ResNet-18's input size; tiles are 256 px
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)  # what the weights expect
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
VIT_FEATURES = DATA_DIR / "derived" / "sdnet2018_vit_b_16.npy"
VIT_WEIGHTS = ViT_B_16_Weights.IMAGENET1K_V1
VIT_CACHE = {  # what the ViT cache's JSON must record (scripts/derive_sdnet2018_vit.py)
    "weights": "torchvision ViT_B_16_Weights.IMAGENET1K_V1",
    "url": VIT_WEIGHTS.url,
    "preprocess": f"resize {SIZE}x{SIZE} bilinear antialias; "
    f"ImageNet mean {IMAGENET_MEAN} std {IMAGENET_STD}",
    "layer": "class token after the encoder's final layer norm (heads replaced by identity)",
}
# The hand-made filter: the 8 neighbours minus the centre, so a pixel darker than its
# neighbours (a crack is a dark line) gives a positive response.
DARK_LINE: np.ndarray = np.array([[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]]) / 8.0


# The published caches predate index fingerprints. They were built only
# against this exact CSV. A row permutation silently moves labels otherwise.
_ORIGINAL_INDEX_SHA256 = "edba8da1294eed84ddc6c624828913bae0ef0e3e88f86586070552dda787de92"


def feature_rows(batches: list[np.ndarray], rows: int, width: int) -> np.ndarray:
    """Stack one finite float32 feature vector per tile without implicit conversion."""
    if rows <= 0 or width <= 0 or not batches:
        raise ValueError("expected nonempty tile features")
    for batch in batches:
        if batch.dtype != np.float32 or batch.ndim != 2 or batch.shape[1] != width:
            raise ValueError(f"expected {width} float32 features per tile")
        if not np.isfinite(batch).all():
            raise ValueError("non-finite tile features")
    features = np.concatenate(batches)
    if len(features) != rows:
        raise ValueError(f"expected {rows} tile embeddings, got {len(features)}")
    return features


def cache_gap(features: np.ndarray, cached: np.ndarray) -> float:
    """Check for aligned, matching features before measuring any perturbation."""
    if features.shape != cached.shape or features.dtype != cached.dtype or not features.size:
        raise ValueError("feature shape or dtype differs from the cache")
    gap = float(np.abs(features - cached).max())
    if not np.isfinite(gap) or gap >= 1e-3:
        raise ValueError(f"features differ from the cache by {gap}")
    return gap


def load_cache(
    path: Path,
    expected: Mapping[str, object],
    shape: tuple[int, int],
    script: str,
) -> np.ndarray:
    """Read one frozen feature matrix aligned with the tile index.

    Args:
        path: Feature array with JSON metadata beside it.
        expected: Required model, weights, layer and preprocessing.
        shape: Number of tiles and feature dimension.
        script: Script to regenerate this cache.

    Returns:
        A finite float32 matrix in tile order.

    Raises:
        ValueError: If the metadata, tile order or actual matrix is invalid.
    """
    meta_path = require(path.with_suffix(".json"), script)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    required = {**expected, "shape": list(shape)}
    bad = [key for key, value in required.items() if meta.get(key) != value]
    if bad:
        raise ValueError(f"{path.name}: incompatible metadata for {bad}")
    index = require(TILES_CSV, "fetch_sdnet2018.sh", "derive_sdnet2018.py")
    digest = hashlib.sha256(index.read_bytes()).hexdigest()
    if digest != meta.get("index_sha256", _ORIGINAL_INDEX_SHA256):
        raise ValueError(f"{path.name}: tile index changed. Rerun scripts/{script}")
    features = np.load(require(path, script), allow_pickle=False)
    if features.shape != shape or features.dtype != np.float32:
        raise ValueError(
            f"{path.name}: expected float32 {shape}, got {features.dtype} {features.shape}"
        )
    if not np.isfinite(features).all():
        raise ValueError(f"{path.name}: non-finite features")
    return features


def load() -> tuple[pd.DataFrame, np.ndarray]:
    """The tile index and the cached ResNet-18 features, row for row.

    Returns:
        The index (one row per tile) and the features, shape (56,092, 512).

    Raises:
        ValueError: If the cache was made with other weights or preprocessing than this
            module's.
    """
    index = require(TILES_CSV, "fetch_sdnet2018.sh", "derive_sdnet2018.py")
    df = pd.read_csv(index)
    if df["path"].duplicated().any() or not df["cracked"].isin([0, 1]).all():
        raise ValueError("SDNET2018 requires unique tile paths and binary labels")
    want = {
        "weights": "torchvision ResNet18_Weights.IMAGENET1K_V1",
        "url": WEIGHTS.url,
        "preprocess": f"resize {SIZE}x{SIZE} bilinear antialias; "
        f"ImageNet mean {IMAGENET_MEAN} std {IMAGENET_STD}",
        "layer": "global average pool (fc replaced by identity)",
    }
    return df, load_cache(FEATURES, want, (len(df), 512), "derive_sdnet2018.py")


def load_vit(rows: int) -> np.ndarray:
    """Read ViT-B/16 class tokens for the same tiles in Lectures 17 and 18."""
    return load_cache(VIT_FEATURES, VIT_CACHE, (rows, 768), "derive_sdnet2018_vit.py")


def photo_split(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Assign whole photographs to train/val/test: 60/20/20% of each surface's photos.

    Args:
        df: The tile index.
        rng: Shuffles each surface's photos.

    Returns:
        ``"train"``, ``"val"``, or ``"test"`` for every tile.
    """
    if not df["surface"].isin(SURFACES).all() or df["photo"].isna().any():
        raise ValueError("every tile needs a known surface and photo")
    if (df.groupby("photo")["surface"].nunique() > 1).any():
        raise ValueError("a photo belongs to multiple surfaces")
    # The returned array follows row positions, even for a filtered index.
    part = np.empty(len(df), dtype=object)
    for surface in SURFACES:
        rows = (df["surface"] == surface).to_numpy()
        ids = df.loc[rows, "photo"]
        photos = np.array(sorted(ids.unique()))
        rng.shuffle(photos)
        a, b = (round(f * len(photos)) for f in SPLIT)
        role = dict.fromkeys(photos[:a], "train") | dict.fromkeys(photos[a:b], "val")
        role |= dict.fromkeys(photos[b:], "test")
        part[rows] = ids.map(role).to_numpy()
    return part


def read_tile(path: str, gray: bool = False) -> np.ndarray:
    """One tile as an array.

    Args:
        path: The tile's path relative to the raw folder.
        gray: Convert to grey levels (ITU-R 601 luma), as floats 0-255.

    Returns:
        uint8 (256, 256, 3), or float (256, 256) if ``gray``.
    """
    with Image.open(RAW / path) as image:
        if gray:
            return np.array(image.convert("L"), dtype=np.float64)
        return np.array(image.convert("RGB"))


def mosaic(df: pd.DataFrame, photo: str, px: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Reassemble a photograph from its tiles, each shrunk to ``px`` pixels.

    A tile with a ``_2`` suffix fills its place only if no other tile does (13 of them are
    copies of the tile at the same place).

    Args:
        df: The tile index.
        photo: Photo id, e.g. ``"D7001"``.
        px: Pixels per tile in the mosaic.

    Returns:
        The image (rows * px, 18 * px, 3) and the tiles placed, with their index rows.
    """
    g = df[df["photo"] == photo].sort_values("dup").drop_duplicates(["row", "col"])
    if g.empty or px <= 0:
        raise ValueError("a mosaic needs tiles and a positive tile size")
    coordinates = g[["row", "col"]].to_numpy()
    if coordinates.dtype.kind not in "iu" or (coordinates < 0).any() or (g["col"] >= COLS).any():
        raise ValueError("expected nonnegative integer coordinates within the photo")
    rows = int(g["row"].max()) + 1
    img = np.full((rows * px, COLS * px, 3), 255, dtype=np.uint8)
    for path, (row, col) in zip(g["path"], coordinates.tolist(), strict=True):
        with Image.open(RAW / path) as source:
            tile = source.convert("RGB").resize((px, px), Image.Resampling.BOX)
        img[row * px : (row + 1) * px, col * px : (col + 1) * px] = np.asarray(tile)
    return img, g


def preprocess(img: np.ndarray) -> torch.Tensor:
    """A uint8 tile (H, W, 3) as ResNet-18's input, as ``scripts/derive_sdnet2018.py`` makes it.

    Args:
        img: uint8 RGB image.

    Returns:
        float32 tensor (3, 224, 224), resized (bilinear, antialiased) and normalized.
    """
    x = tvf.to_dtype(torch.from_numpy(img).permute(2, 0, 1), torch.float32, scale=True)
    x = tvf.resize(x, [SIZE, SIZE], antialias=True)
    return tvf.normalize(x, list(IMAGENET_MEAN), list(IMAGENET_STD))


def backbone() -> ResNet:
    """ImageNet ResNet-18 without its classifier: 512 pooled features per image (eval mode)."""
    model = resnet18(weights=WEIGHTS)
    model.set_submodule("fc", torch.nn.Identity(), strict=True)
    return model.eval()
