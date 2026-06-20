from __future__ import annotations

import io
import re
import unicodedata
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


def load_image(stream: io.BytesIO) -> Image.Image:
    image = Image.open(stream)
    return image.convert("RGB")


def preprocess_image(image: Image.Image, max_size: int = 1024) -> Image.Image:
    width, height = image.size
    scale = min(max_size / max(width, 1), max_size / max(height, 1), 1.0)

    if scale < 1.0:
        new_size: Tuple[int, int] = (int(width * scale), int(height * scale))
        return image.resize(new_size)

    return image


def pil_to_numpy(image: Image.Image) -> np.ndarray:
    return np.array(image)


def extract_dominant_color(image: Image.Image, bbox: dict) -> str:
    """
    Given a PIL image and a bbox dict {x1, y1, x2, y2},
    return a simple color name (e.g., 'red', 'blue', 'brown', etc.).
    """
    # Crop the region
    x1, y1, x2, y2 = map(int, [bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]])
    # Clamp coordinates
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = max(x1 + 1, x2), max(y1 + 1, y2)
    region = image.crop((x1, y1, x2, y2))
    # Resize to reduce noise
    small = region.resize((32, 32))
    arr = np.array(small).reshape(-1, 3)
    # Compute mean color
    mean = arr.mean(axis=0)
    # Map to nearest basic color
    return rgb_to_basic_color(tuple(mean.astype(int)))


def rgb_to_basic_color(rgb):
    # Simple mapping to basic color names
    colors = {
        "black": (0, 0, 0),
        "white": (255, 255, 255),
        "red": (220, 20, 60),
        "green": (34, 139, 34),
        "blue": (30, 144, 255),
        "yellow": (255, 215, 0),
        "orange": (255, 140, 0),
        "brown": (139, 69, 19),
        "gray": (128, 128, 128),
        "purple": (128, 0, 128),
        "pink": (255, 105, 180),
    }

    def dist(c):
        return sum((a - b) ** 2 for a, b in zip(rgb, c))

    best = min(colors.items(), key=lambda kv: dist(kv[1]))
    return best[0]


def safe_filename(name: str, default_ext: str = ".bin") -> str:
    """Return a filesystem-safe filename.

    Normalizes Unicode (removes narrow no-break spaces, etc.), collapses
    whitespace, and removes unsafe characters.
    """
    original = name or "file"
    normalized = unicodedata.normalize("NFKD", original)
    normalized = normalized.replace("\u202f", " ")  # narrow no-break space
    normalized = normalized.replace("\u00a0", " ")  # no-break space
    normalized = normalized.strip()

    # Keep extension if present
    base, dot, ext = normalized.rpartition(".")
    if dot:
        stem = base
        extension = "." + ext
    else:
        stem = normalized
        extension = default_ext

    stem = re.sub(r"\s+", "_", stem)
    stem = re.sub(r"[^A-Za-z0-9._-]", "", stem)
    stem = stem.strip("._-") or "file"

    extension = re.sub(r"[^A-Za-z0-9.]", "", extension)
    if not extension.startswith("."):
        extension = "." + extension

    return f"{stem}{extension}"


def safe_stem(name: str) -> str:
    return Path(safe_filename(name)).stem
