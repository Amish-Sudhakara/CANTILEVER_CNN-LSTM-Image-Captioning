"""Image preparation matching the saved InceptionV3 encoder input contract."""

from __future__ import annotations

import numpy as np
from PIL import Image


def prepare_image_batch(image: Image.Image, size: tuple[int, int] = (299, 299)) -> np.ndarray:
    """Resize RGB pixels and keep them in [0, 255]; the encoder rescales internally."""
    resized = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32)
    if pixels.shape != (size[1], size[0], 3):
        raise ValueError("Unexpected image tensor shape")
    return np.expand_dims(pixels, axis=0)
