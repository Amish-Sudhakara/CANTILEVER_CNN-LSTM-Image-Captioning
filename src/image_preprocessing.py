"""Image preparation matching the saved InceptionV3 encoder input contract."""

from __future__ import annotations

import numpy as np
from PIL import Image


def prepare_image_batch(image: Image.Image, size: tuple[int, int] = (299, 299)) -> np.ndarray:
    """Reproduce Notebook 2's RGB float32 bilinear-antialiased resize.

    Values deliberately remain in the 0-255 range. The saved encoder owns the
    InceptionV3 ``Rescaling(1 / 127.5, offset=-1)`` operation.
    """
    import tensorflow as tf

    rgb_pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    pixels = tf.cast(tf.convert_to_tensor(rgb_pixels), tf.float32)
    resized = tf.image.resize(
        pixels,
        size=[size[1], size[0]],
        method=tf.image.ResizeMethod.BILINEAR,
        antialias=True,
    )
    batch = tf.expand_dims(resized, axis=0).numpy().astype(np.float32, copy=False)
    if batch.shape != (1, size[1], size[0], 3):
        raise ValueError("Unexpected image tensor shape")
    if not np.isfinite(batch).all():
        raise ValueError("Prepared image contains non-finite values")
    return batch
