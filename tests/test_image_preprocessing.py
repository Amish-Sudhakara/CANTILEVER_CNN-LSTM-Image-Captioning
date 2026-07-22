import numpy as np
from PIL import Image

from src.image_preprocessing import prepare_image_batch


def test_pixels_remain_float32_in_zero_to_255_range():
    pixels = np.array(
        [
            [[0, 127, 255], [255, 64, 0]],
            [[32, 200, 90], [240, 10, 180]],
        ],
        dtype=np.uint8,
    )
    batch = prepare_image_batch(Image.fromarray(pixels), size=(2, 2))
    assert batch.dtype == np.float32
    assert batch.shape == (1, 2, 2, 3)
    np.testing.assert_array_equal(batch[0], pixels.astype(np.float32))
    assert float(batch.min()) == 0.0
    assert float(batch.max()) == 255.0


def test_resize_matches_notebook_2_bilinear_antialias():
    import tensorflow as tf

    pixels = np.arange(7 * 11 * 3, dtype=np.uint8).reshape(7, 11, 3)
    expected = tf.image.resize(
        tf.cast(pixels, tf.float32),
        size=[299, 299],
        method=tf.image.ResizeMethod.BILINEAR,
        antialias=True,
    ).numpy()
    actual = prepare_image_batch(Image.fromarray(pixels))[0]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)


def test_rgb_conversion_occurs_before_resize():
    grayscale = Image.new("L", (20, 10), color=200)
    batch = prepare_image_batch(grayscale)
    assert batch.shape == (1, 299, 299, 3)
    np.testing.assert_array_equal(batch[0, 0, 0], np.array([200, 200, 200], dtype=np.float32))
