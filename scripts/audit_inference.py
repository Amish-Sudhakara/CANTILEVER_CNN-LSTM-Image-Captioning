"""Run a transparent, genuine-model inference parity audit.

The script uses the same preprocessing and decoder classes as Flask, prints
intermediate values, and fails immediately on incompatible configuration,
pixel scaling, shapes, or non-finite values.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.artifact_loader import load_artifact_bundle
from src.caption_generator import DECODING_METHODS, CaptionGenerator, DecodingParameters
from src.image_preprocessing import prepare_image_batch
from src.image_validation import validate_image_bytes


def make_audit_image() -> Image.Image:
    """Create a deterministic, valid RGB scene when no file is supplied."""
    image = Image.new("RGB", (480, 320), (190, 218, 230))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 225, 480, 320), fill=(83, 135, 77))
    draw.ellipse((175, 118, 295, 238), fill=(169, 111, 65))
    draw.ellipse((195, 80, 275, 160), fill=(176, 119, 70))
    return image


def load_audit_image(path: Path | None) -> tuple[Image.Image, str]:
    if path is None:
        return make_audit_image(), "deterministic generated RGB audit image"
    resolved = path.expanduser().resolve()
    validated = validate_image_bytes(resolved.read_bytes())
    return validated.image, str(resolved)


def finite_stats(name: str, values: np.ndarray) -> str:
    if not np.isfinite(values).all():
        raise AssertionError(f"{name} contains NaN or infinite values")
    return (
        f"shape={values.shape} dtype={values.dtype} "
        f"min={float(values.min()):.6f} max={float(values.max()):.6f} "
        f"mean={float(values.mean()):.6f} std={float(values.std()):.6f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, help="Optional JPEG, PNG, or WEBP to audit")
    args = parser.parse_args()

    import tensorflow as tf

    bundle = load_artifact_bundle(ROOT / "artifacts", verify=True)
    parameters = DecodingParameters.from_bundle(bundle)
    image, image_source = load_audit_image(args.image)

    expected_size = tuple(int(value) for value in bundle.project["image_size_for_inception_v3"])
    image_batch = prepare_image_batch(image, expected_size)
    if image_batch.shape != (1, 299, 299, 3):
        raise AssertionError(f"Unexpected image batch shape: {image_batch.shape}")
    if image_batch.dtype != np.float32:
        raise AssertionError(f"Unexpected image dtype: {image_batch.dtype}")
    if float(image_batch.min()) < 0.0 or float(image_batch.max()) > 255.0:
        raise AssertionError("Encoder input is not in the 0-255 pixel range")

    encoder = tf.keras.models.load_model(ROOT / "artifacts" / "inception_v3_encoder.keras", compile=False)
    decoder = tf.keras.models.load_model(ROOT / "artifacts" / "caption_decoder.keras", compile=False)
    preprocessing_layer = encoder.get_layer("inception_preprocessing")
    if not np.isclose(float(preprocessing_layer.scale), 1.0 / 127.5):
        raise AssertionError("Saved encoder preprocessing scale is unexpected")
    if not np.isclose(float(preprocessing_layer.offset), -1.0):
        raise AssertionError("Saved encoder preprocessing offset is unexpected")

    features = encoder(image_batch, training=False).numpy().astype(np.float32, copy=False)
    if features.shape != (1, 2048):
        raise AssertionError(f"Unexpected feature shape: {features.shape}")
    generator = CaptionGenerator(decoder, parameters)

    print("CNN-LSTM inference parity audit")
    print(f"Image source: {image_source}")
    print(f"Decoded image: mode={image.mode} size={image.size}")
    print(f"Encoder input: {finite_stats('encoder input', image_batch)}")
    print("External preprocess_input: disabled")
    print("External division by 255: disabled")
    print(
        "Encoder preprocessing: "
        f"Rescaling(scale={float(preprocessing_layer.scale):.12f}, "
        f"offset={float(preprocessing_layer.offset):.1f})"
    )
    print(f"Features: {finite_stats('features', features)}")
    print(
        "Vocabulary/config: "
        f"size={len(bundle.vocabulary)} start_id={parameters.start_id} "
        f"end_id={parameters.end_id} max_caption_length={parameters.max_caption_length}"
    )
    print(
        "Decoding config: "
        f"beam_width={parameters.beam_width} candidate_pool={parameters.beam_candidate_pool} "
        f"length_alpha={parameters.length_normalization_alpha} "
        f"minimum_words={parameters.minimum_words} "
        f"blocked_ids={list(parameters.blocked_token_ids)} "
        f"trigram_blocking={parameters.trigram_blocking}"
    )

    if parameters.max_caption_length != 39:
        raise AssertionError("Maximum caption length is not 39")
    if parameters.beam_width != 3:
        raise AssertionError("Beam width is not 3")
    if bundle.vocabulary[parameters.start_id] != bundle.project["start_token"]:
        raise AssertionError("Saved start token ID does not match vocabulary order")
    if bundle.vocabulary[parameters.end_id] != bundle.project["end_token"]:
        raise AssertionError("Saved end token ID does not match vocabulary order")

    for method in DECODING_METHODS:
        token_ids = generator.generate_token_ids(features, method)
        caption = " ".join(generator.ids_to_tokens(token_ids)).strip()
        print(f"{method} token_ids: {token_ids}")
        print(f"{method} caption: {caption}")

    print("AUDIT PASSED: preprocessing, features, and decoder outputs are finite and config-aligned.")


if __name__ == "__main__":
    main()
