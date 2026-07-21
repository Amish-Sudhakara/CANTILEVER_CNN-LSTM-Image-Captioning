"""Fresh-process model loading and optional real generated-image inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw

from src.model_service import ModelService


def make_sample_image() -> Image.Image:
    image = Image.new("RGB", (480, 320), (190, 218, 230))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 225, 480, 320), fill=(83, 135, 77))
    draw.ellipse((175, 118, 295, 238), fill=(169, 111, 65))
    draw.ellipse((195, 80, 275, 160), fill=(176, 119, 70))
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference", action="store_true")
    args = parser.parse_args()
    service = ModelService().load()
    payload: dict[str, object] = {
        "loaded": service.is_loaded,
        "encoder_output_shape": list(service._encoder.output_shape),
        "decoder_output_shape": list(service._decoder.output_shape),
    }
    decoder_input = np.zeros((1, 38), dtype=np.int32)
    decoder_input[:, 0] = 3
    decoder_output = service._decoder(
        [np.zeros((1, 2048), dtype=np.float32), decoder_input], training=False
    ).numpy()
    payload["decoder_finite"] = bool(np.isfinite(decoder_output).all())
    payload["probability_sum_error"] = float(
        np.max(np.abs(np.sum(decoder_output, axis=-1) - 1.0))
    )
    if args.inference:
        result = service.generate_caption(make_sample_image(), method="beam_search")
        payload["inference"] = result.as_dict()
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
