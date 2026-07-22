from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import create_app
from src.artifact_loader import load_artifact_bundle
from src.caption_generator import CaptionGenerator, DecodingParameters
from src.model_service import CaptionResult


ROOT = Path(__file__).resolve().parents[1]


def image_bytes(format_name: str = "PNG", mode: str = "RGB") -> bytes:
    image = Image.new(mode, (24, 16), 128 if mode == "L" else (32, 96, 160))
    stream = io.BytesIO()
    image.save(stream, format=format_name)
    return stream.getvalue()


class FakeDecoder:
    output_shape = (None, 7, 9)

    def __call__(self, inputs, training=False):
        _, decoder_inputs = inputs
        batch = len(decoder_inputs)
        outputs = np.full((batch, 7, 9), 1e-5, dtype=np.float32)
        plans = (
            ((5, .90), (6, .50), (4, .10)),
            ((5, .90), (6, .80), (4, .10)),
            ((7, .90), (6, .30), (4, .10)),
            ((8, .90), (6, .30), (4, .10)),
            ((4, .95), (6, .20)),
            ((4, .95),),
            ((4, .95),),
        )
        for position, candidates in enumerate(plans):
            for token_id, probability in candidates:
                outputs[:, position, token_id] = probability
            outputs[:, position, :] /= outputs[:, position, :].sum(axis=-1, keepdims=True)
        return outputs


@pytest.fixture(scope="session")
def artifact_bundle():
    return load_artifact_bundle(ROOT / "artifacts", verify=False)


@pytest.fixture()
def generator():
    params = DecodingParameters(
        vocabulary=("", "[UNK]", "a", "startseq", "endseq", "dog", "runs", "in", "park"),
        max_caption_length=8,
        padding_id=0,
        oov_id=1,
        start_id=3,
        end_id=4,
        minimum_words=3,
        trigram_blocking=True,
        beam_width=3,
        beam_candidate_pool=8,
        length_normalization_alpha=.7,
        blocked_token_ids=(0, 1, 3),
    )
    return CaptionGenerator(FakeDecoder(), params)


class MockService:
    is_loaded = True
    configured_enabled = True
    inference_enabled = True
    ui_only_mode = False
    fallback_reason = None

    def generate_caption(self, image, method=None):
        return CaptionResult(
            caption="a dog runs in the grass",
            method=method or "beam_search",
            duration_seconds=.123,
            image_metadata=image.metadata,
        )


@pytest.fixture()
def app():
    application = create_app(
        {
            "TESTING": True,
            "MODEL_SERVICE": MockService(),
            "MAX_CONTENT_LENGTH": 8 * 1024 * 1024,
        }
    )
    return application


@pytest.fixture()
def client(app):
    return app.test_client()
