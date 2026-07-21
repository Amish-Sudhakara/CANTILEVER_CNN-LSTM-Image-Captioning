"""Thread-safe, load-once TensorFlow inference service."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from .artifact_loader import ArtifactBundle, load_artifact_bundle
from .caption_generator import DECODING_METHODS, CaptionGenerator, DecodingParameters
from .configuration import Settings
from .image_preprocessing import prepare_image_batch
from .image_validation import ValidatedImage


@dataclass(frozen=True)
class CaptionResult:
    caption: str
    method: str
    duration_seconds: float
    image_metadata: dict[str, int | str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "caption": self.caption,
            "method": self.method,
            "duration_seconds": self.duration_seconds,
            "image_metadata": self.image_metadata,
        }


class ModelService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._loaded = False
        self._bundle: ArtifactBundle | None = None
        self._encoder: Any = None
        self._decoder: Any = None
        self._generator: CaptionGenerator | None = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def default_method(self) -> str:
        if self._bundle is None:
            bundle = load_artifact_bundle(self.settings.artifact_dir, verify=False)
            return str(bundle.decoding["selected_decoding_method"])
        return str(self._bundle.decoding["selected_decoding_method"])

    def load(self) -> "ModelService":
        if self._loaded:
            return self
        with self._load_lock:
            if self._loaded:
                return self
            bundle = load_artifact_bundle(
                self.settings.artifact_dir,
                verify=self.settings.verify_artifacts,
            )
            import tensorflow as tf

            encoder = tf.keras.models.load_model(self.settings.encoder_path, compile=False)
            decoder = tf.keras.models.load_model(self.settings.decoder_path, compile=False)
            if tuple(encoder.output_shape) != (None, 2048):
                raise RuntimeError("Encoder output shape is incompatible")
            expected_decoder_shape = (
                None,
                int(bundle.project["max_caption_length"]) - 1,
                len(bundle.vocabulary),
            )
            if tuple(decoder.output_shape) != expected_decoder_shape:
                raise RuntimeError("Decoder output shape is incompatible")
            self._bundle = bundle
            self._encoder = encoder
            self._decoder = decoder
            self._generator = CaptionGenerator(decoder, DecodingParameters.from_bundle(bundle))
            self._loaded = True
        return self

    def generate_caption(
        self,
        image: Image.Image | ValidatedImage,
        method: str | None = None,
    ) -> CaptionResult:
        self.load()
        assert self._bundle is not None and self._generator is not None
        selected_method = method or str(self._bundle.decoding["selected_decoding_method"])
        if selected_method not in DECODING_METHODS:
            raise ValueError("Select raw greedy, constrained greedy, or beam search.")
        if isinstance(image, ValidatedImage):
            pil_image = image.image
            metadata = image.metadata
        else:
            pil_image = image.convert("RGB")
            metadata = {
                "format": image.format or "unknown",
                "width": image.width,
                "height": image.height,
                "original_mode": image.mode,
                "size_bytes": 0,
            }
        image_batch = prepare_image_batch(
            pil_image,
            tuple(int(value) for value in self._bundle.project["image_size_for_inception_v3"]),
        )
        start = time.perf_counter()
        with self._inference_lock:
            encoded = self._encoder(image_batch, training=False)
            feature = np.asarray(encoded.numpy() if hasattr(encoded, "numpy") else encoded, dtype=np.float32)
            caption = self._generator.generate(feature, selected_method)
        duration = time.perf_counter() - start
        if not caption:
            caption = "No caption could be generated for this image."
        return CaptionResult(caption, selected_method, duration, metadata)


_singleton: ModelService | None = None
_singleton_lock = threading.Lock()


def get_model_service(settings: Settings | None = None) -> ModelService:
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = ModelService(settings)
    return _singleton


def reset_model_service_for_tests() -> None:
    global _singleton
    with _singleton_lock:
        _singleton = None
