"""Thread-safe, load-once TensorFlow inference service."""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .artifact_loader import ArtifactBundle, load_artifact_bundle
from .caption_generator import DECODING_METHODS, CaptionGenerator, DecodingParameters
from .configuration import Settings
from .image_preprocessing import prepare_image_batch
from .image_validation import ValidatedImage


# These must be set before TensorFlow's deliberately lazy import in load().
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

LOGGER = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    """Raised when the service is safely operating without live inference."""


def _cgroup_memory_limit_bytes() -> int | None:
    """Return a Linux container memory limit, or None outside a limited cgroup."""
    candidates = (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    )
    for candidate in candidates:
        try:
            raw_value = Path(candidate).read_text(encoding="ascii").strip()
        except OSError:
            continue
        if not raw_value or raw_value == "max":
            continue
        try:
            limit = int(raw_value)
        except ValueError:
            continue
        # Some cgroup v1 hosts expose an enormous sentinel instead of "max".
        if 0 < limit < (1 << 60):
            return limit
    return None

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
        self._configured_enabled = self.settings.enable_model_inference
        self._fallback_reason: str | None = (
            None
            if self._configured_enabled
            else "Live model inference is disabled by configuration."
        )
        self._load_error_type: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def configured_enabled(self) -> bool:
        return self._configured_enabled

    @property
    def inference_enabled(self) -> bool:
        return self._configured_enabled and self._fallback_reason is None

    @property
    def ui_only_mode(self) -> bool:
        return not self.inference_enabled

    @property
    def fallback_reason(self) -> str | None:
        return self._fallback_reason

    @property
    def load_error_type(self) -> str | None:
        return self._load_error_type

    @property
    def default_method(self) -> str:
        if self._bundle is None:
            bundle = load_artifact_bundle(self.settings.artifact_dir, verify=False)
            return str(bundle.decoding["selected_decoding_method"])
        return str(self._bundle.decoding["selected_decoding_method"])

    def load(self) -> "ModelService":
        if self._loaded:
            return self
        if not self.inference_enabled:
            raise ModelUnavailableError(
                self._fallback_reason or "Live model inference is unavailable."
            )
        with self._load_lock:
            if self._loaded:
                return self
            if not self.inference_enabled:
                raise ModelUnavailableError(
                    self._fallback_reason or "Live model inference is unavailable."
                )
            memory_limit = _cgroup_memory_limit_bytes()
            minimum_bytes = self.settings.minimum_model_memory_mb * 1024 * 1024
            if memory_limit is not None and memory_limit < minimum_bytes:
                reason = (
                    "Live inference is unavailable on this host because its memory limit "
                    f"is below the {self.settings.minimum_model_memory_mb} MB safety threshold."
                )
                LOGGER.error(
                    "Model loading skipped: cgroup memory limit is %.1f MB; safety threshold is %d MB",
                    memory_limit / (1024 * 1024),
                    self.settings.minimum_model_memory_mb,
                )
                self._activate_ui_only(reason, "MemoryLimitGuard")
                raise ModelUnavailableError(reason)
            try:
                bundle = load_artifact_bundle(
                    self.settings.artifact_dir,
                    verify=self.settings.verify_artifacts,
                )
                encoder, decoder = self._load_tensorflow_models()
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
                self._generator = CaptionGenerator(
                    decoder, DecodingParameters.from_bundle(bundle)
                )
                self._loaded = True
            except ModelUnavailableError:
                raise
            except Exception as exc:
                LOGGER.exception("TensorFlow model loading failed; switching to UI-only mode")
                reason = (
                    "Live inference could not start on this host. The project interface, "
                    "architecture, and evaluation results remain available."
                )
                self._activate_ui_only(reason, type(exc).__name__)
                raise ModelUnavailableError(reason) from exc
        return self

    def _load_tensorflow_models(self) -> tuple[Any, Any]:
        import tensorflow as tf

        try:
            tf.config.set_visible_devices([], "GPU")
        except RuntimeError:
            # CUDA_VISIBLE_DEVICES=-1 is already set before import; this is defense in depth.
            pass
        encoder = tf.keras.models.load_model(self.settings.encoder_path, compile=False)
        decoder = tf.keras.models.load_model(self.settings.decoder_path, compile=False)
        return encoder, decoder

    def _activate_ui_only(self, reason: str, error_type: str) -> None:
        self._fallback_reason = reason
        self._load_error_type = error_type
        self._loaded = False
        self._encoder = None
        self._decoder = None
        self._generator = None
        gc.collect()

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
        image_batch = encoded = feature = None
        try:
            image_batch = prepare_image_batch(
                pil_image,
                tuple(
                    int(value)
                    for value in self._bundle.project["image_size_for_inception_v3"]
                ),
            )
            start = time.perf_counter()
            with self._inference_lock:
                encoded = self._encoder(image_batch, training=False)
                feature = np.asarray(
                    encoded.numpy() if hasattr(encoded, "numpy") else encoded,
                    dtype=np.float32,
                )
                caption = self._generator.generate(feature, selected_method)
            duration = time.perf_counter() - start
        except MemoryError as exc:
            LOGGER.exception("Model inference exhausted memory; switching to UI-only mode")
            reason = "Live inference ran out of memory and has been disabled for this process."
            self._activate_ui_only(reason, type(exc).__name__)
            raise ModelUnavailableError(reason) from exc
        except Exception as exc:
            if type(exc).__name__ == "ResourceExhaustedError":
                LOGGER.exception("TensorFlow exhausted memory; switching to UI-only mode")
                reason = "Live inference ran out of memory and has been disabled for this process."
                self._activate_ui_only(reason, type(exc).__name__)
                raise ModelUnavailableError(reason) from exc
            raise
        finally:
            del image_batch, encoded, feature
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
