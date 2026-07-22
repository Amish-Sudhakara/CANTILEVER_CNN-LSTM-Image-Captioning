"""Application and artifact configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return parsed


@dataclass(frozen=True)
class Settings:
    """Runtime settings, with conservative production defaults."""

    project_root: Path
    artifact_dir: Path
    encoder_path: Path
    decoder_path: Path
    port: int
    max_content_length: int
    max_image_pixels: int
    flask_debug: bool
    verify_artifacts: bool
    enable_model_inference: bool
    lazy_load_models: bool
    minimum_model_memory_mb: int

    @classmethod
    def from_env(cls, project_root: Path | None = None) -> "Settings":
        root = Path(project_root or PROJECT_ROOT).resolve()
        artifact_dir = Path(
            os.getenv("ARTIFACT_DIR", str(root / "artifacts"))
        ).expanduser().resolve()
        return cls(
            project_root=root,
            artifact_dir=artifact_dir,
            encoder_path=Path(
                os.getenv(
                    "ENCODER_MODEL_PATH",
                    str(artifact_dir / "inception_v3_encoder.keras"),
                )
            ).expanduser().resolve(),
            decoder_path=Path(
                os.getenv(
                    "DECODER_MODEL_PATH",
                    str(artifact_dir / "caption_decoder.keras"),
                )
            ).expanduser().resolve(),
            port=_env_int("PORT", 7860),
            max_content_length=_env_int("MAX_CONTENT_LENGTH", 8 * 1024 * 1024),
            max_image_pixels=_env_int("MAX_IMAGE_PIXELS", 20_000_000),
            flask_debug=_env_bool("FLASK_DEBUG", False),
            verify_artifacts=_env_bool("VERIFY_ARTIFACTS", True),
            enable_model_inference=_env_bool("ENABLE_MODEL_INFERENCE", True),
            lazy_load_models=_env_bool("LAZY_LOAD_MODELS", True),
            minimum_model_memory_mb=_env_int("MINIMUM_MODEL_MEMORY_MB", 640),
        )
