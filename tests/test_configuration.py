from pathlib import Path

import pytest

from src.configuration import Settings


def test_configuration_defaults(monkeypatch, tmp_path):
    for name in (
        "PORT",
        "MAX_CONTENT_LENGTH",
        "FLASK_DEBUG",
        "ARTIFACT_DIR",
        "ENABLE_MODEL_INFERENCE",
        "LAZY_LOAD_MODELS",
        "MINIMUM_MODEL_MEMORY_MB",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = Settings.from_env(tmp_path)
    assert settings.port == 7860
    assert settings.max_content_length == 8 * 1024 * 1024
    assert settings.flask_debug is False
    assert settings.enable_model_inference is True
    assert settings.lazy_load_models is True
    assert settings.minimum_model_memory_mb == 640
    assert settings.artifact_dir == (tmp_path / "artifacts").resolve()


def test_configuration_environment_overrides(monkeypatch, tmp_path):
    custom = tmp_path / "models"
    monkeypatch.setenv("PORT", "9000")
    monkeypatch.setenv("MAX_CONTENT_LENGTH", "1024")
    monkeypatch.setenv("FLASK_DEBUG", "true")
    monkeypatch.setenv("ARTIFACT_DIR", str(custom))
    monkeypatch.setenv("ENABLE_MODEL_INFERENCE", "false")
    monkeypatch.setenv("LAZY_LOAD_MODELS", "true")
    monkeypatch.setenv("MINIMUM_MODEL_MEMORY_MB", "768")
    settings = Settings.from_env(tmp_path)
    assert (settings.port, settings.max_content_length, settings.flask_debug) == (9000, 1024, True)
    assert settings.encoder_path == (custom / "inception_v3_encoder.keras").resolve()
    assert settings.enable_model_inference is False
    assert settings.lazy_load_models is True
    assert settings.minimum_model_memory_mb == 768


def test_invalid_integer_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("PORT", "not-a-number")
    with pytest.raises(ValueError, match="PORT"):
        Settings.from_env(tmp_path)
