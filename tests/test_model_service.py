import numpy as np
import pytest
from PIL import Image
from dataclasses import replace

from src.configuration import Settings
from src.model_service import ModelService, ModelUnavailableError


class CapturingEncoder:
    def __init__(self):
        self.batch = None

    def __call__(self, batch, training=False):
        self.batch = np.asarray(batch)
        return np.zeros((1, 2048), dtype=np.float32)


class StubGenerator:
    def generate(self, feature, method):
        assert np.asarray(feature).shape == (1, 2048)
        return "test caption"


def test_model_service_passes_unscaled_rgb_pixels_to_saved_encoder(artifact_bundle, tmp_path):
    service = ModelService(Settings.from_env(tmp_path))
    encoder = CapturingEncoder()
    service._loaded = True
    service._bundle = artifact_bundle
    service._encoder = encoder
    service._generator = StubGenerator()

    result = service.generate_caption(Image.new("L", (12, 8), color=255), method="beam_search")

    assert result.caption == "test caption"
    assert encoder.batch.shape == (1, 299, 299, 3)
    assert encoder.batch.dtype == np.float32
    np.testing.assert_allclose(encoder.batch, 255.0, rtol=0, atol=1e-3)


def test_disabled_service_never_attempts_model_loading(monkeypatch):
    settings = replace(Settings.from_env(), enable_model_inference=False)
    service = ModelService(settings)
    monkeypatch.setattr(
        service,
        "_load_tensorflow_models",
        lambda: (_ for _ in ()).throw(AssertionError("must not load")),
    )
    with pytest.raises(ModelUnavailableError, match="disabled by configuration"):
        service.load()
    assert service.is_loaded is False
    assert service.ui_only_mode is True


def test_model_load_failure_switches_permanently_to_ui_only(monkeypatch):
    settings = replace(
        Settings.from_env(),
        enable_model_inference=True,
        minimum_model_memory_mb=1,
    )
    service = ModelService(settings)
    attempts = 0

    def fail_loading():
        nonlocal attempts
        attempts += 1
        raise MemoryError("simulated model allocation failure")

    monkeypatch.setattr(service, "_load_tensorflow_models", fail_loading)
    monkeypatch.setattr("src.model_service._cgroup_memory_limit_bytes", lambda: None)
    with pytest.raises(ModelUnavailableError, match="could not start"):
        service.load()
    with pytest.raises(ModelUnavailableError):
        service.load()
    assert attempts == 1
    assert service.is_loaded is False
    assert service.inference_enabled is False
    assert service.ui_only_mode is True
    assert service.load_error_type == "MemoryError"


def test_low_container_memory_uses_guard_before_tensorflow_import(monkeypatch):
    settings = replace(
        Settings.from_env(),
        enable_model_inference=True,
        minimum_model_memory_mb=640,
    )
    service = ModelService(settings)
    monkeypatch.setattr(
        "src.model_service._cgroup_memory_limit_bytes",
        lambda: 512 * 1024 * 1024,
    )
    monkeypatch.setattr(
        service,
        "_load_tensorflow_models",
        lambda: (_ for _ in ()).throw(AssertionError("guard must run first")),
    )
    with pytest.raises(ModelUnavailableError, match="memory limit"):
        service.load()
    assert service.ui_only_mode is True
    assert service.load_error_type == "MemoryLimitGuard"
