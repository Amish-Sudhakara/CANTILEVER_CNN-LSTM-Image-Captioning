import io
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from app import create_app
from src.configuration import Settings
from src.model_service import ModelService

from .conftest import image_bytes


def test_home_route(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Generate caption" in response.data


def test_get_predict_redirects_to_home(client):
    response = client.get("/predict")
    assert response.status_code == 302
    assert response.headers["Location"] == "/"


def test_frontend_prediction_endpoint_matches_flask_route(app, client):
    response = client.get("/")
    html = response.get_data(as_text=True)
    post_rules = {
        rule.rule
        for rule in app.url_map.iter_rules()
        if "POST" in rule.methods
    }
    assert 'action="/predict"' in html
    assert 'method="post"' in html
    assert 'name="image"' in html
    assert "/predict" in post_rules


def test_frontend_prevents_native_form_navigation():
    script = (Path(__file__).resolve().parents[1] / "static" / "js" / "app.js").read_text(
        encoding="utf-8"
    )
    submit_handler = re.search(
        r'form\.addEventListener\("submit",\s*async\s*\(event\)\s*=>\s*\{\s*event\.preventDefault\(\);',
        script,
    )
    assert submit_handler is not None
    assert 'fetch("/predict", {' in script
    assert 'method: "POST"' in script
    assert "new FormData(form)" in script
    assert "finally" in script and "setLoading(false)" in script
    assert "localhost" not in script
    assert "onrender.com" not in script


def test_health_route(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json["status"] == "healthy"
    assert response.json["model_loaded"] is True
    assert response.json["models_loaded"] is True
    assert response.json["model_inference_enabled"] is True
    assert response.json["ui_only_fallback"] is False


def test_health_before_model_loading_does_not_load_models():
    service = ModelService(Settings.from_env())
    application = create_app({"TESTING": True, "MODEL_SERVICE": service})
    response = application.test_client().get("/health")
    assert response.status_code == 200
    assert response.json["application_status"] == "running"
    assert response.json["models_loaded"] is False
    assert response.json["model_inference_enabled"] is True
    assert response.json["ui_only_fallback"] is False


def test_importing_flask_app_does_not_import_tensorflow():
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-c", "import app, sys; print('tensorflow' in sys.modules)"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert completed.stdout.strip() == "False"


def test_about_uses_text_qualitative_cards_without_blank_composite(client):
    response = client.get("/about")
    assert response.status_code == 200
    assert b"1745110280_0cbff5e273.jpg" in response.data
    assert b"Raw greedy" in response.data
    assert b"Constrained greedy" in response.data
    assert b"Beam search" in response.data
    assert b"qualitative_predictions.png" not in response.data
    assert b"not intended for medical interpretation" in response.data


def test_valid_prediction_upload(client):
    response = client.post(
        "/predict",
        data={"method": "beam_search", "image": (io.BytesIO(image_bytes("PNG")), "photo.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert response.is_json
    assert response.json == {
        "ok": True,
        "caption": "a dog runs in the grass",
        "method": "beam_search",
        "duration_seconds": .123,
        "image_metadata": {
            "format": "PNG",
            "height": 16,
            "original_mode": "RGB",
            "size_bytes": len(image_bytes("PNG")),
            "width": 24,
        },
    }


class DisabledService:
    is_loaded = False
    configured_enabled = False
    inference_enabled = False
    ui_only_mode = True
    fallback_reason = "Live model inference is disabled by configuration."

    def generate_caption(self, image, method=None):
        raise AssertionError("UI-only mode must not invoke the model")


def test_ui_only_fallback_returns_clear_json_without_fake_caption():
    application = create_app(
        {"TESTING": True, "MODEL_SERVICE": DisabledService()}
    )
    client = application.test_client()
    home_response = client.get("/")
    assert home_response.status_code == 200
    assert b"UI-only mode" in home_response.data
    assert client.get("/about").status_code == 200

    prediction_response = client.post(
        "/predict",
        data={
            "method": "beam_search",
            "image": (io.BytesIO(image_bytes("PNG")), "photo.png"),
        },
        content_type="multipart/form-data",
    )
    assert prediction_response.status_code == 503
    assert prediction_response.is_json
    assert prediction_response.json["ok"] is False
    assert prediction_response.json["ui_only_fallback"] is True
    assert "disabled by configuration" in prediction_response.json["error"]
    assert "caption" not in prediction_response.json

    health_response = client.get("/health")
    assert health_response.status_code == 200
    assert health_response.json["model_inference_enabled"] is False
    assert health_response.json["models_loaded"] is False
    assert health_response.json["ui_only_fallback"] is True


def test_prediction_model_load_failure_preserves_ui(monkeypatch):
    settings = replace(
        Settings.from_env(),
        enable_model_inference=True,
        minimum_model_memory_mb=1,
    )
    service = ModelService(settings)
    monkeypatch.setattr("src.model_service._cgroup_memory_limit_bytes", lambda: None)
    monkeypatch.setattr(
        service,
        "_load_tensorflow_models",
        lambda: (_ for _ in ()).throw(MemoryError("simulated Render OOM")),
    )
    application = create_app({"TESTING": True, "MODEL_SERVICE": service})
    client = application.test_client()
    response = client.post(
        "/predict",
        data={
            "method": "beam_search",
            "image": (io.BytesIO(image_bytes("PNG")), "photo.png"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 503
    assert response.is_json
    assert response.json["ok"] is False
    assert response.json["ui_only_fallback"] is True
    assert "could not start" in response.json["error"]
    assert service.ui_only_mode is True
    assert client.get("/").status_code == 200
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json["ui_only_fallback"] is True
    assert health.json["models_loaded"] is False


def test_invalid_upload_handling(client):
    response = client.post(
        "/predict",
        data={"method": "beam_search", "image": (io.BytesIO(b"not an image"), "fake.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert response.is_json
    assert "not a valid, readable image" in response.json["error"]


def test_missing_upload_handling(client):
    response = client.post("/predict", data={"method": "beam_search"})
    assert response.status_code == 400
    assert response.is_json
    assert response.json["ok"] is False
    assert response.json["error"] == "Please choose an image to caption."


def test_maximum_request_size_handling(app):
    app.config["MAX_CONTENT_LENGTH"] = 256
    response = app.test_client().post(
        "/predict",
        data={"method": "beam_search", "image": (io.BytesIO(b"x" * 500), "large.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 413
    assert response.is_json
    assert "8 MB request limit" in response.json["error"]
