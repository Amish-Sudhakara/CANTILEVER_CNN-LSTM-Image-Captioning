"""Flask entry point for the CNN-LSTM image-captioning demo."""

from __future__ import annotations

import base64
import binascii
import logging
from typing import Any

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from src.artifact_loader import load_artifact_bundle
from src.caption_generator import DECODING_METHODS
from src.configuration import Settings
from src.image_validation import ImageValidationError, validate_image_bytes
from src.model_service import get_model_service


METHOD_LABELS = {
    "raw_greedy": "Raw greedy",
    "constrained_greedy": "Constrained greedy",
    "beam_search": "Beam search · width 3",
}


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    settings = Settings.from_env()
    bundle_metadata = load_artifact_bundle(settings.artifact_dir, verify=False)
    default_method = str(bundle_metadata.decoding["selected_decoding_method"])
    app = Flask(__name__)
    app.config.from_mapping(
        MAX_CONTENT_LENGTH=settings.max_content_length,
        MAX_IMAGE_PIXELS=settings.max_image_pixels,
        ARTIFACT_DIR=str(settings.artifact_dir),
        SEND_FILE_MAX_AGE_DEFAULT=3600,
    )
    if test_config:
        app.config.update(test_config)

    @app.get("/")
    def home():
        return render_template(
            "index.html",
            methods=METHOD_LABELS,
            default_method=default_method,
            result=None,
            error=None,
        )

    @app.post("/predict")
    def predict():
        uploaded = request.files.get("image")
        method = request.form.get("method", default_method)
        if method not in DECODING_METHODS:
            return _prediction_error("Choose a valid decoding method.", 400, method)
        if uploaded is None or not uploaded.filename:
            return _prediction_error("Please choose an image to caption.", 400, method)
        try:
            max_bytes = int(app.config["MAX_CONTENT_LENGTH"])
            data = uploaded.stream.read(max_bytes + 1)
            validated = validate_image_bytes(
                data,
                max_bytes=max_bytes,
                max_pixels=int(app.config["MAX_IMAGE_PIXELS"]),
            )
            service = app.config.get("MODEL_SERVICE") or get_model_service(settings)
            result = service.generate_caption(validated, method=method)
            media_type = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}[validated.format]
            preview = f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}"
            return render_template(
                "index.html",
                methods=METHOD_LABELS,
                default_method=method,
                result=result,
                preview=preview,
                error=None,
            )
        except ImageValidationError as exc:
            return _prediction_error(str(exc), 400, method)
        except (OSError, RuntimeError, ValueError, binascii.Error):
            app.logger.exception("Caption generation failed")
            return _prediction_error(
                "Caption generation is temporarily unavailable. Please try again.", 503, method
            )

    def _prediction_error(message: str, status: int, method: str):
        return (
            render_template(
                "index.html",
                methods=METHOD_LABELS,
                default_method=method if method in DECODING_METHODS else default_method,
                result=None,
                error=message,
            ),
            status,
        )

    @app.get("/about")
    def about():
        return render_template("about.html")

    @app.get("/health")
    def health():
        service = app.config.get("MODEL_SERVICE") or get_model_service(settings)
        required = (
            settings.encoder_path,
            settings.decoder_path,
            settings.artifact_dir / "config.json",
            settings.artifact_dir / "decoding_config.json",
            settings.artifact_dir / "vocabulary.json",
        )
        artifacts_present = all(path.is_file() for path in required)
        return jsonify(
            status="healthy" if artifacts_present else "degraded",
            artifacts_present=artifacts_present,
            model_loaded=bool(getattr(service, "is_loaded", False)),
        ), (200 if artifacts_present else 503)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return _prediction_error("The upload exceeds the 8 MB request limit.", 413, default_method)

    @app.errorhandler(404)
    def not_found(_error):
        return render_template("error.html", code=404, message="That page could not be found."), 404

    if not app.debug:
        logging.getLogger("werkzeug").setLevel(logging.INFO)
    return app


app = create_app()


if __name__ == "__main__":
    runtime_settings = Settings.from_env()
    app.run(host="0.0.0.0", port=runtime_settings.port, debug=runtime_settings.flask_debug)
