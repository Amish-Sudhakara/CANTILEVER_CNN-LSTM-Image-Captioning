"""Flask entry point for the CNN-LSTM image-captioning demo."""

from __future__ import annotations

import base64
import binascii
import csv
import logging
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from src.artifact_loader import load_artifact_bundle
from src.caption_generator import DECODING_METHODS
from src.configuration import Settings
from src.image_validation import ImageValidationError, validate_image_bytes
from src.model_service import ModelUnavailableError, get_model_service


METHOD_LABELS = {
    "raw_greedy": "Raw greedy",
    "constrained_greedy": "Constrained greedy",
    "beam_search": "Beam search · width 3",
}


def _is_real_keras_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024 * 1024:
        return False
    with path.open("rb") as handle:
        return handle.read(4) == b"PK\x03\x04"


def _load_qualitative_samples(csv_path: Path, examples_dir: Path, limit: int = 6) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in list(csv.DictReader(handle))[:limit]:
            image_name = Path(str(row.get("image", ""))).name
            samples.append(
                {
                    "image": image_name,
                    "image_available": bool(image_name and (examples_dir / image_name).is_file()),
                    "references": [
                        caption.strip()
                        for caption in str(row.get("references", "")).split("||")
                        if caption.strip()
                    ],
                    "raw_greedy": str(row.get("raw_greedy", "")).strip(),
                    "constrained_greedy": str(row.get("constrained_greedy", "")).strip(),
                    "beam_search": str(row.get("beam_search", "")).strip(),
                }
            )
    return samples


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    settings = Settings.from_env()
    bundle_metadata = load_artifact_bundle(settings.artifact_dir, verify=False)
    default_method = str(bundle_metadata.decoding["selected_decoding_method"])
    app = Flask(__name__)
    qualitative_samples = _load_qualitative_samples(
        settings.artifact_dir / "sample_predictions.csv",
        Path(app.static_folder) / "images" / "examples",
    )
    app.config.from_mapping(
        MAX_CONTENT_LENGTH=settings.max_content_length,
        MAX_IMAGE_PIXELS=settings.max_image_pixels,
        ARTIFACT_DIR=str(settings.artifact_dir),
        SEND_FILE_MAX_AGE_DEFAULT=3600,
    )
    if test_config:
        app.config.update(test_config)

    def _service():
        return app.config.get("MODEL_SERVICE") or get_model_service(settings)

    def _inference_notice(service) -> str | None:
        if bool(getattr(service, "ui_only_mode", False)):
            return str(
                getattr(service, "fallback_reason", None)
                or "Live inference is unavailable on the current host."
            )
        return None

    def _render_index(
        *,
        method: str = default_method,
        result=None,
        preview: str | None = None,
        error: str | None = None,
        inference_notice: str | None = None,
    ):
        return render_template(
            "index.html",
            methods=METHOD_LABELS,
            default_method=method if method in DECODING_METHODS else default_method,
            result=result,
            preview=preview,
            error=error,
            inference_notice=inference_notice,
        )

    @app.get("/")
    def home():
        return _render_index(inference_notice=_inference_notice(_service()))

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
            media_type = {
                "JPEG": "image/jpeg",
                "PNG": "image/png",
                "WEBP": "image/webp",
            }[validated.format]
            preview = f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}"
            service = _service()
            if not bool(getattr(service, "inference_enabled", True)):
                response = _render_index(
                    method=method,
                    preview=preview,
                    inference_notice=_inference_notice(service),
                )
                del data, validated
                return response
            result = service.generate_caption(validated, method=method)
            response = _render_index(
                method=method,
                result=result,
                preview=preview,
            )
            del data, validated, result
            return response
        except ModelUnavailableError:
            app.logger.exception("Live model inference is unavailable; serving UI-only fallback")
            service = _service()
            response = _render_index(
                method=method,
                preview=locals().get("preview"),
                inference_notice=_inference_notice(service),
            )
            if "data" in locals():
                del data
            if "validated" in locals():
                del validated
            return response
        except ImageValidationError as exc:
            return _prediction_error(str(exc), 400, method)
        except (OSError, RuntimeError, ValueError, binascii.Error):
            app.logger.exception("Caption generation failed")
            return _prediction_error(
                "Caption generation is temporarily unavailable. Please try again.", 503, method
            )

    def _prediction_error(message: str, status: int, method: str):
        return _render_index(
            method=method,
            error=message,
            inference_notice=_inference_notice(_service()),
        ), status

    @app.get("/about")
    def about():
        return render_template("about.html", qualitative_samples=qualitative_samples)

    @app.get("/health")
    def health():
        service = _service()
        required = (
            settings.encoder_path,
            settings.decoder_path,
            settings.artifact_dir / "config.json",
            settings.artifact_dir / "decoding_config.json",
            settings.artifact_dir / "vocabulary.json",
        )
        artifacts_present = all(path.is_file() for path in required)
        model_artifacts_ready = all(
            _is_real_keras_file(path)
            for path in (settings.encoder_path, settings.decoder_path)
        )
        ui_only = bool(getattr(service, "ui_only_mode", False))
        models_loaded = bool(getattr(service, "is_loaded", False))
        return jsonify(
            application_status="running",
            status=(
                "healthy"
                if artifacts_present and model_artifacts_ready and not ui_only
                else "degraded"
            ),
            artifacts_present=artifacts_present,
            model_artifacts_ready=model_artifacts_ready,
            model_inference_enabled=bool(
                getattr(service, "inference_enabled", settings.enable_model_inference)
            ),
            model_inference_configured=bool(
                getattr(service, "configured_enabled", settings.enable_model_inference)
            ),
            model_loaded=models_loaded,
            models_loaded=models_loaded,
            lazy_model_loading=True,
            ui_only_fallback=ui_only,
            fallback_reason=getattr(service, "fallback_reason", None),
        ), 200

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
