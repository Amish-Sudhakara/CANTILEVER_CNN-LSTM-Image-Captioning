"""Optional credential-free fallback for downloading versioned release models."""

from __future__ import annotations

import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIRECTORY = ROOT / "artifacts"
MODEL_NAMES = ("inception_v3_encoder.keras", "caption_decoder.keras")


def _is_keras_archive(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024 * 1024:
        return False
    with path.open("rb") as handle:
        return handle.read(4) == b"PK\x03\x04"


def main() -> None:
    base_url = os.getenv("MODEL_RELEASE_BASE_URL", "").strip().rstrip("/")
    if not base_url:
        raise SystemExit(
            "Set MODEL_RELEASE_BASE_URL to a public, versioned GitHub Release URL, "
            "for example https://github.com/OWNER/REPO/releases/download/v1.0.0"
        )
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme != "https" or parsed.netloc.lower() != "github.com":
        raise SystemExit("MODEL_RELEASE_BASE_URL must be an HTTPS github.com release URL")
    if "/releases/download/" not in parsed.path:
        raise SystemExit("MODEL_RELEASE_BASE_URL must include /releases/download/<version>")

    ARTIFACT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for model_name in MODEL_NAMES:
        destination = ARTIFACT_DIRECTORY / model_name
        download_path = destination.with_suffix(destination.suffix + ".part")
        url = f"{base_url}/{model_name}"
        print(f"Downloading {url}")
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                with download_path.open("wb") as handle:
                    while chunk := response.read(1024 * 1024):
                        handle.write(chunk)
            if not _is_keras_archive(download_path):
                raise RuntimeError(f"Downloaded file is not a Keras ZIP archive: {model_name}")
            download_path.replace(destination)
            print(f"Verified {model_name}: {destination.stat().st_size} bytes")
        finally:
            download_path.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Artifact download failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
