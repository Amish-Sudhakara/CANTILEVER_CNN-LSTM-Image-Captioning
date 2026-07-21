"""Secure in-memory validation of uploaded image bytes."""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError


ALLOWED_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})


class ImageValidationError(ValueError):
    """A friendly, safe-to-display upload validation error."""


@dataclass(frozen=True)
class ValidatedImage:
    image: Image.Image
    format: str
    width: int
    height: int
    original_mode: str
    size_bytes: int

    @property
    def metadata(self) -> dict[str, int | str]:
        return {
            "format": self.format,
            "width": self.width,
            "height": self.height,
            "original_mode": self.original_mode,
            "size_bytes": self.size_bytes,
        }


def validate_image_bytes(
    data: bytes,
    *,
    max_bytes: int = 8 * 1024 * 1024,
    max_pixels: int = 20_000_000,
) -> ValidatedImage:
    if not data:
        raise ImageValidationError("Please choose a non-empty image file.")
    if len(data) > max_bytes:
        raise ImageValidationError("The image is larger than the 8 MB upload limit.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as probe:
                detected_format = (probe.format or "").upper()
                original_mode = probe.mode
                probe.verify()

            if detected_format not in ALLOWED_FORMATS:
                raise ImageValidationError("Use a JPEG, PNG, or WEBP image.")

            with Image.open(io.BytesIO(data)) as decoded:
                width, height = decoded.size
                if width <= 0 or height <= 0:
                    raise ImageValidationError("The image has invalid dimensions.")
                if width * height > max_pixels:
                    raise ImageValidationError("The image exceeds the 20-million-pixel safety limit.")
                decoded.load()
                rgb = decoded.convert("RGB")
                rgb.load()
    except ImageValidationError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageValidationError("The image dimensions are too large to process safely.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError("The uploaded file is not a valid, readable image.") from exc

    return ValidatedImage(
        image=rgb,
        format=detected_format,
        width=width,
        height=height,
        original_mode=original_mode,
        size_bytes=len(data),
    )
