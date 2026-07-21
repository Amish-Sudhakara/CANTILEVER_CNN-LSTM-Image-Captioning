import pytest

from src.image_validation import ImageValidationError, validate_image_bytes

from .conftest import image_bytes


@pytest.mark.parametrize("format_name", ["JPEG", "PNG", "WEBP"])
def test_accepts_supported_decoded_formats(format_name):
    validated = validate_image_bytes(image_bytes(format_name))
    assert validated.format == format_name
    assert validated.image.mode == "RGB"
    assert validated.image.size == (24, 16)


def test_rejects_fake_renamed_file_bytes():
    with pytest.raises(ImageValidationError, match="valid, readable image"):
        validate_image_bytes(b"This text file is named photo.jpg")


def test_rejects_corrupt_image():
    corrupt = image_bytes("PNG")[:28]
    with pytest.raises(ImageValidationError):
        validate_image_bytes(corrupt)


def test_rejects_oversized_upload():
    with pytest.raises(ImageValidationError, match="8 MB"):
        validate_image_bytes(b"x" * 101, max_bytes=100)


def test_rejects_pixel_limit():
    with pytest.raises(ImageValidationError, match="20-million-pixel"):
        validate_image_bytes(image_bytes("PNG"), max_pixels=100)


def test_converts_grayscale_to_rgb():
    validated = validate_image_bytes(image_bytes("PNG", mode="L"))
    assert validated.original_mode == "L"
    assert validated.image.mode == "RGB"
