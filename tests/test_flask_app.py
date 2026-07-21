import io

from .conftest import image_bytes


def test_home_route(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Generate caption" in response.data


def test_health_route(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json["status"] == "healthy"
    assert response.json["model_loaded"] is True


def test_valid_prediction_upload(client):
    response = client.post(
        "/predict",
        data={"method": "beam_search", "image": (io.BytesIO(image_bytes("PNG")), "photo.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert b"a dog runs in the grass" in response.data
    assert b"0.12 s" in response.data


def test_invalid_upload_handling(client):
    response = client.post(
        "/predict",
        data={"method": "beam_search", "image": (io.BytesIO(b"not an image"), "fake.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert b"not a valid, readable image" in response.data


def test_missing_upload_handling(client):
    response = client.post("/predict", data={"method": "beam_search"})
    assert response.status_code == 400


def test_maximum_request_size_handling(app):
    app.config["MAX_CONTENT_LENGTH"] = 256
    response = app.test_client().post(
        "/predict",
        data={"method": "beam_search", "image": (io.BytesIO(b"x" * 500), "large.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 413
    assert b"8 MB request limit" in response.data
