from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_render_blueprint_has_memory_conscious_startup():
    blueprint = (ROOT / "render.yaml").read_text(encoding="utf-8")
    assert "name: flickr8k-image-captioning" in blueprint
    assert "runtime: python" in blueprint
    assert "plan: free" in blueprint
    assert "buildCommand: pip install --no-cache-dir -r requirements-render.txt" in blueprint
    assert (
        "startCommand: gunicorn --workers 1 --threads 1 --timeout 300 "
        "--bind 0.0.0.0:$PORT app:app"
    ) in blueprint
    assert "healthCheckPath: /health" in blueprint
    assert 'value: "true"' in blueprint


def test_render_requirements_are_runtime_only_and_pinned():
    requirements = {
        line.strip()
        for line in (ROOT / "requirements-render.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert requirements == {
        "tensorflow-cpu==2.20.0",
        "Flask==3.1.1",
        "gunicorn==23.0.0",
        "Pillow==11.3.0",
        "numpy==2.0.2",
    }
