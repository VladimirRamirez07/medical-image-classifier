import io

import pytest
from PIL import Image

try:
    from fastapi.testclient import TestClient
except Exception:  # http backend not available for this starlette version
    TestClient = None

from medimg.config import Config
from medimg.model import build_model

pytestmark = pytest.mark.skipif(TestClient is None, reason="TestClient backend unavailable")


def _client() -> "TestClient":
    config = Config(num_classes=2, image_size=64)
    model = build_model(config.num_classes, pretrained=False, dropout=config.dropout)
    from medimg.app import create_app

    return TestClient(create_app(model=model, config=config, mc_passes=4))


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(100, 120, 140)).save(buf, format="PNG")
    return buf.getvalue()


def test_index_serves_html() -> None:
    res = _client().get("/")
    assert res.status_code == 200
    assert "Medical Image Classifier" in res.text


def test_health() -> None:
    res = _client().get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_predict_endpoint() -> None:
    res = _client().post("/predict", files={"file": ("x.png", _png_bytes(), "image/png")})
    assert res.status_code == 200
    body = res.json()
    assert "label" in body and "confidence" in body and "overlay_png_base64" in body


def test_predict_rejects_non_image() -> None:
    res = _client().post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert res.status_code == 400
