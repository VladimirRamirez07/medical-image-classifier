from PIL import Image

from medimg.config import Config
from medimg.inference import label_names, predict
from medimg.model import build_model


def _image() -> Image.Image:
    return Image.new("L", (64, 64), color=120)


def test_predict_returns_expected_fields() -> None:
    config = Config(num_classes=2, image_size=64)
    model = build_model(config.num_classes, pretrained=False, dropout=config.dropout)
    result = predict(model, _image(), config, mc_passes=4)
    assert set(result) >= {
        "predicted_class",
        "label",
        "confidence",
        "entropy",
        "probabilities",
        "overlay_png_base64",
    }
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["entropy"] >= 0.0
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-4
    assert len(result["overlay_png_base64"]) > 0


def test_label_names_fallback() -> None:
    names = label_names(Config(dataset="not-a-dataset", num_classes=3))
    assert names == ["0", "1", "2"]
