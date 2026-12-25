"""FastAPI service: upload a medical image, get prediction, confidence and heatmap."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image

from medimg.config import Config
from medimg.inference import load_model, predict

WEB_DIR = Path(__file__).parent / "web"


def create_app(
    model=None,
    config: Config | None = None,
    checkpoint: str = "models/model.pth",
    device: str = "cpu",
    mc_passes: int = 20,
    temperature: float = 1.0,
) -> FastAPI:
    """Build the app. Pass a model directly (tests) or load it from a checkpoint."""
    config = config or Config()
    app = FastAPI(title="Medical Image Classifier")
    state: dict = {"model": model}

    def get_model():
        if state["model"] is None:
            state["model"] = load_model(checkpoint, config, device)
        return state["model"]

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (WEB_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "dataset": config.dataset, "classes": config.num_classes}

    @app.post("/predict")
    async def predict_route(file: UploadFile = File(...)) -> JSONResponse:  # noqa: B008
        raw = await file.read()
        try:
            image = Image.open(io.BytesIO(raw))
            image.load()
        except Exception:
            return JSONResponse({"error": "invalid image file"}, status_code=400)
        result = predict(
            get_model(),
            image,
            config,
            mc_passes=mc_passes,
            temperature=temperature,
            device=device,
        )
        return JSONResponse(result)

    return app
