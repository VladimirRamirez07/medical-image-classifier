# medical-image-classifier

Medical image classification with uncertainty estimates and Grad-CAM
explainability, served through a web interface. Built from scratch in Python
with PyTorch, using transfer learning on a small open medical imaging dataset.

The goal is not just accuracy: the model reports how confident it is (calibrated
probabilities and predictive entropy) and shows *where* it looked (Grad-CAM heat
maps), so a prediction can be inspected rather than trusted blindly.

## Gallery

Upload a chest X-ray and the app returns the predicted class, calibrated
confidence, a Monte-Carlo-dropout uncertainty score, the full probability
breakdown, and a Grad-CAM heat map of the regions that drove the decision.

![Normal prediction](docs/images/app-normal.png)

![Pneumonia prediction with Grad-CAM](docs/images/app-pneumonia.png)

## How it works

- Transfer learning: a ResNet-18 backbone pretrained on ImageNet with a fresh
  dropout + linear head; the backbone can be frozen so training is fast on a CPU.
- Calibration: temperature scaling fits a single temperature on validation data
  to correct over/under-confident probabilities (measured with the expected
  calibration error, ECE).
- Uncertainty: Monte-Carlo dropout runs several stochastic forward passes and
  reports the predictive entropy, so low-confidence cases stand out.
- Explainability: Grad-CAM weights a convolutional layer's activations by the
  gradient of the predicted class to produce a heat map over the input.

## Dataset

Training uses [MedMNIST](https://medmnist.com/) (PneumoniaMNIST by default): a
small, standardized, openly licensed set of medical images that trains quickly
on a CPU. The data downloads into a local `data/` directory on first use and is
not stored in the repo.

## Requirements

- Python 3.10 or newer

## Getting started

Install the CPU build of PyTorch first (smaller and GPU-free), then the project:

    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install -e ".[dev]"

## Train a model

Training downloads the dataset and ImageNet weights, so run it locally:

    python -m medimg train --dataset pneumoniamnist --epochs 5

This saves a checkpoint to `models/model.pth`. Use `--no-freeze` to fine-tune
the whole network instead of just the head.

## Run the web app

    python -m medimg serve --checkpoint models/model.pth

Then open http://127.0.0.1:8010, upload a chest X-ray, and inspect the
prediction, confidence, uncertainty, probabilities and Grad-CAM heat map.

## Project structure

    src/medimg/
      config.py       run configuration
      data.py         MedMNIST loader, transforms, synthetic dataset
      model.py        transfer-learning ResNet-18 with a dropout head
      training.py     train/evaluate loop, metrics, checkpoints
      uncertainty.py  entropy, temperature scaling, MC-dropout, ECE
      explain.py      Grad-CAM and heat-map overlay
      inference.py    single-image prediction pipeline
      app.py          FastAPI service
      cli.py          command-line interface (train / serve)
      web/index.html  the web frontend

## Development

Unit tests run on synthetic data and never download anything, so they stay fast
and deterministic:

    pytest               # run the test suite
    ruff check .         # lint
    ruff format .        # format

## Disclaimer

For portfolio and educational use only. This is not a medical device and must
not be used for clinical decisions.

## License

MIT. See `LICENSE`.
