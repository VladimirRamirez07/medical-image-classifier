# medical-image-classifier

Medical image classification with uncertainty estimates and Grad-CAM
explainability, served through a web interface. Built from scratch in Python
with PyTorch, using transfer learning on a small open medical imaging dataset.

The goal is not just accuracy: the model reports how confident it is (calibrated
probabilities and predictive entropy) and shows *where* it looked (Grad-CAM heat
maps), so a prediction can be inspected rather than trusted blindly.

## Dataset

Training uses [MedMNIST](https://medmnist.com/) (PneumoniaMNIST by default): a
small, standardized, openly licensed set of medical images that trains quickly
on a CPU. The data is downloaded on first use; it is not stored in the repo.

## Requirements

- Python 3.10 or newer

## Getting started

Install the CPU build of PyTorch first (smaller and GPU-free), then the project:

    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install -e ".[dev]"

Then:

    python -m medimg     # prints the configuration and device

Development tasks:

    pytest               # run the test suite (synthetic data, no downloads)
    ruff check .         # lint
    ruff format .        # format

## Train a model

Training downloads the dataset and ImageNet weights, so run it locally:

    python -m medimg train --dataset pneumoniamnist --epochs 5

This saves a checkpoint to `models/model.pth`. Use `--no-freeze` to fine-tune
the whole network instead of just the head.

## Run the web app

    python -m medimg serve --checkpoint models/model.pth

Then open http://127.0.0.1:8000, upload a medical image, and the page shows the
predicted class, calibrated confidence, a Monte-Carlo-dropout uncertainty score,
the full probability breakdown, and a Grad-CAM heat map of where the model looked.

## Roadmap

See `docs/ROADMAP.md`.

## License

MIT. See `LICENSE`.
