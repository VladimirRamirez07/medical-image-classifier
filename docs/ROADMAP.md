# Roadmap

The project is built in small, verifiable phases. Each phase ends with passing
tests and a commit; feature phases are developed on their own branch and merged
through a pull request. Unit tests run on synthetic data and never download
anything, so CI stays fast and deterministic; real training (which downloads the
dataset and pretrained weights) is run locally.

- [x] Phase 0 - Foundation: tooling (PyTorch, torchvision, MedMNIST, FastAPI),
      project layout, configuration and CI.
- [ ] Phase 1 - Data: a dataset layer over MedMNIST plus a synthetic dataset for
      tests, with transforms and normalization.
- [ ] Phase 2 - Model: a transfer-learning classifier (pretrained backbone, new
      head, dropout), with forward tests.
- [ ] Phase 3 - Training: train/evaluate loop, metrics, checkpoint save/load.
- [ ] Phase 4 - Uncertainty: softmax entropy, temperature scaling and MC-dropout,
      with a calibration (ECE) metric.
- [ ] Phase 5 - Explainability: Grad-CAM heat maps overlaid on the input.
- [x] Phase 6 - Web app: a FastAPI service with a custom frontend to upload an
      image and see the prediction, confidence and heat map.
- [x] Phase 7 - Polish: CLI, documentation and a README gallery with screenshots.
