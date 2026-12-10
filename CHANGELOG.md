# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-10

### Added
- Windows desktop application (PySide6) for four-class brain MRI slice classification: glioma, meningioma,
  no tumor, pituitary tumor.
- Primary model: the project's fine-tuned ConvNeXt V2 Tiny (validation-selected epoch 9); baseline: fine-tuned
  ResNet-50 (epoch 30). Weights converted losslessly from the original checkpoints to safetensors and verified by
  SHA-256 at every load.
- Preprocessing identical to training (grayscale, centred zero-padding, Lanczos 256 px, 224 px, ImageNet
  normalisation); automatic CUDA/CPU device selection.
- Grad-CAM for both models and any target class, overlaid on the original image, with adjustable opacity and PNG export.
- Same-image comparison of both models.
- Evaluation of both models on the original held-out test split (n = 1,042): accuracy, macro precision/recall/F1,
  ROC-AUC (one-vs-rest), confusion matrices, ROC and training curves, McNemar test — recomputed from the original
  per-image predictions and cross-checked against the saved results.
- Dashboard, local analysis history (SQLite) with search, filter, delete and storage management, PDF reports.
- Headless `--self-test` and `--smoke-ui` modes used by CI on the packaged application.
- Third-party license texts (including LGPL-3.0/GPL-3.0 for Qt for Python and the Python runtime license)
  collected from the dependency graph into the build's `licenses` folder.
- Windows installer (Inno Setup, per-user) and portable ZIP built and verified on GitHub Actions (windows-2022).
