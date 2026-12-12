# BrainMRI AI — Requirements Specification

Version: 1.0 · Date: 2026-12-10 · Status: approved for 0.1.0

## 1. Summary
Students and researchers who trained brain-MRI tumor classifiers need to demonstrate and inspect them without
notebooks or a GPU. BrainMRI AI is a Windows desktop application that runs the project's actual trained ConvNeXt V2
Tiny model (and a ResNet-50 baseline) on a single MRI slice, explains the prediction with Grad-CAM, keeps a local
history with PDF reports, and presents the genuine held-out evaluation results of both models.

## 2. Users and roles
| Role | Description | Key goals |
|---|---|---|
| Researcher / student | Owner of the trained models, presents the project | Run real inference, show explanations and honest metrics |
| Educator / reviewer | Evaluates the academic work | Inspect metrics, provenance, limitations |

Single local user; no accounts, no network services.

## 3. Scope
**In scope:** image selection and validation; ConvNeXt V2 Tiny inference (CPU, CUDA when available); class
probabilities and timing; Grad-CAM for any target class on both models; ResNet-50 comparison on the same image;
dataset-level metrics (accuracy, macro-F1, ROC-AUC OvR, confusion matrix, per-class metrics, ROC and training curves,
McNemar test) recomputed from the original per-image test predictions; local SQLite history; PDF reports; Windows
installer and portable package built and verified on a Windows CI runner.

**Out of scope:** retraining; DICOM/NIfTI volumes (2-D slices in PNG/JPEG/BMP only); clinical use; cloud sync;
automatic detection of whether an image is a brain MRI (impossible to guarantee; the UI says so).

## 4. Functional requirements
| ID | Requirement | Priority |
|---|---|---|
| FR-1 | Select an image (dialog or drag-and-drop), preview it, validate it (format, corruption, size, blank) with clear errors; never modify the original | Must |
| FR-2 | Reproduce the training preprocessing exactly (grayscale, centred zero-padding, Lanczos 256, resize 224, ImageNet normalisation) | Must |
| FR-3 | Load the actual trained ConvNeXt V2 Tiny checkpoint into its exact architecture with integrity verification | Must |
| FR-4 | Show predicted class, softmax scores for all four classes, preprocessing and inference time, active device | Must |
| FR-5 | Automatic device selection (CUDA if available, else CPU) with a user preference and visible indicator | Must |
| FR-6 | Grad-CAM on the real architecture for the predicted or any chosen class; overlay on the original image; adjustable opacity; save as PNG with model, predicted and target class | Must |
| FR-7 | Run the actual ResNet-50 checkpoint on the same image and compare both probability distributions, with caveats | Must |
| FR-8 | Display accuracy, macro-F1, ROC-AUC (OvR macro) and confusion matrix for both models, computed from the original test predictions, with sample count, class labels, split description and verification against the saved values | Must |
| FR-9 | Model-level comparison table with bootstrap CIs (from saved files, labelled) and McNemar test | Should |
| FR-10 | Dashboard: model status, evaluation KPIs, confusion matrix, comparison chart, recent analyses; separates historical evaluation from new predictions | Must |
| FR-11 | Local history (SQLite): list, search, filter, open, delete, delete all, storage usage, open data folder | Must |
| FR-12 | PDF report per analysis: app/model info, input reference, prediction and scores, Grad-CAM, date/time (from 0.3.1 one page, without the model-level metrics section and disclaimer, at the owner's request) | Must |
| FR-13 | Research-use limitations stated in About and the README (from 0.3.0 the owner removed the in-screen banner and, in 0.3.1, the report's disclaimer) | Must |
| FR-14 | Windows installer and portable ZIP built on a Windows runner, models verified to load in the packaged app, published as a GitHub release with SHA-256 checksums | Must |

## 5. Acceptance criteria
- **FR-1:** Given a PNG/JPG/JPEG/BMP file, when selected, then a preview and file details appear; given a corrupted,
  truncated, empty, < 32 px, blank, or GIF-disguised file, then a specific error appears and nothing crashes; the
  file's bytes and mtime are unchanged afterwards (`tests/test_preprocessing.py`).
- **FR-2:** The app's `to_gray`/`square_resize` are copied verbatim from the original training code (checked once
  during development: AST-identical, pixel-identical on 180 random images — recorded in the factory log, not an
  automated test); the 256→224 resize equals torchvision's evaluation transform (`tests/test_preprocessing.py`);
  re-running both models through the app pipeline on the 1,042 original test images reproduces every saved
  predicted label (`tests/test_dataset_verification.py`, run with the original cache).
- **FR-3:** Loading verifies size, SHA-256, `timm_name`, class order and a strict state_dict match; a corrupted or
  mismatched file is refused with a clear message (`tests/test_models.py`).
- **FR-4/5:** Probabilities sum to 1, the predicted class is the argmax, timing and device are shown; requesting CUDA
  without a GPU falls back to CPU with a notice.
- **FR-6:** Grad-CAM uses `stages[3]` (ConvNeXt V2, 768×7×7) / `layer4` (ResNet-50, 2048×7×7); maps are finite in
  [0, 1], change with the target class, hooks are removed afterwards, uniform maps are flagged; the overlay maps back
  onto the unpadded original geometry (`tests/test_gradcam.py`).
- **FR-7:** Both models' outputs are shown for the same image with an agreement indicator and the caveat text.
- **FR-8/9:** Recomputed metrics equal the saved `test_metrics.json` (accuracy, macro P/R/F1, AUC, confusion matrix,
  labels) and agree with scikit-learn; McNemar equals the saved result (`tests/test_evaluation.py`,
  `tests/test_metrics.py`).
- **FR-11:** Records survive restarts; delete removes rows and files; invalid rows and path traversal are rejected
  (`tests/test_history.py`).
- **FR-12:** The one-page PDF contains the prediction, the heatmap, the scores, the models and the case details, and
  no performance section or disclaimer (`tests/test_analysis_and_report.py`).
- **FR-14:** CI on `windows-2022` runs the test suite, builds the bundle, verifies resources, runs the packaged
  `--self-test` (models load, golden phantom outputs within 1e-4) and `--smoke-ui`, installs silently, self-tests the
  installed app, uninstalls, and publishes installer + ZIP + `SHA256SUMS.txt`, re-downloading and verifying them.

## 6. Non-functional requirements
| ID | Requirement | Target |
|---|---|---|
| NFR-1 | Platform | Windows 10/11 x64; no NVIDIA GPU required |
| NFR-2 | Responsiveness | All model/image/report work off the UI thread; models loaded once |
| NFR-3 | Layout | Minimum 1024×680; no clipping or horizontal scrolling up to 4K and 200 % scaling |
| NFR-4 | Performance (CPU) | Model load < 5 s; single-image inference < 1 s on a 4-core CPU |
| NFR-5 | Security / privacy | Fully offline; no pickle loading; data stays in `%LOCALAPPDATA%\BrainMRI-AI` |
| NFR-6 | Integrity | Model files verified by SHA-256 at every load |
| NFR-7 | Scientific integrity | No hardcoded or fabricated metrics; provenance and limitations shown |

## 7. Data inventory
| Entity | Personal/sensitive? | Storage location | Retention |
|---|---|---|---|
| Analysis record (file name, path, SHA-256, results) | Potentially (file names/paths may identify a person) | `%LOCALAPPDATA%\BrainMRI-AI\history.sqlite3` | Until deleted by the user |
| 256×256 grayscale model input + Grad-CAM overlay | Potentially (derived image) | `%LOCALAPPDATA%\BrainMRI-AI\analyses\NNNNNN\` | Until deleted |
| Logs | No image content | `%LOCALAPPDATA%\BrainMRI-AI\logs\` | Rotating, 4 × 2 MB |

## 8. External dependencies
| Dependency | Purpose | Access available? | Cost |
|---|---|---|---|
| Trained checkpoints (Google Drive `BrainMRI_Project`) | Model weights | Yes (shared by the owner) | Free |
| GitHub repository + Actions (windows-2022) | Source, CI build, releases | Yes | Free tier minutes (private repo) |

## 9. Feasibility and risks
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Preprocessing drift vs. training | Medium | High | Code copied verbatim, AST + pixel checks, full test-split reproduction |
| Weights license (CC BY-NC base weights, two datasets without license) | Certain | Medium | Owner decision recorded; non-commercial notice in installer and docs |
| Large installer (PyTorch + 206 MB weights) | Certain | Low | One-folder build, LZMA2 installer, CPU-only PyTorch |
| Out-of-distribution images | High | High | Persistent warnings; no claim the input is an MRI |

## 10. Assumptions
- Single 2-D slices are analysed; confidence = softmax score of the predicted class.
- The packaged build ships CPU PyTorch (CUDA builds are > 2 GB); CUDA is used automatically when running from
  source with a CUDA build of PyTorch.
- Version 0.1.0 (first release of a research tool).

## 11. Open questions
| Question | Blocking? | Proposed default | Answer |
|---|---|---|---|
| How to transfer checkpoints > 10 MB from Drive? | Yes | Temporary link sharing | Owner enabled link sharing on the folder |
| May trained weights be published? | Yes | Keep private | Owner: publish under CC BY-NC 4.0 (non-commercial) |
