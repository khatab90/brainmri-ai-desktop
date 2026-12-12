# BrainMRI AI — Architecture

Version 0.1.0 · 2026-12-10

## 1. Overview

A single-process Python desktop application. The UI (PySide6) never touches PyTorch directly: it calls
application services, which orchestrate a UI-independent core. Long-running work runs on a background worker
thread; results come back through Qt signals.

```
┌────────────────────────── Presentation (brainmri.ui) ──────────────────────────┐
│ MainWindow · sidebar · pages (New Analysis, Analysis workspace, History, Model  │
│ Comparison, Model Performance, Settings) · About · diagnostics · worker         │
└───────────────▲───────────────────────────────────────────────┬────────────────┘
                │ Qt signals (results / errors / progress)       │ calls
┌───────────────┴──────────── Services (brainmri.services) ──────▼────────────────┐
│ AnalysisService: open → analyze (both models) → Grad-CAM → save/reopen          │
│ report.write_pdf_report (QTextDocument → QPdfWriter)                            │
└───────▲──────────────────────────▲──────────────────────────▲──────────────────┘
        │                          │                          │
┌───────┴──────── Core (brainmri.core) ─────────────┐ ┌───────┴── Storage ───────┐
│ preprocessing  · models (registry, integrity)      │ │ HistoryStore (SQLite +    │
│ inference      · gradcam   · metrics · evaluation  │ │ per-analysis folder)      │
│ device         · labels    · visualization          │ └───────────────────────────┘
└────────────────────────────────────────────────────┘
Resources (read-only): models/*.safetensors + manifest.json, evaluation/* (original artifacts), icons
User data: %LOCALAPPDATA%\BrainMRI-AI\ (history.sqlite3, analyses\, logs\)
```

## 2. Technology stack

| Concern | Choice |
|---|---|
| Language / runtime | Python 3.13 (same as training) |
| Deep learning | PyTorch 2.14.1 (CPU wheels in the Windows build), torchvision 0.29.1, timm 1.0.31 (exact training version) |
| Weights format | safetensors (lossless conversion of the original `best.pt`) |
| UI | PySide6-Essentials 6.12 (Qt 6), matplotlib (QtAgg canvas) for charts, QtSvg icons |
| Storage | SQLite (stdlib `sqlite3`) |
| PDF | Qt `QTextDocument` + `QPdfWriter` (no extra dependency) |
| Packaging | PyInstaller 6 one-folder + Inno Setup 6 installer, built on GitHub Actions `windows-2022` |
| Dependency management | uv with `uv.lock` (Windows x64 + Linux x64 resolved) |

## 3. Components and interfaces

| Module | Responsibility | Key interface |
|---|---|---|
| `core.labels` | Class order (training order) and display names | `CLASSES`, `display_name()` |
| `core.preprocessing` | Validation; exact training preprocessing | `load_image(path) -> LoadedImage`, `to_model_input(gray256, size, mean, std)` |
| `core.model_specs` | Architecture tags, roles, Grad-CAM layers | `MODEL_SPECS`, `PRIMARY_KEY`, `BASELINE_KEY` |
| `core.models` | Manifest, SHA-256 check, metadata check, strict load, per-device cache | `ModelRegistry.get(key, device)` |
| `core.device` | CUDA/CPU selection | `resolve_device(pref) -> DeviceInfo` |
| `core.inference` | Softmax prediction, timing | `predict(model, gray256) -> Prediction` |
| `core.gradcam` | Hook-based Grad-CAM, geometry mapping, overlays | `compute_gradcam(model, gray256, target)` |
| `core.metrics` | Accuracy, P/R/F1, confusion matrix, ROC/AUC OvR, McNemar (NumPy) | `classification_metrics(y, probs, names)` |
| `core.evaluation` | Loads original artifacts, recomputes and cross-checks metrics | `load_evaluation_bundle(dir)` |
| `storage.history` | SQLite schema + migrations, files per analysis | `HistoryStore` |
| `services.analysis` | Workflow orchestration used by the UI | `AnalysisService` |
| `services.report` | PDF report | `write_pdf_report(path, result, service)` |
| `selftest` | Headless verification of a build | `--self-test out.json` |
| `ui.*` | Windows, pages, widgets, theme, background worker | `__main__.main()` |

### Preprocessing (identical to training)

1. Decode, EXIF-orient, convert to 8-bit grayscale (`to_gray`: 16-bit → 0.5/99.5 percentile window; alpha
   composited on black; colour → luminance, flagged).
2. Centre on a black square canvas of side max(w, h); Lanczos-resize to 256×256 (`square_resize`) — this is
   exactly the `cache_256.zip` representation the models were trained and evaluated on.
3. `torchvision.transforms.v2.Resize(224, antialias=True)` on the uint8 tensor.
4. ÷255, replicate to 3 channels, normalise with the checkpoint's mean/std (ImageNet).

### Grad-CAM

Forward hook on the target layer stores activations A and registers a tensor hook for ∂y_c/∂A. Weights are
spatial means of the gradients; map = ReLU(Σ_c w_c A_c), bilinearly upsampled to 224 px, min-max normalised;
all-zero maps are flagged as uniform. Target layers: ConvNeXt V2 `stages[3]` (768×7×7), ResNet-50 `layer4`
(2048×7×7) — the same layers as the original project. To overlay on the original image the map is scaled to the
padded square and the padding is cropped away.

## 4. Data model

`analyses` table (schema version 1, `schema_version` table drives migrations): id, created_at (UTC ISO 8601),
image_name, image_path (reference only), image_sha256, image_width/height, primary_model, predicted_class
(CHECK in the 4 classes), confidence (CHECK 0–1), device, inference_ms, predictions (JSON of both models),
warnings (JSON), gradcam_target, gradcam_file, input_file, note. Indexes on created_at and predicted_class.
Each analysis has a folder `analyses/NNNNNN/` with `input_256.png` (lossless model input, so a reopened analysis
is re-explained exactly) and the Grad-CAM overlay PNG. Original images are never copied.

## 5. Security model

- Fully offline; no network calls (`HF_HUB_OFFLINE=1`, `pretrained=False`); no telemetry.
- The original `.pt` checkpoints are pickles that require `weights_only=False` (arbitrary code execution); the app
  never unpickles. Weights are stored as safetensors and verified by size + SHA-256 + metadata before loading.
- Untrusted input = user-selected images: extension allow-list; only the PNG, JPEG and BMP decoders may run
  (`Image.open(formats=...)`, so a disguised TIFF/EPS/... never reaches another decoder); 64 MB file limit,
  25 MP and 8,192 px-per-side limits (decompression bombs, bounded padding); `verify()` before `load()`.
- File names and error messages are untrusted text: escaped before they enter rich-text labels; dialogs and
  notices render plain text; labels never open links.
- The Grad-CAM upsampling to the original resolution is separable, so memory stays proportional to the image.
- SQLite access uses parameters only; LIKE wildcards are escaped; file names inside analysis folders are
  validated against path traversal.
- Data stays in the user's profile directory (see README "Data stored on your computer"); log lines identify
  images by a SHA-256 prefix, and only error messages about unreadable files contain a file name.
- `tools/convert_checkpoint.py` (maintainer only) unpickles a checkpoint only if its SHA-256 matches the
  manifest, unless `--new-checkpoint` is given.
- CI: third-party actions pinned to commit SHAs, `persist-credentials: false`, tag names passed through the
  environment, release job is the only one with `contents: write`.

## 6. Cross-cutting concerns

- **Errors:** domain errors (`BrainMRIError` subclasses) carry user-presentable messages; unexpected exceptions are
  logged with traceback and shown with the log location; a global `sys.excepthook` catches the rest.
- **Logging:** rotating file `logs/brainmri.log` (2 MB × 4) plus stderr when present.
- **Threading:** a single background worker thread executes torch work sequentially (models are not re-entrant);
  the registry is lock-protected; workers are stopped and joined on exit.
- **Configuration:** `BRAINMRI_DATA_DIR`, `BRAINMRI_MODELS_DIR`, `BRAINMRI_RESOURCES_DIR` (testing/portable use);
  device preference persisted with `QSettings`.

## 7. Testing strategy

| Layer | Tests |
|---|---|
| Unit | preprocessing/validation, metrics vs scikit-learn & SciPy, history store, Grad-CAM geometry, mock-model Grad-CAM (labelled mock) |
| Integration (real weights) | strict loading, metadata, integrity failures, inference shape/probabilities, golden phantom outputs, Grad-CAM on both architectures, analysis→save→reopen, PDF content, self-test |
| Dataset reproduction | re-run both models on the 1,042 original test images (needs the private cache; run in the factory session) |
| UI (pytest-qt) | navigation, layouts at minimum size, full workflow, invalid input |
| Packaged app (Windows CI) | bundle verification, `--self-test` with golden comparison, `--smoke-ui` screenshots, silent install/uninstall |

## 8. Build, packaging, and deployment

`tools/assemble_models.py` rebuilds the model files from `models/parts/` (45 MB parts, because GitHub rejects
files > 100 MB) and verifies their SHA-256. `.github/workflows/windows.yml` on `windows-2022`: `uv sync --frozen`,
ruff, pytest, PyInstaller (`packaging/brainmri.spec`), license collection, bundle verification, packaged self-test
and UI smoke test, Inno Setup installer, silent install + self-test + uninstall, portable ZIP, `SHA256SUMS.txt`.
On a `v*` tag a second job verifies the checksums, publishes the GitHub release and re-downloads every asset to
verify it again.

## 9. Architecture decision records

### ADR-1: Python + PySide6 + PyTorch
The models are PyTorch/timm; reproducing inference faithfully requires the same framework and library versions.
PySide6 gives native Windows widgets, high-DPI support and Qt's PDF/SVG engines without extra dependencies.
Alternatives (ONNX Runtime + .NET/Tauri) would add a conversion step whose numerics must be re-validated and would
make Grad-CAM (needs gradients) much harder. Cost: a larger installer.

### ADR-2: Exact training versions (Python 3.13, torch 2.14.1, timm 1.0.31)
Same versions as `outputs/logs/environment.json` of the training run, to remove library drift as a variable.

### ADR-3: safetensors instead of the original pickled checkpoints
`best.pt` requires `torch.load(weights_only=False)` (it contains numpy scalars), which can execute code. The
state_dicts were converted losslessly (bit-identical round trip for all 200 / 320 tensors) with the metadata
(timm tag, classes, mean/std, image size, epoch, split hash, original checkpoint SHA-256) in the safetensors header.

### ADR-4: Model files in Git as < 50 MB parts
The ConvNeXt file is 111.5 MB (> GitHub's 100 MB limit). Splitting into parts keeps the repository self-contained
(the CI build needs no external storage or secrets) without Git LFS quotas. `assemble_models.py` verifies SHA-256.

### ADR-5: Metrics recomputed from the original per-image test predictions
The application ships the original `test_predictions.csv` (softmax per test image) instead of dataset images and
recomputes all metrics at runtime with a NumPy implementation validated against scikit-learn, cross-checking them
against the saved `test_metrics.json`. The predictions themselves were reproduced from the bundled weights on the
original test images (1,042/1,042 identical labels, identical confusion matrices) in the factory session. Bootstrap
CIs are displayed from the saved files and labelled as such. scikit-learn/SciPy (~150 MB) are not bundled.

### ADR-6: FP32 inference
The original evaluation used FP16 autocast on a T4. The app uses FP32 (CPU-friendly, more precise). Measured
effect on the test set: identical predicted labels; mean |Δp| 4e-5 (ConvNeXt) and 3e-4 (ResNet-50). Emulating FP16
autocast reduces the ResNet-50 maximum deviation from 5.5e-2 to 2.6e-3, confirming precision as the only source.

### ADR-7: CPU PyTorch in the Windows build; CUDA when available from source
CUDA-enabled PyTorch adds > 2 GB. The app detects CUDA at runtime and uses it when present (from-source installs
with a CUDA build); the packaged build runs on any x64 CPU.

### ADR-8: PyInstaller one-folder + Inno Setup
One-folder starts faster and is more robust than one-file (no extraction of ~1 GB to a temp dir) and keeps the
LGPL Qt libraries replaceable. Inno Setup provides a per-user installer (no admin rights) with uninstaller.

### ADR-9: Local SQLite history storing only derived 256 px inputs
Enables exact reopening/re-explaining while avoiding copies of large original images; originals are referenced by
path and SHA-256 (full-resolution overlays are used only if the original still exists unchanged).

### ADR-10: Fixed application layout with internal scroll areas (0.2.0)
In 0.1.0 every page was one tall `QScrollArea`, so the whole page (title and actions included) scrolled like a web
page. From 0.2.0 the window has a fixed frame: menu bar, sidebar, a per-page header bar (title, subtitle, page
actions) and the status bar never move. Each page arranges its content to fill the space left by the window and
splits dense content into tabs (`QTabWidget`) or a collapsible "Details" section. Scrolling exists only inside
the elements that need it: tables (History), lists (recent analyses), side panels with long text
(`ScrollPanel`) and long tab contents. Images and charts take the remaining space instead of a height derived
from their width, keeping their aspect ratio when painted. A page-level scroll area remains only as a fallback
for windows smaller than the page's minimum size (e.g. 1024 × 680 at 150 % scaling); the UI tests and the
smoke run assert that it does not scroll at 1024 × 680, 1366 × 768 and 1920 × 1080.
Alternatives rejected: fixed pixel heights (break when the window or DPI changes); smaller fonts to make
content fit (hurts readability).

### ADR-11: Plain-language interface; technical details only in developer diagnostics (0.3.0)
Users of the application are interested in the result, how sure it is and whether it can be trusted, not in model
architectures or training runs. From 0.3.0 every user-facing surface (screens, tooltips, status messages, the PDF
report, saved heatmap images) uses plain terms: "Heatmap" for Grad-CAM, "Confidence" for the softmax probability,
"Second opinion" for the baseline model, "groups" for classes, "analysis engine" for the models. A shared glossary
of forbidden technical terms (`ui.text.TECHNICAL_TERMS`) is checked by the UI tests and by the packaged smoke run
on every page, the About dialog, the sidebar and the report. Internally nothing changed: the model keys, metadata,
SHA-256 checks, evaluation bundle and history records are the same, and log files keep full technical detail.
The complete technical evaluation (the former Evaluation metrics and Model comparison pages plus model, checksum,
training and dataset information) is kept in a diagnostics window opened with `Ctrl+Shift+D`; it is not in the
menus. The CC BY-NC 4.0 attribution of the model files remains in `MODEL_LICENSE.md` and in the bundled
`licenses` folder, and About names the licence of the analysis model files without technical detail.
Navigation is reduced to four destinations (New Analysis, Analysis History, Model Performance, Settings); the
analysis result, heatmap and second opinion are one workspace page reached after an analysis or from History.
Colours: the brief's palette (navy #123B50, teal #168C91, clinical white #F4F8FA, text #263746) with two
contrast adjustments: buttons with white text use the darker teal #127B80 (5.0:1; #168C91 gives 4.0:1) and
secondary text uses #657389 instead of #718096 (4.5:1 instead of 3.8:1 on the page background).
Alternatives rejected: a "simple / expert" toggle (doubles the UI surface to test); removing the second model
(it gives a useful agreement signal and the brief keeps the models unchanged).

### ADR-12: Model Comparison screen and optional choice of the main model (0.3.0)
After reviewing ADR-11 the owner asked for the comparison of both models back (it is suitable for presenting the
work) and for the choice of model to be optional. Model names are therefore shown again (screens, report, saved
heatmap images); the remaining technical terms stay off the ordinary screens (`TECHNICAL_TERMS` no longer lists
the two model names). **Model Comparison** is a navigation destination and is exempt from the glossary check:
it uses standard metric names (accuracy, F1, ROC-AUC, McNemar). The main model is a persisted setting
(`analysis/main_model`, default ConvNeXt V2 Tiny, validated against the known keys). Both models still analyse
every image; `AnalysisResult.main_key` only decides which prediction is the result, which heatmap is computed
first, what is saved as the record's model (the existing `primary_model` column, so no schema change) and what
the report and Model Performance show. Switching the main model on an open analysis is instant (no new inference)
and does not alter saved records. If the chosen model failed to load, the other one is used.
Alternative rejected: running only the chosen model (would make the second opinion and the comparison
unavailable, and records without the primary model would break the existing invariant).

### ADR-13: Final interface polish requested by the owner (0.3.0)
The owner reviewed the screens and asked for a quieter window: no underlined menu titles, no test-set figures on
Model Comparison ("what would a user do with training information"), a plain history without images, the version
only in Settings, no "Not a diagnosis" banner and no licences in the application (it is an academic project).
Decisions: the menu bar is removed rather than restyled — every command already had a button on its screen, so
the menu only duplicated them; the shortcuts (`Ctrl+O`, `Ctrl+Enter`, `Ctrl+S`, `Ctrl+E`, `Ctrl+1`…`Ctrl+5`,
`F1`, `Ctrl+Q`, `Ctrl+Shift+D`) are window actions. Model Comparison shows only the current image (results,
agreement, score chart); test-set metrics stay on Model Performance and the full comparison, McNemar included,
in the diagnostics window, so the screen is no longer exempt from the technical-terms check (this supersedes the
exemption in ADR-12). History is a plain table; the Model column hides on narrow windows (the model is then named
in the result's tooltip). The result screen drops its banner; the limitations remain in About, the PDF report keeps
its disclaimer (it leaves the application) and New Analysis keeps a one-line note. Licence texts are not shown in
the application but still ship in the `licenses` folder of every build and in the repository, because the
third-party licences (for example Qt's LGPL) and the CC BY-NC 4.0 attribution of the model files require them to
accompany the software. Status chips had lost their background to the more specific `QFrame[card] QLabel` rule;
their selectors are now as specific and come later. The confusion-matrix colours follow the palette. Model Performance replaces the comparison's test table: a
header switch shows either model's figures (starting on, and following, the main model), and the notes on what the
figures mean are a collapsed section without warning icons. The developer named in About, `LICENSE` and the
installer is Khatab Ahmed.

### ADR-14: Automatic history, no status bar, one-page report, taskbar identity (0.3.1)
The owner found Analysis History empty after several analyses: saving required a separate click. Every analysis
is now saved in the same background task that produces it (`AppController.analyze` → `AnalysisService.save`);
a save failure is reported and leaves the result open with a **Save to history** button, which is otherwise
hidden. The status bar was removed at the owner's request: its messages either repeated what the screen shows
(engine state, "analysis complete") or confirmed an action; activity is now shown in the sidebar's status area
(a "Working…" state and an indeterminate line) and confirmations as a transient notice (`widgets.toast`) that
never takes clicks or focus. The PDF report was reduced to one page without the overall-performance section and
the disclaimer box, also at the owner's request; the limitations stay in About and the README.
Taskbar: Qt registers its window class with `IDI_ICON1` from the executable or else the generic Windows icon, and
PyInstaller stores the icon as resource 1, so the taskbar could show the generic icon. The packaged app now puts
the executable's icon on the main window and its class (`ui.winshell`), uses a version-independent
AppUserModelID (`BrainMRI-AI`) so pinned buttons survive updates, and the installer's shortcuts carry the same ID
so the running window and the shortcut are one taskbar item. The Windows smoke run asserts the process ID and
that the window and class icons are not the generic one; the installer job asserts the shortcut's ID.
