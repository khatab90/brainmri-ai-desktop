# BrainMRI AI

> **Research and education use only — not a medical device.** BrainMRI AI has not been clinically validated.
> Its outputs are predictions of machine-learning models, not diagnoses, and must not be used to make clinical
> decisions. Confidence scores are not calibrated clinical probabilities, and Grad-CAM maps do not prove what a
> model "looked at". The models can fail on images from other scanners, protocols or populations, and on images
> that are not axial brain MRI slices — the application cannot detect that.

BrainMRI AI is a Windows desktop application that classifies a 2-D brain MRI slice as **glioma**,
**meningioma**, **no tumor** or **pituitary tumor**. It runs the project's fine-tuned **ConvNeXt V2 Tiny**
model (primary) next to a fine-tuned **ResNet-50** baseline (shown as the "second opinion"), explains predictions
with **Grad-CAM** heatmaps, and shows how the analysis performed on its original held-out test set. Everything
runs locally; no image or result leaves the computer.

## Download

Get the installer or the portable ZIP from the [latest release](../../releases/latest).

| File | For |
|---|---|
| `BrainMRI-AI-<version>-win64-setup.exe` | Windows 10/11 x64, per-user install (no administrator rights) |
| `BrainMRI-AI-<version>-win64-portable.zip` | Unzip anywhere and run `BrainMRI-AI\BrainMRI-AI.exe` |
| `SHA256SUMS.txt` | SHA-256 checksums: `Get-FileHash <file> -Algorithm SHA256` in PowerShell |

The installer is not code-signed, so SmartScreen may warn on first start (**More info → Run anyway**).

## Features

- **New Analysis** (the start screen) — drag a PNG, JPEG or BMP slice onto the drop zone or use **Browse Files**.
  The file is validated (format, size, decoding) and only read, never modified. The latest saved analyses are
  listed next to it.
- **Analysis workspace** — the image with an **Image / Heatmap / Side by side** switch, the result and its
  confidence, scores for all four groups, and a **second opinion**: whether the other model agrees. The heatmap
  can be shown for either model and any group, with adjustable opacity, and saved as PNG.
- **Model choice (optional)** — ConvNeXt V2 Tiny is the recommended main model. ResNet-50 can be chosen instead
  in New Analysis (Model), or with **Use as main result** / **Use as main model**; both models always analyse
  the image, and the choice is saved with each analysis.
- **Model Comparison** — both models side by side on the current image: each model's result and confidence,
  which one gives the main result, whether they agree, and both models' scores for every group.
- **Analysis History** — saved analyses in a local SQLite database, shown as a plain table (date, file name,
  result, confidence, model, second opinion, original file) with search, result filter, PDF export and deletion;
  original images that were moved or deleted are reported as missing.
- **Model Performance** — how either model (switch in the header) performed on the 1,042 held-out test images,
  in plain language:
  overall accuracy with its 95 % range, results by group and where mistakes happened, plus what the figures do
  not show. All values are recomputed from the stored per-image results at start-up and checked against the
  saved evaluation.
- **Settings** — where images are processed (the CPU / graphics card choice appears only when an NVIDIA card
  can be used), the data and log locations, and the application version with **About**.
- **PDF report** — a one-page report: result and confidence, second-opinion agreement, image and heatmap, scores
  for all groups and the case details.
- The screens use plain language and do not show training details. Developers open the full technical evaluation
  (per-model metrics, ROC curves, training curves, checksums, datasets) with `Ctrl+Shift+D`.
- Every analysis is saved to **Analysis History** automatically.
- The window layout is fixed: sidebar and page header stay in place (there is no menu bar or status bar; activity
  shows in the sidebar's status area), and every primary screen fits
  1366 × 768 without scrolling (checked from 1024 × 680 up to 1920 × 1080).
- CUDA is used automatically when a CUDA build of PyTorch and an NVIDIA GPU are available; otherwise the CPU.
  The packaged Windows build contains CPU PyTorch (see [Limitations](#limitations)).

## Models and their evaluation

| | ConvNeXt V2 Tiny (primary) | ResNet-50 (baseline) |
|---|---|---|
| Architecture (`timm`) | `convnextv2_tiny.fcmae_ft_in22k_in1k` | `resnet50.tv2_in1k` |
| Selected epoch (best validation macro-F1) | 9 | 30 |
| Test accuracy | 0.9808 | 0.9818 |
| Test macro F1 | 0.9808 | 0.9826 |
| Test ROC-AUC (OvR, macro) | 0.9962 | 0.9951 |

These numbers come from the original training project's held-out test split (n = 1,042; stratified group split
after duplicate and near-duplicate removal). The application recomputes them at start-up from the bundled
per-image predictions and shows whether they match the saved values. The two models are not significantly
different on this test set (exact McNemar test, 9 vs 10 discordant images, p = 1). The test set comes from the
same public datasets as the training data, so these scores do not show how the models behave on other data.

Model input: grayscale, zero-padded to a square, Lanczos-resized to 256 px, resized to 224 px, replicated to three
channels and ImageNet-normalized — identical to training. Inference runs in FP32.

## Installation and use

1. Run the installer (or unzip the portable package). The installer adds a **BrainMRI AI** shortcut to the
   desktop and the Start menu (the desktop shortcut can be unticked during installation).
2. Start **BrainMRI AI**; it opens on **New Analysis**. The sidebar shows **Ready** after a few seconds.
3. Drag an image onto the drop zone or click **Browse Files**, then **Analyze image**.
4. Review the result, the heatmap and the second opinion; it is already saved in **Analysis History**.
   **Export report** writes a PDF.

Keyboard: `Ctrl+O` open image, `Ctrl+Enter` analyze, `Ctrl+S` save to history (only needed if automatic saving failed), `Ctrl+E` export report,
`Ctrl+1` … `Ctrl+5` switch screens, `F1` About, `Ctrl+Q` quit, `Ctrl+Shift+D` developer diagnostics.
There is no menu bar: every command is also a button on its screen.

### Data stored on your computer

| What | Where (default) |
|---|---|
| History database (file name and path of the original image, its SHA-256, size, predictions, device, timings) | `%LOCALAPPDATA%\BrainMRI-AI\history.sqlite3` |
| Per saved analysis: the 256 × 256 model input and the Grad-CAM overlay (PNG) | `%LOCALAPPDATA%\BrainMRI-AI\analyses\NNNNNN\` |
| Settings (device preference, window position, last folder) | `%LOCALAPPDATA%\BrainMRI-AI\settings.ini` |
| Log files: events, timings and errors, no image content; an error message can name a file that could not be read (4 × 2 MB rotation) | `%LOCALAPPDATA%\BrainMRI-AI\logs\` |

Original images are referenced, not copied. **History → Delete all** removes every saved analysis; uninstalling
leaves this folder in place so that history survives upgrades — delete it to remove all data. Nothing is sent over
the network: the application makes no network connections.

## Configuration

No configuration is required. Optional environment variables (for portable use, testing or development):

| Variable | Description |
|---|---|
| `BRAINMRI_DATA_DIR` | Folder for history, settings and logs (default `%LOCALAPPDATA%\BrainMRI-AI`) |
| `BRAINMRI_MODELS_DIR` | Folder with the `.safetensors` model files and `manifest.json` |
| `BRAINMRI_RESOURCES_DIR` | Folder with all bundled resources (models, evaluation, icons) |

Command line: `BrainMRI-AI.exe --version`, `--self-test [OUT.json]` (headless check of both models, Grad-CAM,
evaluation files, history and PDF), `--smoke-ui OUTDIR` (automated UI run with screenshots).

## Run, test and build from source

Requirements: Python 3.13 and [uv](https://docs.astral.sh/uv/). Dependencies are pinned in `uv.lock`.

```bash
python tools/assemble_models.py     # join models/parts into the .safetensors files and verify their SHA-256
uv sync --frozen                    # runtime + development dependencies (CPU PyTorch)
uv run python -m brainmri           # start the application
uv run pytest                       # unit, integration and UI tests (real models, headless Qt)
uv run ruff check src tests tools packaging
```

To use an NVIDIA GPU from source, replace `torch`/`torchvision` in the environment with the CUDA builds of the
same versions from <https://pytorch.org>; the application selects CUDA automatically.

Windows package (as built by `.github/workflows/windows.yml` on `windows-2022`):

```powershell
uv sync --frozen --group build
uv run pyinstaller packaging/brainmri.spec --noconfirm
uv run python packaging/collect_licenses.py dist/BrainMRI-AI/licenses
uv run python packaging/verify_bundle.py dist/BrainMRI-AI
ISCC.exe /DAppVersion=0.3.0 /DSourceDir=dist\BrainMRI-AI /DOutputDir=release packaging\installer.iss
```

The CI workflow additionally runs the self-test and UI smoke test on the packaged executable, installs and
uninstalls the installer silently (checking that the desktop shortcut is created and removed), and on a `v*` tag publishes the release with SHA-256 checksums.

Project layout: `src/brainmri/core` (preprocessing, models, inference, Grad-CAM, metrics), `services` (analysis,
PDF reports), `storage` (SQLite history), `ui` (PySide6), `resources` (model manifest, evaluation files, icons);
`tools/` maintainer scripts; `packaging/` build files. See [docs/architecture.md](docs/architecture.md).

## Limitations

- Trained and tested on public Kaggle datasets without patient identifiers: slices of one patient may appear in
  different splits, so test scores may be optimistic compared with a patient-level split. Labels come from dataset
  folder names. Part of the "no tumor" images come from other collections and scanners, so a model can learn
  acquisition differences instead of pathology.
- One 2-D slice per analysis; PNG, JPEG and BMP only (no DICOM or NIfTI). Images up to 8,192 px per side and
  25 megapixels.
- The packaged Windows build runs on the CPU only; GPU inference needs a from-source install with CUDA PyTorch.
  The CUDA path is not exercised by the automated tests.
- The installer and executable are not code-signed.

## License

- **Application source code:** MIT — see [LICENSE](LICENSE).
- **Model weights** (`models/parts/`, bundled in the Windows build): **CC BY-NC 4.0, non-commercial use only** —
  see [MODEL_LICENSE.md](MODEL_LICENSE.md) for attribution, the training data and its licensing.
- **Third-party components** (PyTorch, Qt for Python under LGPL-3.0, and others): see
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the full texts ship in the `licenses` folder of the build.
