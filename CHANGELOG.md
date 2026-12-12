# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.3.1] - 2026-12-12

### Fixed
- **Analysis History stayed empty** unless "Save to history" was clicked after each analysis. Every analysis is now
  saved to the history automatically; a short notice confirms it ("Saved to history as analysis #12"). If saving
  fails the result is still shown, the reason is reported and a **Save to history** button (`Ctrl+S`) appears to
  retry.
- **Generic icon on the Windows taskbar.** The app now uses one fixed taskbar identity (AppUserModelID
  `BrainMRI-AI`, no longer including the version), the installer's Start menu and desktop shortcuts carry the same
  identity, and the packaged app gives its window and window class the icon embedded in the executable (Qt
  otherwise registers its windows with the generic Windows icon). The Windows build checks this in the smoke run
  and checks the shortcut's identity after installation.

### Changed
- **PDF report** redesigned as one page: a header with the analysis number and date, a result card with the
  second opinion beside it, the image and heatmap side by side, score bars for all groups and the case details.
  The "Overall performance" section and the disclaimer box were removed at the owner's request.
- **No status bar.** Background work shows as "Working…" with a slim activity line in the sidebar's status
  area; confirmations (saved, report exported, heatmap image saved, deleted) appear briefly as a notice over the
  bottom of the screen.

## [0.3.0] - 2026-12-11

### Changed
- New visual identity: navy sidebar, clinical white surfaces and a teal accent used only for the main action and
  selection; flat icons and a new application icon. Body text, secondary text and buttons have at least 4.5:1
  contrast (WCAG AA).
- Five destinations instead of nine: **New Analysis** (the start screen), **Analysis History**, **Model
  Comparison**, **Model Performance** and **Settings**.
- New Analysis is a single intake screen: a large drop zone with **Browse Files**, the file check, an always-visible
  **Analyze image** button, the most recent saved analyses and short guidance.
- One analysis workspace replaces Results and Explainability: the image with an Image / Heatmap / Side by side
  switch, the result and confidence, scores for all groups, whether the second model agrees, and the export and
  save actions.
- Plain language everywhere the user looks — screens, status messages, tooltips, the PDF report and saved heatmap
  images: "Heatmap" instead of Grad-CAM, "Confidence", "Second opinion", "groups". Epochs, checksums, datasets,
  layers and other technical details are no longer shown; developers open them with `Ctrl+Shift+D` (diagnostics
  window with the full per-model evaluation, training curves and model files).
- **Model choice (optional):** ConvNeXt V2 Tiny is the recommended main model; the user may choose ResNet-50
  instead in New Analysis, with **Use as main result** in the workspace or on Model Comparison. Both models
  always analyse the image; the main one gives the result, the other is the second opinion. The choice is saved
  with each analysis (the history's existing model field) and named in the report.
- **Model Comparison** screen for presentations: both models' results for the current image side by side, which
  one gives the main result, whether they agree, and both models' scores for every group in one chart. Test-set
  figures are not repeated there; they stay on Model Performance.
- **Analysis History** is a plain table — date, file name, result, confidence, model, second opinion and whether
  the original file is still there — without thumbnails or an image preview.
- Model Performance explains the held-out test results in plain terms: overall accuracy with its 95 % range,
  correct results, results by group, where mistakes happened, and what the figures do and do not mean (a collapsed
  section without warning icons). A switch in the header shows either model; it starts on the main model. The
  figures are still recomputed from the stored per-image results and checked at start-up.
- The PDF report contains the result, scores, second-opinion agreement, the image and heatmap, overall performance
  (labelled as not being about the analysed image) and the disclaimer.
- No menu bar: every command is a button on its screen, and the keyboard shortcuts still work everywhere.
- The result screen no longer shows a "Not a diagnosis" banner. The intended use and limitations are in About,
  the PDF report keeps its disclaimer and New Analysis keeps a one-line note.
- Settings reduced to processing, data and log locations and the application version with **About**; the version
  is no longer shown in the sidebar or on the start-up screen. Licence texts are no longer shown in the
  application: they ship in the installation's `licenses` folder and in the repository. The processor / graphics
  card choice appears only when an NVIDIA graphics card can actually be used; the Windows installer build always
  analyses on the CPU and says so in plain words.
- About names the developer, Khatab Ahmed (also the copyright holder in `LICENSE` and the installer's publisher).
- Status chips (for example "Agrees", "Main result") have their coloured background again, and the "Where mistakes
  happened" chart uses the application's teal and navy colours.
- Every primary screen fits 1366 × 768 without scrolling; checked from 1024 × 680 to 1920 × 1080.

### Added
- The installer creates a desktop shortcut by default (it can be unticked during installation); the Windows build
  checks that the shortcut is created and removed again on uninstall.
- Tests that no screen, tooltip, shortcut or the report shows training or technical details, and tests of the
  model choice (switching, saving, reopening, report).

### Unchanged
- Models, preprocessing, predictions, heatmap computation, evaluation values and the history database. Saved
  analyses from 0.1.0 and 0.2.0 open as before.

## [0.2.0] - 2026-12-10

### Changed
- Fixed application layout: the sidebar, each page's header bar (title and main actions) and the status bar stay
  in place, and every page fits the window. Long content scrolls inside its own panel, table or tab instead of the
  whole page; a page only scrolls as a whole if the window is smaller than its minimum size. Verified with no
  page-level scrolling at 1024 × 680 (the minimum window), 1366 × 768 and 1920 × 1080.
- Dashboard simplified to a summary: saved analyses, last analysis, models ready, primary test accuracy, recent
  analyses with thumbnails and saved analyses by result. Checksums, load times and training details moved to
  Evaluation and About.
- New Analysis: two columns — a large preview and an "Image check" panel with file details, a step-by-step status
  (image selected, file checked, models ready, analysis) and an always-visible **Analyze image** button.
- Results: the image is shown large with an **MRI image / Grad-CAM** switch; the predicted class, confidence,
  a not-a-diagnosis notice and the class probabilities come first; processing details are in a collapsible
  "Analysis details" section. **Save to history** and **Export PDF** are in the page header.
- Explainability: model, target class and opacity on one toolbar row; original and overlay side by side,
  filling the available space with the aspect ratio kept; details and interpretation notes are collapsible.
- Model comparison and Evaluation metrics organised in tabs (This image / Test set; Overview, Confusion matrix,
  ROC curves, Training, Verification, Data & limits). The model selector of the Evaluation page is in its header.
  The confusion-matrix colour bar stays next to the matrix. No metric values changed.
- History: thumbnails from the stored model input, a result column, an **Original file** column that reports
  originals that were moved or deleted as **Missing** (with an explanation; the analysis can still be opened),
  and a details panel for the selected analysis. No data is changed or removed.
- About split into **Overview** (name, version, developer, purpose, licensing, disclaimer) and **Research
  information** (models, checksums, training summary, datasets).
- Larger base font (14 px body text) and a consistent header, card, tab and button hierarchy.

### Added
- **Settings** page (inference device, log/data/settings file locations); `Ctrl+1` … `Ctrl+9` switch pages.
- UI tests for the fixed layout at three window sizes (all pages and tabs), main buttons visible, history
  thumbnails and missing originals; the packaged smoke run checks the same and screenshots every page and tab at
  1920 × 1080, 1366 × 768 and the minimum size.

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
