# Third-party notices

The Windows build bundles the following runtime components (exact versions are pinned in `uv.lock`).
Their full license texts are copied into the `licenses/` folder of the installation by
`packaging/collect_licenses.py`, with an index in `licenses/INDEX.md`.

| Component | License |
|---|---|
| Python 3.13 runtime | PSF License 2.0 |
| PyTorch (`torch`, CPU build) | BSD-3-Clause style (PyTorch license) with bundled Apache-2.0 / MIT / BSL-1.0 components |
| torchvision | BSD-3-Clause |
| timm (PyTorch Image Models) | Apache-2.0 |
| safetensors, huggingface_hub, hf-xet | Apache-2.0 |
| Qt for Python (PySide6-Essentials, shiboken6) and Qt 6 libraries | LGPL-3.0 (used under LGPL-3.0) |
| matplotlib | matplotlib license (PSF-based, BSD-compatible) |
| NumPy | BSD-3-Clause (with 0BSD, MIT, Zlib, CC0 components) |
| Pillow | MIT-CMU (HPND) |
| contourpy, cycler, kiwisolver, fsspec, networkx, sympy, mpmath, Jinja2, MarkupSafe, click, idna, cloudpickle, httpx2/httpcore2 | BSD |
| fonttools, pyparsing, PyYAML, filelock, anyio, h11, narwhals, truststore | MIT |
| packaging | Apache-2.0 OR BSD-2-Clause |
| tqdm | MPL-2.0 AND MIT (unmodified; source: <https://pypi.org/project/tqdm/>) |
| typing_extensions | PSF-2.0 |

## Qt / PySide6 (LGPL-3.0)

BrainMRI AI uses Qt for Python and the Qt libraries under the GNU Lesser General Public License v3.0. The
application is distributed as a one-folder build in which the Qt and PySide6 libraries are separate, unmodified
shared libraries (`_internal/PySide6/`), so they can be replaced with compatible versions. The corresponding
source code is available from <https://download.qt.io/official_releases/QtForPython/> and
<https://code.qt.io/>. The LGPL-3.0 text is included in `licenses/PySide6_Essentials-*`.

## Model weights

See `MODEL_LICENSE.md` (CC BY-NC 4.0, non-commercial).
