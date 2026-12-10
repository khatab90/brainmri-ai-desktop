# Third-party notices

The Windows build bundles the Python runtime and the runtime dependencies of BrainMRI AI (exact versions are
pinned in `uv.lock`). `packaging/collect_licenses.py` derives that set from the project's dependency graph and
copies every component's license files into the `licenses/` folder of the installation, with an index in
`licenses/INDEX.md`; the build fails if a component has no license text.

| Component | License |
|---|---|
| Python 3.13 runtime | PSF-2.0 |
| PyTorch (`torch`, CPU build) | BSD-3-Clause style PyTorch license, with bundled Apache-2.0, Apache-2.0 WITH LLVM-exception, BSD-2-Clause, BSL-1.0 and MIT components |
| torchvision | BSD-3-Clause (text in `packaging/third_party/torchvision-BSD-3-Clause.txt`; the wheel ships none) |
| timm (PyTorch Image Models) | Apache-2.0 |
| safetensors, huggingface_hub, hf-xet, tzdata | Apache-2.0 |
| Qt for Python (PySide6-Essentials, shiboken6) and the Qt 6 libraries | LGPL-3.0 (used under LGPL-3.0; see below) |
| matplotlib | Matplotlib license (PSF-based, BSD-compatible) |
| NumPy | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| Pillow | MIT-CMU (HPND) |
| contourpy, cycler, kiwisolver, click, fsspec, httpx2, httpcore2, idna, Jinja2, MarkupSafe, mpmath, networkx, python-dateutil, sympy | BSD |
| anyio, filelock, fonttools, h11, pyparsing, PyYAML, setuptools, truststore, colorama (Windows) | MIT / BSD-3-Clause (colorama) |
| packaging | Apache-2.0 OR BSD-2-Clause |
| tqdm | MPL-2.0 AND MIT (unmodified; source: <https://pypi.org/project/tqdm/>) |
| typing_extensions | PSF-2.0 |

## Qt / PySide6 (LGPL-3.0)

BrainMRI AI uses Qt for Python and the Qt libraries under the GNU Lesser General Public License v3.0. The
application is distributed as a one-folder build in which the Qt and PySide6 libraries are separate, unmodified
shared libraries (`_internal/PySide6/`, `_internal/shiboken6/`), so they can be replaced with compatible versions.
The corresponding source code is available from <https://download.qt.io/official_releases/QtForPython/> and
<https://code.qt.io/>. The PySide6 wheels do not contain the license texts, so the LGPL-3.0 text and the GPL-3.0
text it refers to are taken from <https://www.gnu.org/licenses/> (`packaging/third_party/lgpl-3.0.txt`,
`gpl-3.0.txt`) and installed in `licenses/PySide6_Essentials-*/` and `licenses/shiboken6-*/`.

## Libraries inside the Python runtime and Qt

The Python runtime contains further third-party code (OpenSSL, libffi, zlib, expat, libmpdec, bzip2, SQLite,
liblzma and others). Because the Windows Python build's own `LICENSE.txt` omits most of them, their notices are
shipped in `licenses/Python-*/INCORPORATED-SOFTWARE.txt` (from the CPython documentation and the bzip2 license;
`packaging/third_party/python-incorporated-software.txt`). The Qt libraries contain FreeType, HarfBuzz, libpng,
libjpeg, PCRE2 and others, listed by Qt at <https://doc.qt.io/qt-6/licenses-used-in-qt.html>.

## Model weights

See `MODEL_LICENSE.md` (CC BY-NC 4.0, non-commercial; attribution to Meta Platforms, Inc. for the ConvNeXt V2
base weights and to the torchvision contributors for the ResNet-50 base weights).
