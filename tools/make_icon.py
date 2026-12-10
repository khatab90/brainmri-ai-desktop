"""Render the application icon (``brainmri.ui.icons.APP_ICON_SVG``) to the files the packaging needs.

Writes ``src/brainmri/resources/icons/app.png`` (256 px) and ``app.ico`` (16-256 px, PNG-compressed entries)
for the Windows executable and installer. Run after changing the SVG:

    uv run python tools/make_icon.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src" / "brainmri" / "resources" / "icons"
ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def render(size: int) -> Image.Image:
    from PySide6.QtCore import QBuffer, QIODevice

    from brainmri.ui.icons import APP_ICON_SVG, render_svg

    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    render_svg(APP_ICON_SVG, size).toImage().save(buf, "PNG")
    return Image.open(io.BytesIO(bytes(buf.data()))).convert("RGBA")


def main() -> int:
    from brainmri.headless import use_headless_platform
    use_headless_platform()
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])  # noqa: F841 - needed for QPixmap
    OUT.mkdir(parents=True, exist_ok=True)
    images = {s: render(s) for s in ICO_SIZES}
    images[256].save(OUT / "app.png", optimize=True)
    # Each size is rendered from the vector source rather than downscaled from one bitmap.
    images[256].save(OUT / "app.ico", format="ICO", sizes=[(s, s) for s in ICO_SIZES],
                     append_images=[images[s] for s in ICO_SIZES if s != 256])
    for name in ("app.png", "app.ico"):
        print(f"wrote {OUT / name} ({(OUT / name).stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
