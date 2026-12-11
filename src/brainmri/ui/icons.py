"""Self-drawn line icons (inline SVG, 24 px grid, 1.8 px round strokes) and the application icon.

Icons are rendered with QtSvg at several logical sizes and at 1x/2x device pixel ratios, so they stay
sharp at any display scale factor. No external icon files or fonts are used.
"""
from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_PATHS: dict[str, str] = {
    "dashboard": '<rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="5" rx="2"/>'
                 '<rect x="13" y="10" width="8" height="11" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/>',
    "new": '<rect x="2.5" y="6" width="14" height="14" rx="2"/><path d="M2.5 16.5l4-4 4 4 2-2 4 4"/>'
           '<circle cx="7.5" cy="10.5" r="1.4"/><path d="M19.5 2v6M16.5 5h6"/>',
    "results": '<rect x="5" y="4" width="14" height="17" rx="2"/><rect x="9" y="2.5" width="6" height="3" rx="1"/>'
               '<path d="M8.5 13l2.5 2.5 4.5-4.5"/>',
    "explain": '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    "compare": '<path d="M12 3v18M8 21h8M5 7h14"/><path d="M5 7l-3 7a3 3 0 0 0 6 0z"/>'
               '<path d="M19 7l-3 7a3 3 0 0 0 6 0z"/>',
    "metrics": '<path d="M3 3v18h18"/><rect x="7" y="12" width="3" height="6" rx=".5"/>'
               '<rect x="12" y="7" width="3" height="11" rx=".5"/><rect x="17" y="10" width="3" height="8" rx=".5"/>',
    "history": '<path d="M3.5 12a8.5 8.5 0 1 0 2.6-6.1"/><path d="M3.5 3.5v4h4"/><path d="M12 7.5V12l3 2"/>',
    "about": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6"/><circle cx="12" cy="7.8" r="1" fill="%C%"/>',
    "folder": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "trash": '<path d="M4 7h16M10 11v6M14 11v6M9 7V4h6v3"/><path d="M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12"/>',
    "download": '<path d="M12 3v12M7 10l5 5 5-5M4 20h16"/>',
    "save": '<path d="M5 3h11l3 3v13a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M7 3v5h8V3"/>'
            '<path d="M7 21v-7h10v7"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "x": '<path d="M6 6l12 12M18 6L6 18"/>',
    "alert": '<path d="M12 3.5l9.5 16.5h-19z"/><path d="M12 10v4.5"/><circle cx="12" cy="17.2" r="1" fill="%C%"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="M20 20l-4-4"/>',
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5" rx=".5"/>'
           '<path d="M9 2.5V6M15 2.5V6M9 18v3.5M15 18v3.5M2.5 9H6M2.5 15H6M18 9h3.5M18 15h3.5"/>',
    "upload": '<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/>'
             '<path d="M21 15l-5-5L5 21"/>',
    "scan": '<path d="M3 8V5a2 2 0 0 1 2-2h3M16 3h3a2 2 0 0 1 2 2v3M21 16v3a2 2 0 0 1-2 2h-3M8 21H5a2 2 0 0 1-2-2v-3"/>'
            '<path d="M7 12h10"/>',
    "refresh": '<path d="M20 11a8 8 0 0 0-14.9-3.5M4 3.5v4h4"/><path d="M4 13a8 8 0 0 0 14.9 3.5M20 20.5v-4h-4"/>',
    "external": '<path d="M14 4h6v6M20 4l-9 9"/><path d="M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><circle cx="12" cy="12" r="6.5"/>'
                '<path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3M5.3 5.3l2.1 2.1M16.6 16.6l2.1 2.1'
                'M5.3 18.7l2.1-2.1M16.6 7.4l2.1-2.1"/>',
    "circle": '<circle cx="12" cy="12" r="7.5"/>',
    "active": '<circle cx="12" cy="12" r="7.5"/><circle cx="12" cy="12" r="3.2" fill="%C%"/>',
    "chevron-right": '<path d="M9 5.5l6.5 6.5L9 18.5"/>',
    "chevron-down": '<path d="M5.5 9l6.5 6.5L18.5 9"/>',
    "shield": '<path d="M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6z"/><path d="M8.5 12l2.5 2.5 4.5-4.5"/>',
}

ICON_NAMES: tuple[str, ...] = tuple(_PATHS)

APP_ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
<rect x="8" y="8" width="240" height="240" rx="40" fill="#123B50"/>
<g fill="none" stroke="#3FBFC4" stroke-width="13" stroke-linecap="round" stroke-linejoin="round">
<path d="M42 86V64a22 22 0 0 1 22-22h22M170 42h22a22 22 0 0 1 22 22v22"/>
<path d="M214 170v22a22 22 0 0 1-22 22h-22M86 214H64a22 22 0 0 1-22-22v-22"/>
</g>
<g fill="none" stroke="#FFFFFF" stroke-linecap="round" stroke-linejoin="round">
<ellipse cx="128" cy="128" rx="56" ry="68" stroke-width="11"/>
<path d="M128 66v124" stroke-width="7"/>
<path d="M104 84c-14 14 6 26-8 42s8 30-4 46" stroke-width="8"/>
<path d="M152 84c14 14-6 26 8 42s-8 30 4 46" stroke-width="8"/>
</g>
</svg>"""


def svg_markup(name: str, color: str) -> str:
    body = _PATHS[name].replace("%C%", color)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{body}</svg>')


def render_svg(svg: str, size: int, dpr: float = 1.0) -> QPixmap:
    """Render SVG markup to a square transparent pixmap of ``size`` logical pixels."""
    px = max(1, round(size * dpr))
    image = QImage(px, px, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(QByteArray(svg.encode("utf-8"))).render(painter, QRectF(0, 0, px, px))
    painter.end()
    pm = QPixmap.fromImage(image)
    pm.setDevicePixelRatio(dpr)
    return pm


_SIZES = (16, 18, 20, 24, 32, 48)


@lru_cache(maxsize=256)
def icon(name: str, color: str, checked_color: str | None = None, disabled_color: str = "#94A3B0") -> QIcon:
    """A line icon in ``color`` (``checked_color`` for checked buttons), sharp at 1x and 2x."""
    ic = QIcon()
    variants = [(color, QIcon.Mode.Normal, QIcon.State.Off), (disabled_color, QIcon.Mode.Disabled, QIcon.State.Off)]
    if checked_color:
        variants += [(checked_color, QIcon.Mode.Normal, QIcon.State.On),
                     (checked_color, QIcon.Mode.Active, QIcon.State.On)]
    for col, mode, state in variants:
        markup = svg_markup(name, col)
        for size in _SIZES:
            for dpr in (1.0, 2.0):
                ic.addPixmap(render_svg(markup, size, dpr), mode, state)
    return ic


def pixmap(name: str, color: str, size: int, dpr: float = 1.0) -> QPixmap:
    return render_svg(svg_markup(name, color), size, dpr)


@lru_cache(maxsize=1)
def app_icon() -> QIcon:
    ic = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        ic.addPixmap(render_svg(APP_ICON_SVG, size))
    return ic


@lru_cache(maxsize=32)
def dot_icon(color: str, size: int = 10) -> QIcon:
    """A filled circle, e.g. the colour of a result group in a table cell."""
    ico = QIcon()
    for dpr in (1.0, 2.0):
        pm = QPixmap(round(size * dpr), round(size * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color))
        p.drawEllipse(QRectF(0.5, 0.5, size - 1, size - 1))
        p.end()
        ico.addPixmap(pm)
    return ico
