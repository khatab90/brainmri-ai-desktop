"""Design tokens, Qt stylesheet, palette and matplotlib styling — the single source of visual truth."""
from __future__ import annotations

import sys
from string import Template

import matplotlib
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from brainmri.paths import resources_dir


class Color:
    """Colour tokens of the clinical identity: navy for identity, teal for actions and highlights,
    light clinical surfaces, a dark neutral image surface. Body text meets WCAG AA on its background."""

    NAVY = "#123B50"                 # Clinical Navy: identity (sidebar, headings accents)
    TEAL = "#168C91"                 # Medical Teal: indicators, focus rings, highlights
    SIDEBAR = NAVY
    SIDEBAR_HOVER = "#1A4A62"
    SIDEBAR_ACTIVE = "#1E556F"
    SIDEBAR_BORDER = "#24566E"
    SIDEBAR_TEXT = "#C9DCE5"
    SIDEBAR_MUTED = "#93B4C2"
    SIDEBAR_ACCENT = "#3FBFC4"       # teal indicator on navy (non-text contrast >= 3:1)
    PRIMARY = TEAL
    PRIMARY_BUTTON = "#127B80"       # teal button fill: white text at 5:1
    PRIMARY_HOVER = "#0F6E72"
    PRIMARY_PRESSED = "#0C5C60"
    PRIMARY_SOFT = "#E6F4F4"
    PRIMARY_BORDER = "#B9DFE0"
    PRIMARY_TEXT = "#0F6E72"
    BG = "#F4F8FA"                   # Clinical White
    SURFACE = "#FFFFFF"
    SURFACE_ALT = "#F8FBFC"
    BORDER = "#DFE7EC"
    BORDER_STRONG = "#C5D2DA"
    GRID = "#E8EEF2"
    TEXT = "#263746"                 # Primary text
    TEXT_SECONDARY = "#657389"       # Secondary text: #718096 darkened just enough for 4.5:1 on BG
    TEXT_MUTED = "#64748B"           # small captions (AA at 12 px)
    DISABLED_BG = "#EBF0F3"
    DISABLED_TEXT = "#94A3B0"
    SUCCESS = "#1B7A4E"
    SUCCESS_SOFT = "#E4F4EC"
    SUCCESS_BORDER = "#B6DFC8"
    WARNING = "#8A5300"
    WARNING_SOFT = "#FFF5E3"
    WARNING_BORDER = "#F0CB86"
    DANGER = "#B42A37"
    DANGER_SOFT = "#FDEDEF"
    DANGER_BORDER = "#F3B8BF"
    IMAGE_BG = "#0B1115"             # MRI viewing surface
    IMAGE_TEXT = "#8FA3B0"
    TRACK = "#E7EEF2"
    NEUTRAL_BAR = "#A9B9C4"
    HEADER_ROW = "#EFF4F7"


class FontSize:
    """Pixel sizes (device-independent; Qt scales them with the display scale factor)."""

    CAPTION = 12
    BODY = 14
    BODY_LG = 15
    H3 = 16
    H2 = 18
    H1 = 22
    KPI = 24
    DISPLAY = 30


class Space:
    """8 px grid (4 px half step)."""

    XS = 4
    S = 8
    M = 12
    L = 16
    XL = 24
    XXL = 32


class Radius:
    S = 4
    M = 6
    L = 8


SIDEBAR_WIDTH = 224
CONTENT_MAX_WIDTH = 1680
MIN_WINDOW = (1024, 680)

# Okabe-Ito based, colour-blind safe palettes: one for the four classes, one for the two models.
CLASS_COLORS: dict[str, str] = {
    "glioma": "#D55E00",
    "meningioma": "#CC79A7",
    "notumor": "#009E73",
    "pituitary": "#56B4E9",
}
MODEL_COLORS: dict[str, str] = {     # Model Comparison chart and developer diagnostics
    "convnextv2_tiny": "#168C91",
    "resnet50": "#123B50",
}
GRADCAM_COLORMAP = "jet"          # must match brainmri.core.gradcam.overlay's default
CONFUSION_COLORS = ("#F4F8FA", "#BFE3E2", "#168C91", "#123B50")   # clinical white → teal → navy

_font_family: str | None = None


def ui_font_family() -> str:
    """Segoe UI on Windows, otherwise the platform's default sans-serif UI font."""
    global _font_family
    if _font_family is None:
        families = set(QFontDatabase.families())
        if sys.platform == "win32" and "Segoe UI" in families:
            _font_family = "Segoe UI"
        else:
            _font_family = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont).family()
    return _font_family


_QSS = Template("""
* { font-family: "$FONT"; }
QWidget { color: $TEXT; font-size: ${BODY}px; }
QMainWindow, #MainStack { background: $BG; }
QToolTip { background: $TEXT; color: #FFFFFF; border: none; padding: 6px 8px; border-radius: 4px; }

/* ---- sidebar ---- */
#Sidebar { background: $SIDEBAR; border: none; }
#Sidebar QLabel { color: $SIDEBAR_TEXT; background: transparent; }
#Sidebar QLabel[role="brand"] { color: #FFFFFF; font-size: 17px; font-weight: 600; }
#Sidebar QLabel[role="brand-sub"] { color: $SIDEBAR_MUTED; font-size: ${CAPTION}px; }
#Sidebar QLabel[role="side-caption"] { color: $SIDEBAR_MUTED; font-size: 11px; font-weight: 600;
    letter-spacing: 1px; }
#Sidebar QLabel[role="side-small"] { color: $SIDEBAR_TEXT; font-size: ${CAPTION}px; }
#Sidebar QFrame[role="side-sep"] { background: $SIDEBAR_BORDER; border: none; }
#Sidebar QPushButton[nav="true"] { text-align: left; padding: 10px 12px; border: none; border-radius: 0px;
    border-left: 3px solid transparent; color: $SIDEBAR_TEXT; background: transparent; font-size: ${BODY_LG}px; }
#Sidebar QPushButton[nav="true"]:hover { background: $SIDEBAR_HOVER; color: #FFFFFF; }
#Sidebar QPushButton[nav="true"]:checked { background: $SIDEBAR_ACTIVE; color: #FFFFFF;
    border-left: 3px solid $SIDEBAR_ACCENT; }
#Sidebar QPushButton[nav="true"]:focus { outline: none; }

/* ---- page scaffold: fixed header bar, body that fits the window, internal scroll panels ---- */
QWidget[page="true"] { background: $BG; }
#PageHeader { background: $SURFACE; border: none; border-bottom: 1px solid $BORDER; }
#PageHeader QLabel { background: transparent; }
QScrollArea[pagescroll="true"] { background: $BG; border: none; }
#PageBody { background: $BG; }
QScrollArea[scrollpanel="true"] { background: transparent; border: none; }
#ScrollPanelBody { background: transparent; }
QPushButton[disclosure="true"] { background: transparent; border: none; text-align: left; padding: 6px 0px;
    font-size: ${H3}px; font-weight: 600; color: $TEXT; }
QPushButton[disclosure="true"]:hover { color: $PRIMARY_TEXT; }
QPushButton[disclosure="true"]:focus { color: $PRIMARY_TEXT; }
QPushButton[link="true"] { background: transparent; border: none; padding: 2px 0px; color: $PRIMARY_TEXT;
    text-align: left; }
QPushButton[link="true"]:hover { text-decoration: underline; }
QPushButton[link="true"]:disabled { color: $DISABLED_TEXT; background: transparent; }

/* ---- tabs (selected tab keeps its weight so its text is never clipped) ---- */
QTabWidget::pane { border: none; border-top: 1px solid $BORDER; background: transparent; top: -1px; }
QTabWidget::tab-bar { left: 0px; }
QTabBar { background: transparent; }
QTabBar::tab { background: transparent; color: $TEXT_SECONDARY; border: none; border-bottom: 3px solid transparent;
    padding: 8px 14px; margin-right: 2px; font-size: ${BODY_LG}px; }
QTabBar::tab:hover:!selected { color: $TEXT; border-bottom: 3px solid $BORDER_STRONG; }
QTabBar::tab:selected { color: $PRIMARY_TEXT; border-bottom: 3px solid $PRIMARY; }
QTabBar::tab:disabled { color: $DISABLED_TEXT; }
QTabBar QToolButton { background: $SURFACE; border: 1px solid $BORDER; border-radius: 4px; }
QLabel[role="h1"] { font-size: ${H1}px; font-weight: 600; color: $NAVY; }
QLabel[role="subtitle"] { font-size: ${BODY_LG}px; color: $TEXT_SECONDARY; }
QLabel[role="section"] { font-size: ${H2}px; font-weight: 600; color: $TEXT; }
QLabel[role="section-sub"] { font-size: ${BODY}px; color: $TEXT_MUTED; }
QLabel[role="card-title"] { font-size: ${H3}px; font-weight: 600; color: $TEXT; }
QLabel[role="card-sub"] { font-size: ${CAPTION}px; color: $TEXT_MUTED; }
QLabel[role="body"] { font-size: ${BODY}px; color: $TEXT; }
QLabel[role="secondary"] { font-size: ${BODY}px; color: $TEXT_SECONDARY; }
QLabel[role="muted"] { font-size: ${CAPTION}px; color: $TEXT_MUTED; }
QLabel[role="caption"] { font-size: 11px; font-weight: 600; color: $TEXT_MUTED; letter-spacing: 0.5px; }
QLabel[role="kpi"] { font-size: ${KPI}px; font-weight: 600; color: $TEXT; }
QLabel[role="kpi-sm"] { font-size: ${H2}px; font-weight: 600; color: $TEXT; }
QLabel[role="thumb"] { background: $IMAGE_BG; border-radius: ${RS}px; color: $IMAGE_TEXT; font-size: 11px; }
QLabel[role="display"] { font-size: ${DISPLAY}px; font-weight: 700; color: $TEXT; }
QLabel[role="mono"] { font-family: "DejaVu Sans Mono", "Consolas", monospace; font-size: ${CAPTION}px;
    color: $TEXT_SECONDARY; }
QLabel[role="key"] { font-size: ${CAPTION}px; color: $TEXT_MUTED; }
QLabel[role="value"] { font-size: ${BODY}px; color: $TEXT; }

/* ---- cards, tiles, banners ---- */
QFrame[card="true"] { background: $SURFACE; border: 1px solid $BORDER; border-radius: ${RL}px; }
QFrame[card="true"] QLabel { background: transparent; }
QFrame[kpi="true"] { background: $SURFACE_ALT; border: 1px solid $BORDER; border-radius: ${RM}px; }
QFrame[kpi="true"] QLabel { background: transparent; }
QFrame[banner="warning"] { background: $WARNING_SOFT; border: 1px solid $WARNING_BORDER; border-radius: ${RM}px; }
QFrame[banner="warning"] QLabel { color: $WARNING; background: transparent; }
QFrame[banner="danger"] { background: $DANGER_SOFT; border: 1px solid $DANGER_BORDER; border-radius: ${RM}px; }
QFrame[banner="danger"] QLabel { color: $DANGER; background: transparent; }
QFrame[banner="info"] { background: $PRIMARY_SOFT; border: 1px solid $PRIMARY_BORDER; border-radius: ${RM}px; }
QFrame[banner="info"] QLabel { color: $PRIMARY_TEXT; background: transparent; }
QFrame[banner="success"] { background: $SUCCESS_SOFT; border: 1px solid $SUCCESS_BORDER; border-radius: ${RM}px; }
QFrame[banner="success"] QLabel { color: $SUCCESS; background: transparent; }
QFrame[role="divider"] { background: $BORDER; border: none; }
QFrame[dropzone="true"] { background: $SURFACE_ALT; border: 2px dashed $BORDER_STRONG; border-radius: ${RL}px; }
QFrame[dropzone="true"][active="true"] { background: $PRIMARY_SOFT; border: 2px dashed $PRIMARY; }
QFrame[dropzone="true"][filled="true"] { background: $IMAGE_BG; border: 1px solid $IMAGE_BG; }
QFrame[dropzone="true"] QLabel { background: transparent; }
QFrame[row="true"] { background: $SURFACE; border: 1px solid $BORDER; border-radius: ${RM}px; }
QFrame[row="true"]:hover { background: $PRIMARY_SOFT; border-color: $PRIMARY_BORDER; }
QFrame[row="true"] QLabel { background: transparent; }

/* ---- pills (as specific as "QFrame[card] QLabel", and later, so their background wins) ---- */
QWidget QLabel[pill="success"], QWidget QLabel[pill="warning"], QWidget QLabel[pill="danger"],
QWidget QLabel[pill="info"], QWidget QLabel[pill="neutral"] {
    border-radius: ${RS}px; padding: 2px 10px; font-size: ${CAPTION}px; font-weight: 600;
}
QWidget QLabel[pill="success"] { background: $SUCCESS_SOFT; color: $SUCCESS; }
QWidget QLabel[pill="warning"] { background: $WARNING_SOFT; color: $WARNING; }
QWidget QLabel[pill="danger"] { background: $DANGER_SOFT; color: $DANGER; }
QWidget QLabel[pill="info"] { background: $PRIMARY_SOFT; color: $PRIMARY_TEXT; }
QWidget QLabel[pill="neutral"] { background: $HEADER_ROW; color: $TEXT_SECONDARY; }

/* ---- data table (label grid) ---- */
QLabel[cell="th"] { background: $HEADER_ROW; color: $TEXT_SECONDARY; font-size: ${CAPTION}px; font-weight: 600;
    padding: 7px 10px; border-bottom: 1px solid $BORDER; }
QLabel[cell="td"] { background: $SURFACE; padding: 7px 12px; border-bottom: 1px solid $BORDER; }
QLabel[cell="td"][alt="true"] { background: $SURFACE_ALT; }
QLabel[cell="td"][strong="true"] { font-weight: 600; }

/* ---- buttons ---- */
QPushButton { background: $SURFACE; color: $TEXT; border: 1px solid $BORDER_STRONG; border-radius: ${RS}px;
    padding: 7px 16px; min-height: 20px; font-size: ${BODY}px; }
QPushButton:hover { background: $SURFACE_ALT; border-color: $PRIMARY; }
QPushButton:pressed { background: $PRIMARY_SOFT; }
QPushButton:focus { border-color: $PRIMARY; }
QPushButton:disabled { background: $DISABLED_BG; color: $DISABLED_TEXT; border-color: $DISABLED_BG; }
QPushButton[variant="primary"] { background: $PRIMARY_BUTTON; color: #FFFFFF; border: 1px solid $PRIMARY_BUTTON;
    font-weight: 600; }
QPushButton[variant="primary"]:hover { background: $PRIMARY_HOVER; border-color: $PRIMARY_HOVER; }
QPushButton[variant="primary"]:pressed { background: $PRIMARY_PRESSED; }
QPushButton[variant="primary"]:focus { border: 2px solid $NAVY; }
QPushButton[variant="primary"]:disabled { background: $DISABLED_BG; color: $DISABLED_TEXT; border-color: $DISABLED_BG; }
QPushButton[variant="danger"] { color: $DANGER; border-color: $DANGER_BORDER; }
QPushButton[variant="danger"]:hover { background: $DANGER_SOFT; border-color: $DANGER; }
QPushButton[variant="danger"]:disabled { background: $DISABLED_BG; color: $DISABLED_TEXT; border-color: $DISABLED_BG; }
QPushButton[size="large"] { padding: 10px 24px; font-size: ${BODY_LG}px; }
QPushButton[segment="first"], QPushButton[segment="middle"], QPushButton[segment="last"],
QPushButton[segment="only"] { border-radius: 0px; padding: 6px 14px; margin: 0px; }
QPushButton[segment="first"] { border-top-left-radius: ${RS}px; border-bottom-left-radius: ${RS}px; }
QPushButton[segment="last"] { border-top-right-radius: ${RS}px; border-bottom-right-radius: ${RS}px; }
QPushButton[segment="only"] { border-radius: ${RS}px; }
/* No font-weight change when checked: the button is sized for the regular weight and bold text would be clipped. */
QPushButton[segmented="true"]:checked { background: $PRIMARY_BUTTON; color: #FFFFFF; border-color: $PRIMARY_BUTTON; }
QPushButton[segmented="true"]:checked:disabled { background: $BORDER_STRONG; color: #FFFFFF; }

/* ---- inputs ---- */
QLineEdit, QComboBox, QSpinBox { background: $SURFACE; border: 1px solid $BORDER_STRONG; border-radius: ${RS}px;
    padding: 6px 8px; min-height: 20px; selection-background-color: $PRIMARY; }
QLineEdit:focus, QComboBox:focus, QSpinBox:focus { border: 1px solid $PRIMARY; }
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled { background: $DISABLED_BG; color: $DISABLED_TEXT; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: center right; width: 22px; border: none; }
QComboBox::down-arrow { image: url("$ARROW_DOWN"); width: 12px; height: 12px; }
QSpinBox { padding-right: 24px; }
QSpinBox::up-button, QSpinBox::down-button { subcontrol-origin: border; width: 22px; border: none;
    border-left: 1px solid $BORDER; background: transparent; }
QSpinBox::up-button { subcontrol-position: top right; border-top-right-radius: ${RS}px; }
QSpinBox::down-button { subcontrol-position: bottom right; border-bottom-right-radius: ${RS}px; }
QSpinBox::up-button:hover, QSpinBox::down-button:hover { background: $PRIMARY_SOFT; }
QSpinBox::up-arrow { image: url("$ARROW_UP"); width: 10px; height: 10px; }
QSpinBox::down-arrow { image: url("$ARROW_DOWN"); width: 10px; height: 10px; }
QComboBox QAbstractItemView { background: $SURFACE; border: 1px solid $BORDER_STRONG;
    selection-background-color: $PRIMARY_SOFT; selection-color: $TEXT; outline: none; }

/* ---- table view ---- */
QTableView { background: $SURFACE; border: 1px solid $BORDER; border-radius: ${RM}px; gridline-color: $BORDER;
    alternate-background-color: $SURFACE_ALT; selection-background-color: $PRIMARY_SOFT; selection-color: $TEXT; }
QTableView::item { padding: 4px 8px; border: none; }
QHeaderView::section { background: $HEADER_ROW; color: $TEXT_SECONDARY; font-weight: 600; font-size: ${CAPTION}px;
    border: none; border-bottom: 1px solid $BORDER; padding: 8px; }

/* ---- progress, notices, scrollbars ---- */
QProgressBar { background: $TRACK; border: none; border-radius: 4px; max-height: 8px; min-height: 8px; }
QProgressBar::chunk { background: $PRIMARY; border-radius: 4px; }
QScrollBar:horizontal { background: transparent; height: 12px; margin: 2px; }
QScrollBar::handle:horizontal { background: #C2CFD7; border-radius: 4px; min-width: 32px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }
QLabel#Toast { background: $SIDEBAR; color: #FFFFFF; border-radius: 8px; padding: 10px 18px; }
#Sidebar QProgressBar { background: $SIDEBAR_BORDER; border-radius: 1px; max-height: 3px; min-height: 3px; }
#Sidebar QProgressBar::chunk { background: $SIDEBAR_ACCENT; border-radius: 1px; }
QScrollBar:vertical { background: transparent; width: 12px; margin: 2px; }
QScrollBar::handle:vertical { background: #C2CFD7; border-radius: 4px; min-height: 32px; }
QScrollBar::handle:vertical:hover { background: #A4B5C0; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QMenuBar { background: $SURFACE; border-bottom: 1px solid $BORDER; }
QMenuBar::item { padding: 4px 10px; background: transparent; }
QMenuBar::item:selected { background: $PRIMARY_SOFT; }
QMenu { background: $SURFACE; border: 1px solid $BORDER_STRONG; padding: 4px; }
QMenu::item { padding: 6px 24px 6px 12px; border-radius: 4px; }
QMenu::item:selected { background: $PRIMARY_SOFT; color: $TEXT; }
QMenu::separator { height: 1px; background: $BORDER; margin: 4px 8px; }
""")


def tokens() -> dict[str, str]:
    values = {k: v for k, v in vars(Color).items() if not k.startswith("_")}
    values.update({k: str(v) for k, v in vars(FontSize).items() if not k.startswith("_")})
    values.update({"RS": str(Radius.S), "RM": str(Radius.M), "RL": str(Radius.L), "FONT": ui_font_family()})
    icons = resources_dir() / "icons"   # stylesheet sub-control arrows must be image files
    values.update({"ARROW_DOWN": (icons / "chevron-down.svg").as_posix(),
                   "ARROW_UP": (icons / "chevron-up.svg").as_posix()})
    return values


def stylesheet() -> str:
    return _QSS.substitute(tokens())


def palette() -> QPalette:
    p = QPalette()
    roles = {
        QPalette.ColorRole.Window: Color.BG, QPalette.ColorRole.WindowText: Color.TEXT,
        QPalette.ColorRole.Base: Color.SURFACE, QPalette.ColorRole.AlternateBase: Color.SURFACE_ALT,
        QPalette.ColorRole.Text: Color.TEXT, QPalette.ColorRole.Button: Color.SURFACE,
        QPalette.ColorRole.ButtonText: Color.TEXT, QPalette.ColorRole.Highlight: Color.PRIMARY,
        QPalette.ColorRole.HighlightedText: "#FFFFFF", QPalette.ColorRole.ToolTipBase: Color.TEXT,
        QPalette.ColorRole.ToolTipText: "#FFFFFF", QPalette.ColorRole.PlaceholderText: Color.TEXT_MUTED,
        QPalette.ColorRole.Link: Color.PRIMARY_TEXT,
    }
    for role, value in roles.items():
        p.setColor(role, QColor(value))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor(Color.DISABLED_TEXT))
    return p


# Charts are laid out in logical pixels; Qt's device pixel ratio supplies HiDPI sharpness. Fixed so a
# user-level matplotlibrc can never change chart scale.
CHART_DPI = 100


def apply_matplotlib_style() -> None:
    """Chart styling shared by every embedded figure (fonts, light grid, theme colours)."""
    matplotlib.rcParams.update({
        "figure.dpi": CHART_DPI,
        "font.family": [ui_font_family(), "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlecolor": Color.TEXT,
        "axes.labelsize": 9,
        "axes.labelcolor": Color.TEXT_SECONDARY,
        "axes.edgecolor": Color.BORDER_STRONG,
        "axes.facecolor": Color.SURFACE,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": Color.GRID,
        "grid.linewidth": 0.8,
        "xtick.color": Color.TEXT_MUTED,
        "ytick.color": Color.TEXT_MUTED,
        "xtick.labelcolor": Color.TEXT_SECONDARY,
        "ytick.labelcolor": Color.TEXT_SECONDARY,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "figure.facecolor": Color.SURFACE,
        "savefig.facecolor": Color.SURFACE,
    })


def apply(app: QApplication) -> None:
    """Apply style, palette, font and stylesheet to the application."""
    app.setStyle("Fusion")
    app.setPalette(palette())
    font = QFont(ui_font_family())
    font.setPixelSize(FontSize.BODY)
    app.setFont(font)
    app.setStyleSheet(stylesheet())
    apply_matplotlib_style()
