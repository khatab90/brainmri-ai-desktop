"""Application bootstrap: QApplication setup, theme, icon, global exception hook, splash, main window."""
from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMessageBox, QSplashScreen

from brainmri import APP_ID, APP_NAME, __version__
from brainmri.logging_setup import setup_logging
from brainmri.paths import user_data_dir
from brainmri.ui import icons, theme

log = logging.getLogger(__name__)
UNHANDLED_ERRORS: list[str] = []   # inspected by the UI smoke run


def create_application(argv: list[str]) -> QApplication:
    """Create (or reuse) the QApplication with high-DPI rendering, identity, icon and theme."""
    if QApplication.instance() is None:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setOrganizationName(APP_ID)
    app.setApplicationVersion(__version__)
    app.setWindowIcon(icons.app_icon())
    theme.apply(app)
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(f"{APP_ID}.{__version__}")
        except (AttributeError, OSError):
            log.warning("Could not set the Windows AppUserModelID (taskbar icon grouping)")
    return app


def install_excepthook(log_file: Path | None) -> None:
    """Log every uncaught exception and tell the user; nothing is swallowed silently."""

    def hook(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        log.critical("Unhandled exception", exc_info=(exc_type, exc, tb))
        UNHANDLED_ERRORS.append("".join(traceback.format_exception_only(exc_type, exc)).strip())
        if QApplication.instance() is not None:
            where = f"\n\nDetails were written to the log file:\n{log_file}" if log_file else ""
            box = QMessageBox(QMessageBox.Icon.Critical, f"{APP_NAME} — unexpected error",
                              f"An unexpected error occurred: {exc_type.__name__}: {exc}{where}",
                              QMessageBox.StandardButton.Ok)
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            box.open()

    sys.excepthook = hook


def _splash_pixmap() -> QPixmap:
    w, h, dpr = 460, 260, 2.0
    pm = QPixmap(QSize(w, h) * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(QColor(theme.Color.SIDEBAR))
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    logo = icons.render_svg(icons.APP_ICON_SVG, 96, dpr)
    p.drawPixmap(QRectF(40, 72, 96, 96), logo, QRectF(logo.rect()))
    font = QFont(theme.ui_font_family())
    font.setPixelSize(28)
    font.setWeight(QFont.Weight.DemiBold)
    p.setFont(font)
    p.setPen(QColor("#FFFFFF"))
    p.drawText(QRectF(160, 82, 280, 40), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), APP_NAME)
    font.setPixelSize(13)
    font.setWeight(QFont.Weight.Normal)
    p.setFont(font)
    p.setPen(QColor(theme.Color.SIDEBAR_TEXT))
    p.drawText(QRectF(160, 122, 280, 24), int(Qt.AlignmentFlag.AlignLeft), f"Version {__version__} · research use only")
    p.end()
    return pm


def run_gui(argv: list[str], smoke_dir: Path | None = None, smoke_sizes: list[str] | None = None) -> int:
    """Start the desktop application; with ``smoke_dir`` run the automated UI smoke test instead."""
    log_file = setup_logging(user_data_dir() / "logs")
    log.info("Starting %s %s (Python %s)", APP_NAME, __version__, sys.version.split()[0])
    app = create_application(argv)
    install_excepthook(log_file)
    splash = QSplashScreen(_splash_pixmap())
    splash.showMessage("Loading libraries…", int(Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter),
                       QColor(theme.Color.SIDEBAR_TEXT))
    splash.show()
    app.processEvents()

    # Heavy imports (PyTorch, timm) happen here, behind the splash screen.
    from brainmri.core.errors import BrainMRIError
    from brainmri.ui.controller import AppController
    from brainmri.ui.main_window import MainWindow
    from brainmri.ui.settings import AppSettings

    try:
        controller = AppController(AppSettings(user_data_dir()), log_file)
    except BrainMRIError as e:
        log.error("Startup failed: %s", e)
        splash.close()
        box = QMessageBox(QMessageBox.Icon.Critical, f"{APP_NAME} cannot start", str(e), QMessageBox.StandardButton.Ok)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.exec()
        return 1
    window = MainWindow(controller, restore_geometry=smoke_dir is None)
    window.show()
    splash.finish(window)
    controller.start()
    driver = None
    if smoke_dir is not None:
        from PySide6.QtCore import QTimer

        from brainmri.ui.smoke import SmokeDriver
        driver = SmokeDriver(window, controller, smoke_dir, smoke_sizes or ["1920x1080", "1366x768", "min"])
        QTimer.singleShot(0, driver.run)
    code = app.exec()
    log.info("Exiting with code %d", code)
    return code
