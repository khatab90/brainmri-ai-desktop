"""Main window: sidebar navigation, stacked pages, keyboard shortcuts, status bar and clean shutdown.

There is no menu bar: every command is a button on its screen, and the shortcuts below work everywhere.
"""
from __future__ import annotations

import logging

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMainWindow, QProgressBar, QStackedWidget, QWidget

from brainmri import APP_NAME
from brainmri.ui import dialogs, icons
from brainmri.ui.about import AboutDialog
from brainmri.ui.controller import AppController
from brainmri.ui.diagnostics import DiagnosticsDialog
from brainmri.ui.pages.comparison import ComparisonPage
from brainmri.ui.pages.history import HistoryPage
from brainmri.ui.pages.new_analysis import NewAnalysisPage
from brainmri.ui.pages.performance import PerformancePage
from brainmri.ui.pages.settings import SettingsPage
from brainmri.ui.pages.workspace import WorkspacePage
from brainmri.ui.sidebar import Sidebar
from brainmri.ui.theme import MIN_WINDOW
from brainmri.ui.widgets.page import Page

log = logging.getLogger(__name__)

NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("new", "New Analysis", "new"),
    ("history", "Analysis History", "history"),
    ("comparison", "Model Comparison", "compare"),
    ("performance", "Model Performance", "metrics"),
    ("settings", "Settings", "settings"),
)
# Pages reached from other pages rather than the sidebar, with the sidebar item they belong to.
SUB_PAGES: dict[str, str] = {"workspace": "new"}
PAGE_CLASSES = {"new": NewAnalysisPage, "workspace": WorkspacePage, "history": HistoryPage,
                "comparison": ComparisonPage, "performance": PerformancePage, "settings": SettingsPage}
SHUTDOWN_TIMEOUT_MS = 15000


class MainWindow(QMainWindow):
    def __init__(self, controller: AppController, restore_geometry: bool = True):
        super().__init__()
        self.c = controller
        self.setWindowTitle(APP_NAME)
        self._about: AboutDialog | None = None
        self._diagnostics: DiagnosticsDialog | None = None
        self.setWindowIcon(icons.app_icon())
        self.setMinimumSize(QSize(*MIN_WINDOW))
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.sidebar = Sidebar(NAV_ITEMS, controller)
        self.sidebar.navigate.connect(self.navigate)
        layout.addWidget(self.sidebar)
        self.stack = QStackedWidget()
        self.stack.setObjectName("MainStack")
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self.pages: dict[str, Page] = {}
        for key, page_class in PAGE_CLASSES.items():
            page = page_class(controller)
            page.navigate.connect(self.navigate)
            self.pages[key] = page
            self.stack.addWidget(page)

        self._build_status_bar()
        self._build_shortcuts()
        settings_page = self.pages["settings"]
        settings_page.aboutRequested.connect(self.show_about)
        controller.analysisFinished.connect(lambda: self.navigate("workspace"))
        controller.recordOpened.connect(self.navigate)
        controller.errorOccurred.connect(self.show_error)
        controller.statusMessage.connect(self.status_text.setText)
        controller.busyChanged.connect(self._busy_changed)
        controller.modelsChanged.connect(self._update_actions)
        controller.resultChanged.connect(self._update_actions)

        geometry = controller.settings.window_geometry if restore_geometry else None
        if geometry is None or not self.restoreGeometry(geometry):
            self.resize(1366, 800)
        self.navigate("new")
        self._update_actions()

    # -- chrome ---------------------------------------------------------------------------------
    def _build_status_bar(self) -> None:
        bar = self.statusBar()
        bar.setSizeGripEnabled(True)
        self.status_text = QLabel("Starting…")
        self.status_text.setTextFormat(Qt.TextFormat.PlainText)  # status messages contain file paths
        bar.addWidget(self.status_text, 1)
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setFixedWidth(140)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.hide()
        bar.addPermanentWidget(self.busy_bar)

    def _build_shortcuts(self) -> None:
        self.act_open = self._action("Open image…", QKeySequence.StandardKey.Open, self._open_image)
        self.act_analyze = self._action("Analyze", QKeySequence("Ctrl+Return"), lambda: self.pages["new"].analyze())
        self.act_save = self._action("Save to history", QKeySequence.StandardKey.Save, self.c.save_current)
        self.act_pdf = self._action("Export report…", QKeySequence("Ctrl+E"),
                                    lambda: self.pages["workspace"].export_pdf())
        self._action("Quit", QKeySequence.StandardKey.Quit, self.close)
        for i, (key, text, _icon) in enumerate(NAV_ITEMS, start=1):
            self._action(text, QKeySequence(f"Ctrl+{i}"), lambda _=False, k=key: self.navigate(k))
        self._action(f"About {APP_NAME}", QKeySequence.StandardKey.HelpContents, self.show_about)
        self.act_diagnostics = self._action("Developer diagnostics", QKeySequence("Ctrl+Shift+D"),
                                            self.show_diagnostics)

    def _action(self, text: str, shortcut, slot) -> QAction:
        act = QAction(text, self)
        act.setShortcut(shortcut)
        act.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        act.triggered.connect(slot)
        self.addAction(act)
        return act

    def _open_image(self) -> None:
        self.navigate("new")
        self.pages["new"].browse()

    def _busy_changed(self, busy: bool) -> None:
        self.busy_bar.setVisible(busy)
        self._update_actions()

    def _update_actions(self, *_args) -> None:
        r = self.c.result
        idle = not self.c.busy
        self.act_save.setEnabled(r is not None and r.record_id is None and idle and self.c.service is not None)
        self.act_pdf.setEnabled(r is not None and idle and self.c.analysis_ready)

    # -- navigation and messages ----------------------------------------------------------------
    def navigate(self, key: str) -> None:
        page = self.pages.get(key)
        if page is None:
            log.error("Unknown page %r", key)
            return
        self.stack.setCurrentWidget(page)
        self.sidebar.set_current(SUB_PAGES.get(key, key))
        page.on_shown()

    def current_page(self) -> str:
        return next(k for k, p in self.pages.items() if p is self.stack.currentWidget())

    def show_about(self) -> AboutDialog:
        if self._about is None:
            self._about = AboutDialog(self)
        self._about.show()
        self._about.raise_()
        return self._about

    def show_diagnostics(self) -> DiagnosticsDialog:
        if self._diagnostics is None:
            self._diagnostics = DiagnosticsDialog(self.c, self)
        self._diagnostics.show()
        self._diagnostics.raise_()
        return self._diagnostics

    def show_error(self, title: str, message: str) -> None:
        log.info("Showing error to user: %s: %s", title, message.splitlines()[0] if message else "")
        dialogs.show_error(self, title, message)

    # -- lifecycle ------------------------------------------------------------------------------
    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self.c.settings.window_geometry = self.saveGeometry()
        self.status_text.setText("Finishing background work…")
        if not self.c.shutdown(SHUTDOWN_TIMEOUT_MS):
            log.warning("Closing while background work is still running")
        event.accept()
