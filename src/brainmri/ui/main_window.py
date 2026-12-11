"""Main window: sidebar navigation, stacked pages, menus/shortcuts, status bar and clean shutdown."""
from __future__ import annotations

import logging

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QAction, QCloseEvent, QDesktopServices, QKeySequence
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMainWindow, QProgressBar, QStackedWidget, QWidget

from brainmri import APP_NAME
from brainmri.ui import dialogs, icons
from brainmri.ui.about import AboutDialog, open_licences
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
        self.setWindowTitle(f"{APP_NAME} — research use only")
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
        self._build_menus()
        settings_page = self.pages["settings"]
        settings_page.aboutRequested.connect(self.show_about)
        settings_page.licencesRequested.connect(self.show_licences)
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

    def _build_menus(self) -> None:
        mb = self.menuBar()
        file_menu = mb.addMenu("&File")
        self.act_open = self._action(file_menu, "&Open image…", QKeySequence.StandardKey.Open, self._open_image)
        self.act_analyze = self._action(file_menu, "&Analyze", QKeySequence("Ctrl+Return"),
                                        lambda: self.pages["new"].analyze())
        self.act_save = self._action(file_menu, "&Save to history", QKeySequence.StandardKey.Save,
                                     self.c.save_current)
        self.act_pdf = self._action(file_menu, "&Export report…", QKeySequence("Ctrl+E"),
                                    lambda: self.pages["workspace"].export_pdf())
        file_menu.addSeparator()
        self._action(file_menu, "Open &data folder", None, lambda: self.pages["history"].open_folder())
        file_menu.addSeparator()
        self._action(file_menu, "&Quit", QKeySequence.StandardKey.Quit, self.close)
        view_menu = mb.addMenu("&View")
        for i, (key, text, _icon) in enumerate(NAV_ITEMS, start=1):
            self._action(view_menu, text, QKeySequence(f"Ctrl+{i}"), lambda _=False, k=key: self.navigate(k))
        help_menu = mb.addMenu("&Help")
        if self.c.log_file:
            self._action(help_menu, "Open &log folder", None,
                         lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.c.log_file.parent))))
        self._action(help_menu, "&Licences", None, self.show_licences)
        help_menu.addSeparator()
        self._action(help_menu, f"&About {APP_NAME}", QKeySequence.StandardKey.HelpContents, self.show_about)
        # Developer diagnostics: a window-wide shortcut, deliberately not listed in any menu.
        diag = QAction("Developer diagnostics", self)
        diag.setShortcut(QKeySequence("Ctrl+Shift+D"))
        diag.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        diag.triggered.connect(self.show_diagnostics)
        self.addAction(diag)
        self.act_diagnostics = diag

    def _action(self, menu, text: str, shortcut, slot) -> QAction:
        act = QAction(text, self)
        if shortcut is not None:
            act.setShortcut(shortcut)
        act.triggered.connect(slot)
        menu.addAction(act)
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

    def show_licences(self) -> None:
        if not open_licences(self):
            self.c.errorOccurred.emit("Licences", "The licence folder could not be opened. The licence texts are "
                                      "in the 'licenses' folder of the installation.")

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
