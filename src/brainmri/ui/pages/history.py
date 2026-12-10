"""History: searchable list of saved analyses with open, export, delete and data-folder actions."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from brainmri.core.labels import CLASSES, display_name
from brainmri.ui import dialogs, icons
from brainmri.ui.controller import AppController
from brainmri.ui.format import human_bytes, local_time, pct
from brainmri.ui.pages.results import report_file_name
from brainmri.ui.theme import Color, Space
from brainmri.ui.widgets.basic import Card, ElidedLabel, EmptyState, button, label, plain_tooltip
from brainmri.ui.widgets.layouts import FlowLayout
from brainmri.ui.widgets.page import Page

COLUMNS = ("Date", "File name", "Predicted class", "Confidence", "Device", "Inference (ms)")
_ID_ROLE = Qt.ItemDataRole.UserRole


class HistoryPage(Page):
    key = "history"

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("History", "Analyses saved on this computer. Original images are referenced, not copied.",
                         parent)
        self.c = controller
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(200)
        self._debounce.timeout.connect(self.refresh)

        tools = Card(padding=Space.L)
        filters = QHBoxLayout()
        filters.setSpacing(Space.M)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search by file name")
        self.search.setClearButtonEnabled(True)
        self.search.addAction(icons.icon("search", Color.TEXT_MUTED), QLineEdit.ActionPosition.LeadingPosition)
        self.search.setAccessibleName("Search by file name")
        self.search.textChanged.connect(lambda _t: self._debounce.start())
        filters.addWidget(self.search, 2)
        self.class_filter = QComboBox()
        self.class_filter.setAccessibleName("Filter by predicted class")
        self.class_filter.addItem("All classes", None)
        for c in CLASSES:
            self.class_filter.addItem(display_name(c), c)
        self.class_filter.currentIndexChanged.connect(lambda _i: self.refresh())
        filters.addWidget(self.class_filter, 1)
        tools.body.addLayout(filters)
        flow = FlowLayout(h_spacing=Space.S, v_spacing=Space.S)
        self.open_button = button("Open", variant="primary", icon_name="external")
        self.open_button.clicked.connect(self.open_selected)
        self.pdf_button = button("Export PDF…", icon_name="download")
        self.pdf_button.clicked.connect(self.export_selected)
        self.delete_button = button("Delete", variant="danger", icon_name="trash")
        self.delete_button.clicked.connect(self.delete_selected)
        self.delete_all_button = button("Delete all…", variant="danger", icon_name="trash")
        self.delete_all_button.clicked.connect(self.delete_all)
        self.folder_button = button("Open data folder", icon_name="folder")
        self.folder_button.clicked.connect(self.open_folder)
        for b in (self.open_button, self.pdf_button, self.delete_button, self.delete_all_button, self.folder_button):
            flow.addWidget(b)
        tools.body.addLayout(flow)
        self.summary = label("", "muted")
        tools.body.addWidget(self.summary)
        self.folder_label = ElidedLabel("", "muted", Qt.TextElideMode.ElideMiddle)
        tools.body.addWidget(self.folder_label)
        self.body.addWidget(tools)

        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setMinimumHeight(260)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.table.setWordWrap(False)
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(60)
        modes = [QHeaderView.ResizeMode.ResizeToContents, QHeaderView.ResizeMode.Stretch,
                 QHeaderView.ResizeMode.ResizeToContents, QHeaderView.ResizeMode.ResizeToContents,
                 QHeaderView.ResizeMode.Stretch, QHeaderView.ResizeMode.ResizeToContents]
        for i, mode in enumerate(modes):
            header.setSectionResizeMode(i, mode)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.doubleClicked.connect(lambda _idx: self.open_selected())
        self.stack.addWidget(self.table)
        self.empty = EmptyState("history", "No saved analyses",
                                "Results you save with “Save to history” appear here.", "New analysis")
        self.empty.action.clicked.connect(lambda: self.navigate.emit("new"))
        self.stack.addWidget(self.empty)
        self.body.addWidget(self.stack, 1)

        controller.historyChanged.connect(self.refresh)
        controller.busyChanged.connect(self._update_buttons)
        controller.modelsChanged.connect(self._update_buttons)
        self.refresh()

    def on_shown(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        records = self.c.history.list(search=self.search.text().strip(),
                                      predicted_class=self.class_filter.currentData())
        selected = set(self.selected_ids())
        self.table.setRowCount(len(records))
        for r, rec in enumerate(records):
            cells = [local_time(rec.created_at), rec.image_name, display_name(rec.predicted_class),
                     pct(rec.confidence), rec.device, f"{rec.inference_ms:.0f}"]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(_ID_ROLE, rec.id)
                item.setToolTip(plain_tooltip(f"#{rec.id} · {rec.image_name}" if c == 1 else text))
                if c in (3, 5):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(r, c, item)
            if rec.id in selected:
                self.table.selectRow(r)
        total = self.c.history.count()
        filtered = len(records) != total
        self.stack.setCurrentIndex(1 if total == 0 else 0)
        self.summary.setText(f"{total} saved analys{'is' if total == 1 else 'es'}"
                             f"{f' · {len(records)} shown' if filtered else ''} · storage used "
                             f"{human_bytes(self.c.history.storage_bytes())}")
        self.folder_label.setText(f"Data folder: {self.c.data_dir}")
        self._update_buttons()

    def selected_ids(self) -> list[int]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [int(self.table.item(r, 0).data(_ID_ROLE)) for r in rows if self.table.item(r, 0)]

    def select_record(self, record_id: int) -> bool:
        for r in range(self.table.rowCount()):
            if int(self.table.item(r, 0).data(_ID_ROLE)) == record_id:
                self.table.selectRow(r)
                return True
        return False

    def _update_buttons(self, *_args) -> None:
        n = len(self.selected_ids())
        busy = self.c.busy
        self.open_button.setEnabled(n == 1)
        self.pdf_button.setEnabled(n == 1 and not busy and self.c.primary_ready)
        self.delete_button.setEnabled(n >= 1 and not busy)
        self.delete_all_button.setEnabled(self.c.history.count() > 0 and not busy)

    # -- actions ------------------------------------------------------------------------------------
    def open_selected(self) -> None:
        ids = self.selected_ids()
        if len(ids) == 1:
            self.c.open_saved(ids[0], "results")

    def export_selected(self) -> None:
        ids = self.selected_ids()
        if len(ids) != 1:
            return
        rec = self.c.history.get(ids[0])
        if rec is None:
            self.refresh()
            return
        path = dialogs.save_path(self, "Export PDF report", report_file_name(rec.image_name, rec.id), "PDF (*.pdf)")
        if path:
            self.c.export_saved_pdf(rec.id, path)

    def delete_selected(self) -> None:
        ids = self.selected_ids()
        if not ids:
            return
        what = f"analysis #{ids[0]}" if len(ids) == 1 else f"{len(ids)} analyses"
        if dialogs.confirm(self, "Delete saved analysis", f"Delete {what} from the history? Its stored model input "
                           "and Grad-CAM images are removed. The original image file is not touched."):
            self.c.delete_records(ids)

    def delete_all(self) -> None:
        n = self.c.history.count()
        if n and dialogs.confirm(self, "Delete all saved analyses",
                                 f"Delete all {n} saved analyses? This cannot be undone. Original image files are "
                                 "not touched.", "Delete all"):
            self.c.delete_records(None)

    def open_folder(self) -> None:
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.c.data_dir))):
            self.c.errorOccurred.emit("Open data folder", f"The folder could not be opened: {self.c.data_dir}")
