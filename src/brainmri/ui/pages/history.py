"""Analysis History: searchable list of saved analyses with open, export, delete and data-folder actions."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHeaderView,
    QLineEdit,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from brainmri.core.inference import Prediction
from brainmri.core.labels import CLASSES, display_name
from brainmri.core.model_specs import MODEL_KEYS, MODEL_SPECS, PRIMARY_KEY, other_model
from brainmri.storage.history import HistoryRecord
from brainmri.ui import dialogs, icons
from brainmri.ui.controller import AppController
from brainmri.ui.format import human_bytes, local_time, pct
from brainmri.ui.text import report_file_name
from brainmri.ui.theme import CLASS_COLORS, Color, Space
from brainmri.ui.thumbnails import original_available
from brainmri.ui.widgets.basic import Card, EmptyState, button, label, plain_tooltip
from brainmri.ui.widgets.layouts import FlowLayout
from brainmri.ui.widgets.page import Page


def _missing_text(rec: HistoryRecord) -> str:
    where = f" ({rec.image_path})" if rec.image_path else ""
    return (f"The original image is no longer at its saved location{where}. The saved result and its stored "
            "analysed image are still available, so the analysis can be opened and exported.")



def _second_opinion(rec: HistoryRecord) -> tuple[str, str]:
    """Agreement of a saved analysis (from its stored predictions): a short verdict and a one-line explanation."""
    preds = {}
    for d in rec.predictions:
        try:
            p = Prediction.from_dict(d)
        except (KeyError, TypeError, ValueError):
            continue
        preds[p.model_key] = p
    main_key = rec.primary_model if rec.primary_model in MODEL_KEYS else PRIMARY_KEY
    main, second = preds.get(main_key), preds.get(other_model(main_key))
    if main is None or second is None:
        return "Not available", "No second opinion was recorded for this analysis."
    verdict = "Agrees" if second.predicted_index == main.predicted_index else "Differs"
    name = MODEL_SPECS[other_model(main_key)].display_name
    return verdict, f"{name}: {display_name(second.predicted_index)}, {pct(second.confidence)}"


def _model_name(rec: HistoryRecord) -> str:
    return MODEL_SPECS[rec.primary_model].display_name if rec.primary_model in MODEL_SPECS else rec.primary_model


COLUMNS = ("Date", "File name", "Result", "Confidence", "Model", "Second opinion", "Original file")
FILE_COLUMN, RESULT_COLUMN, MODEL_COLUMN, ORIGINAL_COLUMN = 1, 2, 4, 6
WIDE_PAGE = 960     # narrower pages hide the Model column (named in the result tooltip) so file names stay readable
_ID_ROLE = Qt.ItemDataRole.UserRole


class HistoryPage(Page):
    key = "history"

    def __init__(self, controller: AppController, parent: QWidget | None = None):
        super().__init__("Analysis History", "Analyses saved on this computer. Original images are referenced, "
                         "not copied.", parent)
        self.c = controller
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(200)
        self._debounce.timeout.connect(self.refresh)
        self._records: dict[int, HistoryRecord] = {}

        self.folder_button = button("Open data folder", icon_name="folder",
                                    tooltip="Show the folder that holds the history database")
        self.folder_button.clicked.connect(self.open_folder)
        self.delete_all_button = button("Delete all…", variant="danger", icon_name="trash")
        self.delete_all_button.clicked.connect(self.delete_all)
        for b in (self.folder_button, self.delete_all_button):
            self.header_actions.addWidget(b, 0, Qt.AlignmentFlag.AlignVCenter)

        # Toolbar: search and filter, actions on the selection, and a one-line summary.
        tools = Card(padding=Space.L, spacing=Space.S)
        flow = FlowLayout(h_spacing=Space.S, v_spacing=Space.S)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search by file name")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(180)
        self.search.addAction(icons.icon("search", Color.TEXT_MUTED), QLineEdit.ActionPosition.LeadingPosition)
        self.search.setAccessibleName("Search by file name")
        self.search.textChanged.connect(lambda _t: self._debounce.start())
        flow.addWidget(self.search)
        self.class_filter = QComboBox()
        self.class_filter.setAccessibleName("Filter by result")
        self.class_filter.addItem("All results", None)
        for c in CLASSES:
            self.class_filter.addItem(display_name(c), c)
        self.class_filter.currentIndexChanged.connect(lambda _i: self.refresh())
        flow.addWidget(self.class_filter)
        self.open_button = button("Open", variant="primary", icon_name="external",
                                  tooltip="Open the selected analysis (double-click a row)")
        self.open_button.clicked.connect(self.open_selected)
        self.pdf_button = button("Export report…", icon_name="download")
        self.pdf_button.clicked.connect(self.export_selected)
        self.delete_button = button("Delete", variant="danger", icon_name="trash")
        self.delete_button.clicked.connect(self.delete_selected)
        for b in (self.open_button, self.pdf_button, self.delete_button):
            flow.addWidget(b)
        tools.body.addLayout(flow)
        self.summary = label("", "muted")
        tools.body.addWidget(self.summary)
        self.body.addWidget(tools)

        # The saved analyses: a plain table that scrolls internally.
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setMinimumHeight(180)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.table.setWordWrap(False)
        self.table.setShowGrid(False)
        self.table.setIconSize(QSize(10, 10))             # the result group's colour dot
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(40)
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(48)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for i in range(len(COLUMNS)):
            header.setSectionResizeMode(i, QHeaderView.ResizeMode.Stretch if i == FILE_COLUMN
                                        else QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.doubleClicked.connect(lambda _idx: self.open_selected())
        self.stack.addWidget(self.table)

        self.empty = EmptyState("history", "No saved analyses",
                                "Results you save with “Save to history” appear here.", "New analysis")
        self.empty.action.clicked.connect(lambda: self.navigate.emit("new"))
        empty_page = QWidget()
        empty_lay = QVBoxLayout(empty_page)
        empty_lay.setContentsMargins(0, 0, 0, 0)
        empty_lay.addWidget(self.empty)
        empty_lay.addStretch(1)
        self.stack.addWidget(empty_page)
        self.body.addWidget(self.stack, 1)

        controller.historyChanged.connect(self.refresh)
        controller.busyChanged.connect(self._update_buttons)
        controller.modelsChanged.connect(self._update_buttons)
        self.refresh()

    def on_shown(self) -> None:
        self.refresh()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.table.setColumnHidden(MODEL_COLUMN, self.width() < WIDE_PAGE)

    def refresh(self) -> None:
        h = self.c.history
        records = h.list(search=self.search.text().strip(), predicted_class=self.class_filter.currentData())
        self._records = {rec.id: rec for rec in records}
        selected = set(self.selected_ids())
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(records))
        for r, rec in enumerate(records):
            available = original_available(rec)
            verdict, detail = _second_opinion(rec)
            cells = [(local_time(rec.created_at), f"Analysis #{rec.id}"),
                     (rec.image_name, f"#{rec.id} · {rec.image_name}"),
                     (display_name(rec.predicted_class), f"Result of {_model_name(rec)}"),
                     (pct(rec.confidence), None),
                     (_model_name(rec), "The model that gave the result"),
                     (verdict, detail),
                     ("Available" if available else "Missing",
                      f"Found at {rec.image_path}" if available else _missing_text(rec))]
            for c, (text, tip) in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(_ID_ROLE, rec.id)
                item.setToolTip(plain_tooltip(tip or text))
                if c == ORIGINAL_COLUMN:
                    item.setForeground(QColor(Color.SUCCESS if available else Color.WARNING))
                elif c == RESULT_COLUMN:
                    item.setIcon(icons.dot_icon(CLASS_COLORS.get(rec.predicted_class, Color.TEXT_MUTED)))
                self.table.setItem(r, c, item)
            if rec.id in selected:
                self.table.selectRow(r)
        self.table.blockSignals(False)
        total = h.count()
        filtered = len(records) != total
        self.stack.setCurrentIndex(1 if total == 0 else 0)
        self.summary.setText(f"{total} saved analys{'is' if total == 1 else 'es'}"
                             f"{f' · {len(records)} shown' if filtered else ''} · storage used "
                             f"{human_bytes(h.storage_bytes())}")
        self._selection_changed()

    def _selection_changed(self) -> None:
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
        self.pdf_button.setEnabled(n == 1 and not busy and self.c.analysis_ready)
        self.delete_button.setEnabled(n >= 1 and not busy)
        self.delete_all_button.setEnabled(self.c.history.count() > 0 and not busy)

    # -- actions ------------------------------------------------------------------------------------
    def open_selected(self) -> None:
        ids = self.selected_ids()
        if len(ids) == 1:
            self.c.open_saved(ids[0], "workspace")

    def export_selected(self) -> None:
        ids = self.selected_ids()
        if len(ids) != 1:
            return
        rec = self.c.history.get(ids[0])
        if rec is None:
            self.refresh()
            return
        path = dialogs.save_path(self, "Export report", report_file_name(rec.image_name, rec.id), "PDF (*.pdf)")
        if path:
            self.c.export_saved_pdf(rec.id, path)

    def delete_selected(self) -> None:
        ids = self.selected_ids()
        if not ids:
            return
        what = f"analysis #{ids[0]}" if len(ids) == 1 else f"{len(ids)} analyses"
        if dialogs.confirm(self, "Delete saved analysis", f"Delete {what} from the history? Its stored images are "
                           "removed. The original image file is not touched."):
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
