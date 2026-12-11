"""Analysis History: searchable list of saved analyses with open, export, delete and data-folder actions."""
from __future__ import annotations

from html import escape

from PySide6.QtCore import QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QIcon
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
from brainmri.ui.theme import Color, Space
from brainmri.ui.thumbnails import original_available, record_thumbnail, stored_input
from brainmri.ui.widgets.basic import Banner, Card, EmptyState, ScrollPanel, button, label, plain_tooltip
from brainmri.ui.widgets.data import InfoGrid
from brainmri.ui.widgets.image_view import ImageView
from brainmri.ui.widgets.layouts import FlowLayout
from brainmri.ui.widgets.page import Page


def _missing_text(rec: HistoryRecord) -> str:
    where = f" ({rec.image_path})" if rec.image_path else ""
    return (f"The original image is no longer at its saved location{where}. The saved result and its stored "
            "analysed image are still available, so the analysis can be opened and exported.")



def _second_opinion(rec: HistoryRecord) -> str:
    """Plain agreement line for a saved analysis (from its stored predictions)."""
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
        return "Not available"
    verdict = "Agrees" if second.predicted_index == main.predicted_index else "Differs"
    name = MODEL_SPECS[other_model(main_key)].display_name
    return f"{verdict} ({name}: {display_name(second.predicted_index)}, {pct(second.confidence)})"


COLUMNS = ("Image", "Date", "File name", "Result", "Original file")
_ID_ROLE = Qt.ItemDataRole.UserRole
THUMB = 40
DETAILS_MIN_PAGE_WIDTH = 1000   # narrower pages hide the details panel so the table keeps readable columns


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

        # Table (scrolls internally) and a details panel for the selected analysis.
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        list_page = QWidget()
        row = QHBoxLayout(list_page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(Space.L)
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
        self.table.setIconSize(QSize(THUMB, THUMB))
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(THUMB + 10)
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(48)
        modes = [QHeaderView.ResizeMode.ResizeToContents, QHeaderView.ResizeMode.ResizeToContents,
                 QHeaderView.ResizeMode.Stretch, QHeaderView.ResizeMode.ResizeToContents,
                 QHeaderView.ResizeMode.ResizeToContents]
        for i, mode in enumerate(modes):
            header.setSectionResizeMode(i, mode)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.doubleClicked.connect(lambda _idx: self.open_selected())
        row.addWidget(self.table, 3)

        self.details_card = Card("Selected analysis", "", padding=Space.L, spacing=Space.M)
        self.details_card.setMinimumWidth(300)
        self.details_stack = QStackedWidget()
        self.details_hint = label("Select an analysis to see its stored image and details.", "secondary")
        self.details_hint.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self.details_stack.addWidget(self.details_hint)
        detail = QWidget()
        dl = QVBoxLayout(detail)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(Space.M)
        self.preview = ImageView("Stored image missing", min_height=140, fill=True)
        dl.addWidget(self.preview, 1)
        self.detail_result = label("", "card-title")
        dl.addWidget(self.detail_result)
        self.info_panel = info_panel = ScrollPanel(spacing=Space.M, fit_content=True)
        self.missing = Banner("", "warning")
        self.missing.hide()
        info_panel.body.addWidget(self.missing)
        self.detail_info = InfoGrid(key_width=96)
        info_panel.body.addWidget(self.detail_info)
        dl.addWidget(info_panel)
        self.details_stack.addWidget(detail)
        self.details_card.body.addWidget(self.details_stack, 1)
        row.addWidget(self.details_card, 2)
        self.stack.addWidget(list_page)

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
        self.details_card.setVisible(self.width() >= DETAILS_MIN_PAGE_WIDTH)

    def refresh(self) -> None:
        h = self.c.history
        records = h.list(search=self.search.text().strip(), predicted_class=self.class_filter.currentData())
        self._records = {rec.id: rec for rec in records}
        selected = set(self.selected_ids())
        dpr = self.devicePixelRatioF() or 1.0
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(records))
        for r, rec in enumerate(records):
            available = original_available(rec)
            result = f"{display_name(rec.predicted_class)} · {pct(rec.confidence)}"
            cells = ["", local_time(rec.created_at), rec.image_name, result, "Available" if available else "Missing"]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(_ID_ROLE, rec.id)
                if c == 0:
                    thumb = record_thumbnail(h, rec, THUMB, dpr)
                    if thumb is not None:
                        item.setIcon(QIcon(thumb))
                        item.setToolTip(f"Analysis #{rec.id}")
                    else:
                        item.setText("—")
                        item.setToolTip("The stored image of this analysis is missing")
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                elif c == 2:
                    item.setToolTip(plain_tooltip(f"#{rec.id} · {rec.image_name}"))
                elif c == 4:
                    item.setForeground(QColor(Color.SUCCESS if available else Color.WARNING))
                    item.setToolTip(plain_tooltip(
                        f"Found at {rec.image_path}" if available else _missing_text(rec)))
                else:
                    item.setToolTip(plain_tooltip(text))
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
        ids = self.selected_ids()
        self._update_buttons()
        if len(ids) != 1 or ids[0] not in self._records:
            self.details_card.set_subtitle(f"{len(ids)} analyses selected" if len(ids) > 1 else "")
            self.details_stack.setCurrentIndex(0)
            return
        rec = self._records[ids[0]]
        self.details_card.set_subtitle(f"Analysis #{rec.id}")
        self.details_stack.setCurrentIndex(1)
        self.preview.set_image(stored_input(self.c.history, rec), "The stored image of this analysis is missing")
        self.detail_result.setText(f"{display_name(rec.predicted_class)} · {pct(rec.confidence)}")
        available = original_available(rec)
        self.missing.setVisible(not available)
        if not available:
            self.missing.set_message(escape(_missing_text(rec)), "warning")
        self.detail_info.set_rows([
            ("Date", local_time(rec.created_at, seconds=True)), ("File name", rec.image_name),
            ("Original file", rec.image_path or "Not recorded"), ("Dimensions", f"{rec.image_width} × "
                                                                               f"{rec.image_height} px"),
            ("Model", MODEL_SPECS[rec.primary_model].display_name if rec.primary_model in MODEL_SPECS
             else rec.primary_model),
            ("Second opinion", _second_opinion(rec))])
        self.info_panel.updateGeometry()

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
