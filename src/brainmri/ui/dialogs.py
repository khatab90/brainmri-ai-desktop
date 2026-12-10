"""Native dialogs in one place (tests replace these functions to avoid modal event loops)."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget

from brainmri.core.preprocessing import SUPPORTED_EXTENSIONS

IMAGE_FILTER = "Images (" + " ".join(f"*{e}" for e in SUPPORTED_EXTENSIONS) + ")"


def open_image_path(parent: QWidget | None, directory: str = "") -> str:
    path, _ = QFileDialog.getOpenFileName(parent, "Select an MRI image", directory,
                                          f"{IMAGE_FILTER};;PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp)")
    return path


def save_path(parent: QWidget | None, title: str, suggested: str, file_filter: str) -> str:
    path, _ = QFileDialog.getSaveFileName(parent, title, suggested, file_filter)
    return path


def confirm(parent: QWidget | None, title: str, text: str, ok_text: str = "Delete") -> bool:
    box = QMessageBox(QMessageBox.Icon.Warning, title, text, QMessageBox.StandardButton.Cancel, parent)
    box.setTextFormat(Qt.TextFormat.PlainText)
    ok = box.addButton(ok_text, QMessageBox.ButtonRole.DestructiveRole)
    box.setDefaultButton(QMessageBox.StandardButton.Cancel)
    box.exec()
    return box.clickedButton() is ok


def show_error(parent: QWidget | None, title: str, text: str) -> QMessageBox:
    """Non-blocking (window-modal) error message, so background work and automation keep running."""
    box = QMessageBox(QMessageBox.Icon.Warning, title, text, QMessageBox.StandardButton.Ok, parent)
    box.setTextFormat(Qt.TextFormat.PlainText)  # messages can contain file names
    box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    box.open()
    return box
