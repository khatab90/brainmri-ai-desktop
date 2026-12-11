"""About dialog (Help menu and Settings): version, intended use, limitations, developer and licences.

Written for end users: no model architecture names, training details or file hashes. The licence texts,
including the attribution the model licence requires, are shipped in the ``licenses`` folder this dialog opens.
"""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from brainmri import APP_NAME, DEVELOPER, __version__
from brainmri.paths import licenses_dir
from brainmri.ui import icons
from brainmri.ui.text import INTENDED_USE
from brainmri.ui.theme import Space
from brainmri.ui.widgets.basic import Banner, ScrollPanel, button, divider, label
from brainmri.ui.widgets.data import InfoGrid

LIMITATIONS = (
    "<ul style='margin-left:-24px'>"
    "<li>Not a medical device. It has not been clinically validated or approved by any regulator.</li>"
    "<li>It does not replace interpretation by a qualified professional, and results must not be used for "
    "clinical decisions.</li>"
    "<li>Confidence shows how strongly the analysis favours a result; it is not the probability that the result "
    "is correct.</li>"
    "<li>Results can be wrong, particularly for images from other scanners, protocols or populations, and for "
    "images that are not brain MRI slices, which the application cannot detect.</li>"
    "<li>Heatmaps show which regions influenced a result. They do not outline tumors and do not prove that a "
    "result is correct.</li></ul>")

LICENCES = (("Application", "MIT License"),
            ("Analysis model files", "CC BY-NC 4.0 — non-commercial use only"),
            ("Third-party components", "Their own licences, listed in the licence folder"))


def open_licences(parent: QWidget | None = None) -> bool:
    folder = licenses_dir()
    return folder is not None and QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


class AboutDialog(QDialog):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(f"About {APP_NAME}")
        self.setMinimumSize(QSize(520, 420))
        self.resize(720, 720)
        root = QVBoxLayout(self)
        root.setContentsMargins(Space.XL, Space.XL, Space.XL, Space.L)
        root.setSpacing(Space.L)

        head = QHBoxLayout()
        head.setSpacing(Space.L)
        logo = QLabel()
        logo.setPixmap(icons.app_icon().pixmap(QSize(48, 48)))
        logo.setFixedSize(48, 48)
        head.addWidget(logo)
        names = QVBoxLayout()
        names.setSpacing(2)
        names.addWidget(label(APP_NAME, "h1", wrap=False))
        names.addWidget(label(f"Version {__version__}", "secondary", wrap=False))
        head.addLayout(names, 1)
        root.addLayout(head)

        panel = ScrollPanel(spacing=Space.M)
        b = panel.body
        b.addWidget(Banner("<b>Research and education use only.</b> Not a medical device and not a diagnosis.",
                           "warning"))
        b.addWidget(label("Intended use", "card-title"))
        b.addWidget(label(INTENDED_USE, "body"))
        b.addWidget(label("Important limitations", "card-title"))
        b.addWidget(label(LIMITATIONS, "body", rich=True))
        b.addWidget(divider())
        b.addWidget(InfoGrid([("Developer", DEVELOPER)], key_width=170))
        b.addWidget(label("Licences", "card-title"))
        b.addWidget(InfoGrid(LICENCES, key_width=170))
        self.licence_button = button("Open licence files", icon_name="external")
        self.licence_button.setEnabled(licenses_dir() is not None)
        self.licence_button.clicked.connect(lambda: open_licences(self))
        row = QHBoxLayout()
        row.addWidget(self.licence_button)
        row.addStretch(1)
        b.addLayout(row)
        root.addWidget(panel, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Close).setCursor(Qt.CursorShape.PointingHandCursor)
        root.addWidget(buttons)
