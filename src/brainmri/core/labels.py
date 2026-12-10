"""Class order and display names.

The order is the training order (``common.CLASSES`` in the original project) and is also stored in
every checkpoint. It must never be changed: index ``i`` of every probability vector refers to
``CLASSES[i]``.
"""
from __future__ import annotations

CLASSES: tuple[str, ...] = ("glioma", "meningioma", "notumor", "pituitary")
DISPLAY_NAMES: dict[str, str] = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary Tumor",
}
NUM_CLASSES = len(CLASSES)


def display_name(cls: str | int) -> str:
    key = CLASSES[cls] if isinstance(cls, int) else cls
    return DISPLAY_NAMES[key]


def display_names() -> list[str]:
    return [DISPLAY_NAMES[c] for c in CLASSES]
