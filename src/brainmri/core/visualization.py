"""Rendering helpers shared by the UI, saved analyses and PDF reports (no Qt dependency)."""
from __future__ import annotations

import io

import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from brainmri.core.labels import display_name


def png_bytes(arr: np.ndarray) -> bytes:
    """Encode a uint8 grayscale (H, W) or RGB (H, W, 3) array as PNG."""
    mode = "L" if arr.ndim == 2 else "RGB"
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), mode).save(buf, format="PNG")
    return buf.getvalue()


def read_png_gray(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data), formats=("PNG",)) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8).copy()


def gradcam_figure_png(gray: np.ndarray, overlay_rgb: np.ndarray, *, source: str, predicted: int,
                       confidence: float, target: int, image_name: str, dpi: int = 150) -> bytes:
    """Side-by-side figure (image | heatmap overlay) with the analysis source, the result and the heatmap class.

    ``source`` is a plain description such as "Primary analysis"; model architecture names are not shown."""
    fig = Figure(figsize=(9, 4.9), dpi=dpi, facecolor="white")
    axes = fig.subplots(1, 2)
    axes[0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Analysed image", fontsize=11)
    axes[1].imshow(overlay_rgb)
    axes[1].set_title(f"Heatmap for: {display_name(target)}", fontsize=11)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{source} — result {display_name(predicted)} ({confidence:.1%} confidence) — {image_name}",
                 fontsize=11)
    fig.text(0.5, 0.02, "Research use only. The heatmap highlights regions that most influenced this result; "
             "it is not a diagnosis and does not show where a tumor is.", ha="center", fontsize=7.5,
             color="#444444")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()
