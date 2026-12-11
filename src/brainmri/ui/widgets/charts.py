"""Embedded matplotlib charts (FigureCanvasQTAgg + Figure, no pyplot), styled by :mod:`brainmri.ui.theme`."""
from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from PySide6.QtCore import QSize
from PySide6.QtWidgets import QSizePolicy, QWidget

from brainmri.ui.theme import CHART_DPI, CONFUSION_COLORS, Color

# A canvas can be drawn once before Qt has laid it out (zero size); the next resize redraws it correctly.
warnings.filterwarnings("ignore", message="constrained_layout not applied", category=UserWarning)


class ChartCanvas(FigureCanvasQTAgg):
    """A chart that resizes with its container.

    By default its height follows its width within [min_height, max_height]; ``fill=True`` makes it take
    whatever space its layout gives it, asking only for ``min_height``.
    """

    def __init__(self, *, aspect: float = 0.72, min_height: int = 260, max_height: int = 460, fill: bool = False,
                 parent: QWidget | None = None):
        super().__init__(Figure(dpi=CHART_DPI, layout="constrained", facecolor=Color.SURFACE))
        if parent is not None:
            self.setParent(parent)
        self._aspect, self._min_h, self._max_h = aspect, min_height, max_height
        self._fill = fill
        if fill:
            sp = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        else:
            sp = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            sp.setHeightForWidth(True)
        self.setSizePolicy(sp)
        self.setMinimumSize(200, min_height)
        self.figure.get_layout_engine().set(w_pad=0.06, h_pad=0.06)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return not self._fill

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        if self._fill:
            return -1
        return int(max(self._min_h, min(self._max_h, width * self._aspect)))

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(480, self._min_h if self._fill else self.heightForWidth(480))

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(200, self._min_h)

    def new_axes(self, nrows: int = 1, ncols: int = 1):
        self.figure.clear()
        return self.figure.subplots(nrows, ncols)

    def show_message(self, text: str) -> None:
        self.figure.clear()
        self.figure.text(0.5, 0.5, text, ha="center", va="center", color=Color.TEXT_MUTED, fontsize=10, wrap=True)
        self.draw_idle()


_CONFUSION_CMAP = LinearSegmentedColormap.from_list("brainmri", CONFUSION_COLORS)
NARROW_CHART = 460
"""Below this width (px) charts draw their category labels single-line at an angle instead of wrapped."""


def draw_grouped_bars(canvas: ChartCanvas, categories: Sequence[str], series: Sequence[tuple[str, Sequence[float],
                      str]], *, title: str = "", ylabel: str = "", ymin: float = 0.0, ymax: float = 1.0,
                      value_fmt: str = "{:.3f}", label_size: float = 8.0, percent_axis: bool = False,
                      xrotation: float = 0) -> None:
    """Bars grouped by category, one colour per series; values annotated above the bars.

    The legend sits above the plot, so category labels wrapped onto two lines never run into it.
    """
    ax = canvas.new_axes()
    n = len(series)
    x = np.arange(len(categories))
    width = 0.8 / max(n, 1)
    for i, (name, values, color) in enumerate(series):
        bars = ax.bar(x + (i - (n - 1) / 2) * width, values, width * 0.92, label=name, color=color, zorder=2)
        ax.bar_label(bars, labels=[value_fmt.format(v) for v in values], padding=2, fontsize=label_size,
                     color=Color.TEXT_SECONDARY)
    ax.set_xticks(x, categories, rotation=xrotation, ha="right" if xrotation else "center", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    span = ymax - ymin
    ax.set_ylim(ymin, ymax + span * 0.1)
    if percent_axis:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=max(n, 1), frameon=False, borderaxespad=0.2)
    canvas.draw_idle()


def draw_confusion(canvas: ChartCanvas, cm: np.ndarray, labels: Sequence[str], *, normalize: bool = False,
                   title: str = "", xlabel: str = "Predicted class", ylabel: str = "True class",
                   colorbar: bool = True, xrotation: float = 20, square: bool = True,
                   xticklabels: Sequence[str] | None = None) -> None:
    """Heatmap with counts (or row-normalised recall); rows = true class, columns = predicted class.

    ``square=False`` lets the cells stretch to the available width, which keeps the labels readable in
    short, wide charts. ``xticklabels`` replaces ``labels`` on the horizontal axis only."""
    ax = canvas.new_axes()
    cm = np.asarray(cm, dtype=np.float64)
    if normalize:
        sums = cm.sum(axis=1, keepdims=True)
        data = np.divide(cm, sums, out=np.zeros_like(cm), where=sums > 0)
        vmax = 1.0
    else:
        data = cm
        vmax = float(cm.max()) if cm.size else 1.0
    im = ax.imshow(data, cmap=_CONFUSION_CMAP, vmin=0, vmax=vmax, aspect="equal" if square else "auto")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    k = len(labels)
    ax.set_xticks(range(k), labels if xticklabels is None else xticklabels, rotation=xrotation,
                  ha="right" if xrotation else "center", rotation_mode="anchor")
    ax.set_yticks(range(k), labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(length=0)
    for i in range(k):
        for j in range(k):
            v = data[i, j]
            text = f"{v:.1%}" if normalize else f"{int(cm[i, j])}"
            dark = v > 0.55 * vmax
            ax.text(j, i, text, ha="center", va="center", fontsize=9,
                    color="white" if dark else Color.TEXT, fontweight="bold" if i == j else "normal")
    # The colour bar is attached to the image itself (an inset axis), so the pair stays together and centred
    # when the chart is wider than the square matrix.
    if colorbar:
        cb = canvas.figure.colorbar(im, cax=ax.inset_axes([1.04, 0.0, 0.045, 1.0]))
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8, length=0)
        if normalize:
            cb.ax.yaxis.set_major_formatter(lambda v, _pos: f"{v:.0%}")
    if title:
        ax.set_title(title, loc="left")
    canvas.draw_idle()


def draw_roc(canvas: ChartCanvas, curves: Sequence[tuple[str, np.ndarray, np.ndarray, float | None, str]],
             *, title: str = "") -> None:
    """One-vs-rest ROC curves: (label, fpr, tpr, auc, colour)."""
    ax = canvas.new_axes()
    ax.plot([0, 1], [0, 1], linestyle="--", color=Color.BORDER_STRONG, linewidth=1, label="Chance")
    for name, fpr, tpr, auc, color in curves:
        auc_txt = f"AUC {auc:.4f}" if auc is not None else "AUC undefined"
        ax.plot(fpr, tpr, color=color, linewidth=1.8, label=f"{name} ({auc_txt})")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower right")
    if title:
        ax.set_title(title, loc="left")
    canvas.draw_idle()


def draw_curves(canvas: ChartCanvas, epochs: Sequence[float], series: Sequence[tuple[str, Sequence[float], str]],
                *, best_epoch: int | None = None, title: str = "", ylabel: str = "") -> None:
    """Line chart over epochs with an optional dashed marker at the selected (best) epoch."""
    ax = canvas.new_axes()
    for name, values, color in series:
        ax.plot(epochs, values, color=color, linewidth=1.8, marker="o", markersize=3, label=name)
    if best_epoch is not None:
        ax.axvline(best_epoch, color=Color.TEXT_MUTED, linestyle="--", linewidth=1)
        ax.annotate(f"selected epoch {best_epoch}", xy=(best_epoch, 1), xycoords=("data", "axes fraction"),
                    xytext=(4, -12), textcoords="offset points", fontsize=8, color=Color.TEXT_SECONDARY)
    ax.set_xlabel("Epoch")
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.legend(loc="best")
    if title:
        ax.set_title(title, loc="left")
    canvas.draw_idle()
