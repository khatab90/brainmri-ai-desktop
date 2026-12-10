"""Background execution off the GUI thread.

Two single-thread pools: ``compute`` serialises all PyTorch work (model loading, inference, Grad-CAM,
history saving, PDF/PNG export) and ``io`` runs light file/numpy work (image validation, evaluation
bundle loading, history file operations). Results and errors come back to the GUI thread through
queued Qt signals. Expected failures (:class:`BrainMRIError`) are shown with their own message; any
other exception is logged with its traceback and reported with a generic message and the log path.
"""
from __future__ import annotations

import itertools
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot

from brainmri.core.errors import BrainMRIError

log = logging.getLogger(__name__)


class _Signals(QObject):
    finished = Signal(int, object)
    failed = Signal(int, str)
    progress = Signal(int, int, str)


class _Task(QRunnable):
    def __init__(self, task_id: int, description: str, fn: Callable[..., Any], signals: _Signals,
                 wants_progress: bool, log_file: Path | None):
        super().__init__()
        self.setAutoDelete(True)
        self._id, self._description, self._fn = task_id, description, fn
        self._signals, self._wants_progress, self._log_file = signals, wants_progress, log_file

    def run(self) -> None:
        try:
            if self._wants_progress:
                result = self._fn(lambda step, text: self._signals.progress.emit(self._id, int(step), str(text)))
            else:
                result = self._fn()
        except BrainMRIError as e:
            log.warning("Failed while %s: %s", self._description, e)
            self._signals.failed.emit(self._id, str(e))
        except Exception:
            log.exception("Unexpected error while %s", self._description)
            where = f"\n\nDetails were written to the log file:\n{self._log_file}" if self._log_file else ""
            self._signals.failed.emit(self._id, f"An unexpected error occurred while {self._description}.{where}")
        else:
            self._signals.finished.emit(self._id, result)


@dataclass
class _Pending:
    signals: _Signals
    on_done: Callable[[Any], None] | None
    on_error: Callable[[str], None] | None
    on_progress: Callable[[int, str], None] | None
    compute: bool


class TaskRunner(QObject):
    """Submits callables to the background pools and dispatches their outcome on the GUI thread."""

    busyChanged = Signal(bool)  # noqa: N815 - Qt signal naming
    unhandledError = Signal(str)  # noqa: N815 - failure of a task submitted without on_error

    def __init__(self, log_file: Path | None = None, parent: QObject | None = None):
        super().__init__(parent)
        self._log_file = log_file
        self._compute = QThreadPool(self)
        self._compute.setMaxThreadCount(1)
        self._io = QThreadPool(self)
        self._io.setMaxThreadCount(1)
        self._ids = itertools.count(1)
        self._pending: dict[int, _Pending] = {}
        self._accepting = True

    @property
    def busy(self) -> bool:
        """True while PyTorch work is queued or running."""
        return any(p.compute for p in self._pending.values())

    def submit(self, description: str, fn: Callable[..., Any], on_done: Callable[[Any], None] | None = None,
               on_error: Callable[[str], None] | None = None, *, compute: bool = True,
               on_progress: Callable[[int, str], None] | None = None) -> int:
        """Run ``fn`` in the background. ``description`` completes "error while <description>"."""
        if not self._accepting:
            return 0
        task_id = next(self._ids)
        signals = _Signals()
        signals.finished.connect(self._on_finished)
        signals.failed.connect(self._on_failed)
        signals.progress.connect(self._on_progress)
        was_busy = self.busy
        self._pending[task_id] = _Pending(signals, on_done, on_error, on_progress, compute)
        task = _Task(task_id, description, fn, signals, on_progress is not None, self._log_file)
        (self._compute if compute else self._io).start(task)
        if compute and not was_busy:
            self.busyChanged.emit(True)
        return task_id

    def _complete(self, task_id: int) -> _Pending | None:
        was_busy = self.busy
        pending = self._pending.pop(task_id, None)
        if was_busy and not self.busy:
            self.busyChanged.emit(False)
        return pending

    @Slot(int, object)
    def _on_finished(self, task_id: int, result: object) -> None:
        pending = self._complete(task_id)
        if pending and pending.on_done and self._accepting:
            pending.on_done(result)

    @Slot(int, str)
    def _on_failed(self, task_id: int, message: str) -> None:
        pending = self._complete(task_id)
        if pending is None or not self._accepting:
            return
        if pending.on_error:
            pending.on_error(message)
        else:
            self.unhandledError.emit(message)

    @Slot(int, int, str)
    def _on_progress(self, task_id: int, step: int, text: str) -> None:
        pending = self._pending.get(task_id)
        if pending and pending.on_progress:
            pending.on_progress(step, text)

    def wait_idle(self, timeout_ms: int) -> bool:
        return self._compute.waitForDone(timeout_ms) and self._io.waitForDone(timeout_ms)

    def shutdown(self, timeout_ms: int = 15000) -> bool:
        """Drop queued tasks and wait for running ones; returns False if they did not finish in time."""
        self._accepting = False
        self._compute.clear()
        self._io.clear()
        ok = self.wait_idle(timeout_ms)
        if not ok:
            log.warning("Background work did not finish within %d ms during shutdown", timeout_ms)
        return ok
