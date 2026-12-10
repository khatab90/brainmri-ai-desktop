"""Domain errors. Each carries a message that is safe to show to the user."""
from __future__ import annotations


class BrainMRIError(Exception):
    """Base class for expected, user-presentable failures."""


class ImageValidationError(BrainMRIError):
    """The selected file is not a usable image (unsupported, corrupted, degenerate, too large)."""


class ModelLoadError(BrainMRIError):
    """A model file is missing, fails its integrity check, or does not match the architecture."""


class EvaluationDataError(BrainMRIError):
    """Saved evaluation artifacts are missing or inconsistent."""


class HistoryError(BrainMRIError):
    """The local analysis history could not be read or written."""


class ReportError(BrainMRIError):
    """A PDF report could not be generated."""
