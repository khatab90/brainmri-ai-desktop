"""Image loading, validation and model-input preprocessing.

This reproduces the original training/evaluation pipeline exactly:

1. ``audit_and_split.process_file``: decode, apply EXIF orientation, convert to 8-bit grayscale
   (``to_gray``), pad to a centred black square and resize to 256x256 with Lanczos
   (``square_resize``). The training cache ``cache_256.zip`` holds exactly these images.
2. ``data.build_transforms(train=False)``: ``torchvision.transforms.v2.Resize(224, antialias=True)``
   on the uint8 tensor of shape (1, 256, 256).
3. ``data.GPUNormalize``: divide by 255, replicate the channel to 3 channels and normalise with the
   checkpoint's mean/std (ImageNet values).

Steps 1 and 2 are model-independent; step 3 uses the mean/std stored with each model.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.transforms import v2 as T

from brainmri.core.errors import ImageValidationError

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp")
CACHE_SIZE = 256          # side of the square grayscale image the models were trained from
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_PIXELS = 25_000_000   # refuse decompression bombs well below Pillow's own limit
ELONGATED_RATIO = 2.0     # warn when the long side exceeds this multiple of the short side
MAX_SIDE = 8192           # bounds the padded square (max side squared) and derived arrays
OPEN_FORMATS = ("PNG", "JPEG", "BMP")              # the only Pillow decoders that may ever run
ALLOWED_FORMATS = (*OPEN_FORMATS, "MPO")           # MPO = multi-picture JPEG, produced by the JPEG opener
MIN_SIDE = 32             # same thresholds the original audit used to reject degenerate images
MIN_STD = 1.0


@dataclass(frozen=True)
class LoadedImage:
    """A validated input image and the model-independent preprocessing result."""

    path: Path | None
    file_name: str
    file_sha256: str
    file_size: int
    format: str
    mode: str
    width: int
    height: int
    was_color: bool
    gray256: np.ndarray            # uint8 (256, 256): the exact training-cache representation
    warnings: tuple[str, ...] = field(default_factory=tuple)


def to_gray(im: Image.Image) -> tuple[Image.Image, bool]:
    """Convert to 8-bit grayscale; return (gray, was_color). Identical to the training code."""
    was_color = False
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(im, dtype=np.float64)
        lo, hi = np.percentile(arr, 0.5), np.percentile(arr, 99.5)
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255
        return Image.fromarray(arr.astype(np.uint8), "L"), False
    if im.mode in ("RGBA", "LA", "P", "PA"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
    if im.mode in ("RGB", "CMYK", "YCbCr"):
        rgb = np.asarray(im.convert("RGB"), dtype=np.int16)
        diff = max(np.abs(rgb[..., 0] - rgb[..., 1]).max(), np.abs(rgb[..., 1] - rgb[..., 2]).max())
        was_color = bool(diff > 8)
        return im.convert("L"), was_color
    return im.convert("L"), False


def square_resize(gray: Image.Image, size: int = CACHE_SIZE) -> Image.Image:
    """Zero-pad to a centred square (aspect ratio kept) and Lanczos-resize. Identical to training."""
    w, h = gray.size
    s = max(w, h)
    canvas = Image.new("L", (s, s), 0)
    canvas.paste(gray, ((s - w) // 2, (s - h) // 2))
    return canvas.resize((size, size), Image.Resampling.LANCZOS)


def _decode(data: bytes, name: str) -> tuple[Image.Image, str, int]:
    """Decode and fully load; return (EXIF-oriented image, format, frame count)."""
    try:
        # formats= restricts Pillow to the allowed decoders, so content disguised under an allowed
        # extension (EPS, TIFF, ...) is refused before any other decoder runs.
        with Image.open(io.BytesIO(data), formats=OPEN_FORMATS) as probe:
            probe.verify()
        im = Image.open(io.BytesIO(data), formats=OPEN_FORMATS)
        if im.width * im.height > MAX_PIXELS or max(im.width, im.height) > MAX_SIDE:
            raise ImageValidationError(
                f"'{name}' is {im.width}x{im.height} pixels; images above {MAX_PIXELS:,} pixels or "
                f"{MAX_SIDE} px per side are refused.")
        im.load()
    except ImageValidationError:
        raise
    except UnidentifiedImageError as e:
        raise ImageValidationError(
            f"'{name}' is not a readable PNG, JPEG or BMP image (unsupported or corrupted content).") from e
    except Image.DecompressionBombError as e:
        raise ImageValidationError(f"'{name}' is too large to decode safely.") from e
    except (OSError, SyntaxError, ValueError) as e:
        raise ImageValidationError(f"'{name}' appears to be corrupted: {e}") from e
    fmt = (im.format or Path(name).suffix.lstrip(".")).upper()
    frames = int(getattr(im, "n_frames", 1))
    return ImageOps.exif_transpose(im), fmt, frames


def load_image_bytes(data: bytes, file_name: str, path: Path | None = None) -> LoadedImage:
    """Validate raw image bytes and compute the 256x256 grayscale model source."""
    if not data:
        raise ImageValidationError(f"'{file_name}' is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise ImageValidationError(
            f"'{file_name}' is {len(data) / 1e6:.1f} MB; files above {MAX_FILE_BYTES // (1024 * 1024)} MB "
            "are refused.")
    im, fmt, frames = _decode(data, file_name)
    if fmt not in ALLOWED_FORMATS:   # defence in depth; _decode already restricts the decoders
        raise ImageValidationError(f"'{file_name}' is a {fmt} file; supported formats are PNG, JPEG and BMP.")
    warnings: list[str] = []
    if frames > 1:
        warnings.append("The file contains several frames; only the first frame is analysed.")
    mode = im.mode
    gray, was_color = to_gray(im)
    arr = np.asarray(gray)
    if min(arr.shape) < MIN_SIDE:
        raise ImageValidationError(
            f"'{file_name}' is only {arr.shape[1]}x{arr.shape[0]} pixels; at least {MIN_SIDE} px per side "
            "is required.")
    if float(arr.std()) < MIN_STD:
        raise ImageValidationError(f"'{file_name}' is blank or almost uniform and cannot be analysed.")
    if was_color:
        warnings.append("The image contains colour. Brain MRI slices are normally grayscale; the image was "
                        "converted to grayscale exactly as in training, but it may not be an MRI slice.")
    h, w = arr.shape
    if max(w, h) > ELONGATED_RATIO * min(w, h):
        warnings.append(f"The image is {w} × {h} pixels. It is zero-padded to a square exactly as in training, so the "
                        f"content fills only {min(w, h) / max(w, h):.0%} of the model input; the training slices were "
                        "close to square, so the prediction may be unreliable.")
    gray256 = np.asarray(square_resize(gray), dtype=np.uint8).copy()
    return LoadedImage(path=path, file_name=file_name, file_sha256=hashlib.sha256(data).hexdigest(),
                       file_size=len(data), format=fmt, mode=mode, width=im.width, height=im.height,
                       was_color=was_color, gray256=gray256, warnings=tuple(warnings))


def load_image(path: str | Path) -> LoadedImage:
    """Read and validate an image file. The file is opened read-only and never modified."""
    p = Path(path)
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ImageValidationError(
            f"'{p.name}' has an unsupported extension; choose a PNG, JPG, JPEG or BMP file.")
    if not p.is_file():
        raise ImageValidationError(f"'{p}' does not exist or is not a file.")
    size = p.stat().st_size
    if size > MAX_FILE_BYTES:
        raise ImageValidationError(
            f"'{p.name}' is {size / 1e6:.1f} MB; files above {MAX_FILE_BYTES // (1024 * 1024)} MB are refused.")
    try:
        data = p.read_bytes()
    except OSError as e:
        raise ImageValidationError(f"'{p.name}' could not be read: {e.strerror or e}") from e
    return load_image_bytes(data, p.name, p)


def load_gray_original(path: str | Path, expected_sha256: str, max_side: int = 2048) -> np.ndarray | None:
    """Grayscale original (EXIF-oriented, as in training) for display overlays, or None.

    Returns None if the file is gone, unreadable, or no longer has the analysed SHA-256. Images larger than
    ``max_side`` are downscaled (aspect ratio kept) because the result is only used for display.
    """
    p = Path(path)
    try:
        if not p.is_file() or p.stat().st_size > MAX_FILE_BYTES:
            return None
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_sha256:
            return None
        im, _, _ = _decode(data, p.name)
    except (OSError, ImageValidationError):
        return None
    gray, _ = to_gray(im)
    if max(gray.size) > max_side:
        scale = max_side / max(gray.size)
        gray = gray.resize((max(1, round(gray.width * scale)), max(1, round(gray.height * scale))),
                           Image.Resampling.LANCZOS)
    return np.asarray(gray, dtype=np.uint8).copy()


def from_gray256(gray256: np.ndarray, file_name: str = "stored image") -> LoadedImage:
    """Wrap an already preprocessed 256x256 grayscale array (e.g. from history or the training cache)."""
    arr = np.asarray(gray256)
    if arr.shape != (CACHE_SIZE, CACHE_SIZE) or arr.dtype != np.uint8:
        raise ImageValidationError(f"expected a uint8 {CACHE_SIZE}x{CACHE_SIZE} array, got {arr.dtype} {arr.shape}")
    return LoadedImage(path=None, file_name=file_name, file_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),
                       file_size=arr.nbytes, format="PNG", mode="L", width=CACHE_SIZE, height=CACHE_SIZE,
                       was_color=False, gray256=arr.copy())


def resize_uint8(gray256: np.ndarray, img_size: int) -> torch.Tensor:
    """Evaluation transform of the original project: uint8 (1, H, W) -> Resize(img_size) -> uint8."""
    x = torch.from_numpy(np.array(gray256, dtype=np.uint8, copy=True)).unsqueeze(0)
    return T.Resize(img_size, antialias=True)(x)


def to_model_input(gray256: np.ndarray, img_size: int, mean, std) -> torch.Tensor:
    """Return the float tensor (1, 3, img_size, img_size) exactly as the model saw it in evaluation."""
    x = resize_uint8(gray256, img_size).unsqueeze(0)                     # (1, 1, S, S) uint8
    x = x.float().div_(255.0).expand(-1, 3, -1, -1)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return ((x - mean_t) / std_t).contiguous()



