"""Inference device selection (CUDA when available and allowed, otherwise CPU)."""
from __future__ import annotations

from dataclasses import dataclass

import torch

DEVICE_PREFERENCES = ("auto", "cpu", "cuda")


@dataclass(frozen=True)
class DeviceInfo:
    device: torch.device
    label: str            # e.g. "CPU (8 threads)" or "CUDA: NVIDIA GeForce RTX 3060"
    note: str = ""        # explanation when the preference could not be honoured


def cuda_available() -> bool:
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - a broken driver must not crash the app
        return False


def resolve_device(preference: str = "auto") -> DeviceInfo:
    pref = preference if preference in DEVICE_PREFERENCES else "auto"
    if pref in ("auto", "cuda") and cuda_available():
        name = torch.cuda.get_device_name(0)
        return DeviceInfo(torch.device("cuda", 0), f"GPU ({name})")
    note = ""
    if pref == "cuda":
        # Shown to users: plain words (the cause - no NVIDIA card, no driver or a CPU-only build - is logged).
        note = "The graphics card is not available, so images are analysed on the CPU."
    return DeviceInfo(torch.device("cpu"), cpu_label(torch.get_num_threads()), note)


def cpu_label(threads: int) -> str:
    return f"CPU ({threads} thread{'' if threads == 1 else 's'})"
