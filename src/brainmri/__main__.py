"""Command-line entry point.

    brainmri-ai                       start the desktop application
    brainmri-ai --self-test [OUT]     headless self-test (no window), JSON report, exit code 0/1
    brainmri-ai --smoke-ui OUTDIR     automated UI smoke run with screenshots, exit code 0/1
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

# Never let timm/huggingface reach the network: all weights are bundled.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from brainmri import APP_NAME, __version__  # noqa: E402


def _ensure_streams() -> None:
    """Windowed (no-console) builds have no stdout/stderr; give argparse and prints a sink."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - lives for the process
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="brainmri-ai", description=f"{APP_NAME} — research brain MRI classification")
    p.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")
    p.add_argument("--self-test", nargs="?", const="", metavar="OUT.json",
                   help="run the headless self-test, optionally writing the JSON report to OUT.json")
    p.add_argument("--smoke-ui", metavar="OUTDIR", help="run the automated UI smoke test and save evidence to OUTDIR")
    p.add_argument("--smoke-sizes", default="1920x1080,1366x768,min", metavar="WxH,...",
                   help="window sizes for --smoke-ui screenshots ('min' = minimum size); default: %(default)s")
    return p


def main(argv: list[str] | None = None) -> int:
    _ensure_streams()
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.self_test is not None:
        from brainmri.selftest import run_self_test
        return run_self_test(Path(args.self_test) if args.self_test else None)

    smoke_dir: Path | None = None
    temp_data: str | None = None
    if args.smoke_ui:
        smoke_dir = Path(args.smoke_ui).resolve()
        smoke_dir.mkdir(parents=True, exist_ok=True)
        if not os.environ.get("BRAINMRI_DATA_DIR"):
            temp_data = tempfile.mkdtemp(prefix="brainmri-smoke-data-")
            os.environ["BRAINMRI_DATA_DIR"] = temp_data   # never touch the real history in a smoke run

    from brainmri.ui.app import run_gui
    sizes = [s.strip() for s in args.smoke_sizes.split(",") if s.strip()]
    code = run_gui([sys.argv[0]], smoke_dir=smoke_dir, smoke_sizes=sizes)   # no Qt options from the command line
    if temp_data:
        log_file = Path(temp_data) / "logs" / "brainmri.log"
        logging.shutdown()
        if log_file.is_file() and smoke_dir is not None:
            shutil.copyfile(log_file, smoke_dir / "smoke.log")
        shutil.rmtree(temp_data, ignore_errors=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
