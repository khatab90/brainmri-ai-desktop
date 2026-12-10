"""Validate a --self-test JSON report and compare its phantom outputs with the golden values.

    python packaging/check_selftest.py selftest.json tests/golden/phantom_outputs.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

TOL = 1e-4


def main() -> int:
    report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    golden = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["phantom"]
    ok = bool(report.get("ok")) and bool(report.get("finished"))
    if not report.get("finished"):
        print(f"FAIL self-test did not finish (last check started: {report.get('running')})")
    for message in report.get("qt_messages", []):
        print(f"Qt: {message}")
    for name, c in report["checks"].items():
        print(f"{'PASS' if c['ok'] else 'FAIL'} {name}: {c.get('detail', c.get('error'))}")
    for key, g in golden.items():
        got = report["phantom"].get(key, {}).get("probabilities")
        if got is None:
            print(f"FAIL {key}: no phantom output")
            ok = False
            continue
        diff = max(abs(a - b) for a, b in zip(got, g["probabilities"], strict=True))
        good = diff <= TOL
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} golden {key}: max |dp| = {diff:.2e} (tolerance {TOL})")
    print("self-test:", "PASSED" if ok else "FAILED", f"({report.get('platform')}, frozen={report.get('frozen')})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
