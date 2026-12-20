#!/usr/bin/env python3
"""
ms408-lab unified CLI runner.

Examples:
  python3 run.py --list
  python3 run.py build_newspaper_reports
  python3 run.py audit_v8_4_h3_pure_ce
  python3 run.py analyze_v8_4a_s1_residual
"""
from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys

REPO_ROOT = Path(__file__).resolve().parent
SCRIPT_DIRS = [
    REPO_ROOT / "scripts" / "core",
    REPO_ROOT / "scripts" / "analysis",
    REPO_ROOT / "scripts" / "audit",
    REPO_ROOT / "scripts" / "newspaper",
]


def _setup_paths() -> None:
    for d in SCRIPT_DIRS:
        p = str(d)
        if p not in sys.path:
            sys.path.insert(0, p)


def _discover() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for d in SCRIPT_DIRS:
        if d.exists():
            for f in sorted(d.glob("*.py")):
                found[f.stem] = f
    return found


def main() -> None:
    scripts = _discover()
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "--list"):
        print("ms408-lab scripts (usage: python3 run.py <script_name> [args...]):\n")
        for d in SCRIPT_DIRS:
            files = sorted(d.glob("*.py"))
            print(f"[{d.relative_to(REPO_ROOT)}] ({len(files)} files)")
            for f in files:
                print(f"  - {f.stem}")
            print()
        return

    target_name = Path(sys.argv[1]).stem
    if target_name not in scripts:
        sys.stderr.write(f"Error: script '{sys.argv[1]}' not found. Run 'python3 run.py --list'.\n")
        sys.exit(2)

    os.chdir(REPO_ROOT)
    _setup_paths()
    target = scripts[target_name]
    sys.argv = [str(target)] + sys.argv[2:]
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
