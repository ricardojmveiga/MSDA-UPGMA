#!/usr/bin/env python3
"""
run_tests.py - cross-platform test runner for the MSDA-UPGMA bundle.

Works on Windows, macOS, and Linux with a single command (no bash required):

    python tests/run_tests.py            # run the suite in the current interpreter
    python tests/run_tests.py --setup    # create a local venv, install deps, then run
    python tests/run_tests.py -k table2  # pass-through args to pytest

`--setup` picks the current interpreter (use Python 3.11-3.13; 3.14 is too new for some
sci-stack wheels), creates .venv_local next to the bundle, installs the cross-platform deps
(numpy/scipy/scikit-learn/KDEpy/pyyaml/pytest + torch), and re-runs itself inside that venv.
The device layer auto-selects CUDA / Intel-XPU / Apple-MPS / CPU.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # .../MSDA-UPGMA/tests
BUNDLE = HERE.parent                            # .../MSDA-UPGMA
DEPS = ["numpy", "scipy", "scikit-learn", "KDEpy", "pyyaml", "pytest", "torch"]


def _venv_python(venv: Path) -> Path:
    # Windows puts the interpreter in Scripts\, POSIX in bin/
    return venv / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")


def setup_and_reexec(passthrough):
    venv = BUNDLE / ".venv_local"
    if not venv.exists():
        print(f">> creating venv at {venv} ({sys.version.split()[0]})")
        subprocess.check_call([sys.executable, "-m", "venv", str(venv)])
    py = _venv_python(venv)
    print(">> installing deps (numpy scipy scikit-learn KDEpy pyyaml pytest torch)")
    subprocess.check_call([str(py), "-m", "pip", "install", "-q", "--upgrade", "pip"])
    # torch may lack a wheel on some platform/python combos; keep going if so (device tests skip)
    subprocess.check_call([str(py), "-m", "pip", "install", "-q", *[d for d in DEPS if d != "torch"]])
    subprocess.call([str(py), "-m", "pip", "install", "-q", "torch"])
    print(">> re-running the suite inside the venv")
    raise SystemExit(subprocess.call([str(py), str(HERE / "run_tests.py"), *passthrough]))


def main(argv):
    args = list(argv)
    if "--setup" in args:
        args.remove("--setup")
        setup_and_reexec(args)
        return 0
    try:
        import importlib.util as u
        sys.path.insert(0, str(BUNDLE / "scripts" / "python"))
        if u.find_spec("torch"):
            import device_utils
            print("device:", device_utils.device_report())
    except Exception as exc:  # torch not installed / import hiccup - the suite still runs on CPU
        print(f"[info] device report unavailable ({exc!r}); device tests will skip if torch is absent")
    return subprocess.call([sys.executable, "-m", "pytest", str(HERE), "-q",
                            "-p", "no:cacheprovider", *args])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
