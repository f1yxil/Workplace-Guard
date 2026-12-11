"""Dependency-free preflight for the first native Apple Silicon build target."""
from __future__ import annotations

import argparse
import json
import platform
import sys


MIN_MACOS = (14, 0)
TARGET_PYTHON = (3, 12)


def inspect_environment(*, system=None, machine=None, macos=None, python=None, in_venv=None,
                        require_venv=False):
    system = sys.platform if system is None else system
    machine = platform.machine() if machine is None else machine
    macos = platform.mac_ver()[0] if macos is None else macos
    python = tuple(sys.version_info[:3]) if python is None else tuple(python)
    in_venv = sys.prefix != sys.base_prefix if in_venv is None else in_venv
    errors = []
    if system != "darwin":
        errors.append("Build on a real Mac; Windows/Linux cannot produce this macOS application.")
    if machine != "arm64":
        errors.append("Native arm64 Python is required. Intel and a Python/Terminal running under Rosetta are not this build target.")
    try:
        os_version = tuple(int(part) for part in macos.split(".")[:2])
        if not os_version or os_version < MIN_MACOS:
            raise ValueError
    except (AttributeError, ValueError):
        errors.append("The first macOS validation target requires macOS 14.0 or newer; older versions are unverified.")
    if python[:2] != TARGET_PYTHON:
        errors.append("Use native Python 3.12.x, not the system Python or another minor version.")
    if require_venv and not in_venv:
        errors.append("Create and select a dedicated native Python virtual environment before building.")
    return {"platform": system, "architecture": machine, "macos_version": macos,
            "python_version": ".".join(map(str, python)), "virtual_environment": bool(in_venv),
            "first_validation_target": "macOS14+ / AppleSilicon arm64 / Python3.12",
            "native_camera_or_mps_tested": False, "passed": not errors, "errors": errors}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-venv", action="store_true")
    args = parser.parse_args(argv)
    report = inspect_environment(require_venv=args.require_venv)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
