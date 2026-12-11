r"""Repeat real capture Start/Stop; frames stay in memory and are never saved.

Usage: .venv\Scripts\python.exe scripts/camera_stress.py --cycles 10 --report .cache/camera-stress.json
This tests physical camera lifecycle; GUI button/tray checks remain manual.
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Match the application/capture child's Windows DLL load order. This does not
# create a QApplication or open any device; the loop below owns all captures.
from PySide6 import QtCore  # noqa: F401

from workplace_guard.camera import Camera, CameraError
from workplace_guard.camera_lifecycle import CAMERA_MANAGER, camera_shutdown_error
from workplace_guard.camera_modes import measure_capture
from workplace_guard.paths import report_destination


def main():
    parser = argparse.ArgumentParser(description="Real camera Start/Stop lifecycle stress (no saved images).")
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--seconds", type=float, default=2)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--camera-backend", choices=("auto", "dshow", "msmf"), default="auto")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--open-timeout", type=float, default=15)
    parser.add_argument("--read-timeout", type=float, default=3)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    if not 1 <= args.cycles <= 100 or not .1 <= args.seconds <= 30:
        parser.error("cycles must be 1..100 and seconds .1..30")
    destination = report_destination(args.report, ".json")
    logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(message)s")
    initial_threads = threading.active_count()
    initial_children = {child.pid for child in multiprocessing.active_children()}
    rows = []
    print("CAMERA ACTIVE DURING EACH CYCLE. No images are saved.", flush=True)
    for index in range(args.cycles):
        requester = "stress_monitor" if index % 2 == 0 else "stress_enroll"
        started = time.monotonic()
        row = {"cycle": index + 1, "requester": requester}
        counts_before = CAMERA_MANAGER.snapshot(args.camera_index)
        try:
            with Camera(args.camera_index, args.width, args.height, backend=args.camera_backend,
                        open_timeout=args.open_timeout, read_timeout=args.read_timeout,
                        auto_mode=True, requester=requester) as camera:
                row["open_seconds"] = time.monotonic() - started
                row["camera_index"] = camera.index
                # measure_capture consumes the raw capture protocol, not GUI/CV.
                row.update(measure_capture(camera._capture, args.seconds))
                row["camera_mode"] = camera.info.get("applied")
                row["selection"] = camera.info.get("selection")
                row["native_timings"] = camera.info.get("timings", {})
                row["configuration_set_calls"] = camera.info.get("configuration_set_calls", 0)
            row["lifecycle"] = CAMERA_MANAGER.snapshot(row["camera_index"])
            row["open_calls"] = row["lifecycle"]["session_open_calls"] - counts_before["session_open_calls"]
            row["release_calls"] = row["lifecycle"]["session_release_calls"] - counts_before["session_release_calls"]
            row["active_camera_children"] = len([p for p in multiprocessing.active_children() if p.pid not in initial_children])
            row["thread_count"] = threading.active_count()
            row["shutdown_error"] = camera_shutdown_error(row["lifecycle"])
            row["passed"] = (not row["shutdown_error"] and row["active_camera_children"] == 0
                             and row["open_calls"] == row["release_calls"] == 1
                             and row["frames"] >= 2 and row["thread_count"] <= initial_threads)
        except (CameraError, OSError) as error:
            row.update(passed=False, error=str(error), lifecycle=CAMERA_MANAGER.snapshot(args.camera_index))
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if not row["passed"]:
            break
    result = {"passed": len(rows) == args.cycles and all(r["passed"] for r in rows),
              "cycles": rows, "initial_threads": initial_threads, "final_threads": threading.active_count(),
              "lifecycle": CAMERA_MANAGER.snapshot(args.camera_index),
              "counter_semantics": "Parent capture-process open/shutdown attempts, not driver-internal reconfiguration",
              "minimum_camera_fps": min((r.get("device_fps") or r.get("measured_fps", 0) for r in rows), default=0),
              "maximum_open_seconds": max((r.get("open_seconds", 0) for r in rows), default=0)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
