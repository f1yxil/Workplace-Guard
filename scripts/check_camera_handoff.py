"""Visible monitor -> enrollment -> monitor, one device, no saved face samples."""
from __future__ import annotations
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PySide6 import QtCore  # Qt-before-OpenCV, including the spawn child.
if __name__ == "__main__":
    multiprocessing.freeze_support()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    parser.add_argument("--seconds", type=float, default=8.)
    args = parser.parse_args()
    if not 3 <= args.seconds <= 30:
        parser.error("seconds must be 3..30")
    from workplace_guard.benchmark import benchmark_model_cache, run_benchmark
    from workplace_guard.camera_session import CameraSession
    from workplace_guard.camera_lifecycle import CAMERA_MANAGER, camera_shutdown_error
    from workplace_guard.paths import report_destination
    from workplace_guard.settings import SettingsStore
    from workplace_guard.logging_setup import configure_logging
    from workplace_guard.version import __version__
    destination = report_destination(args.report, ".json")
    if destination.exists():
        parser.error("Choose a new report path.")
    configure_logging()
    settings = SettingsStore().load() | {"protection_enabled": False, "protection_mode": "monitor",
        "notifications_enabled": False, "snapshots_enabled": False}
    session, rows = CameraSession(), []
    shutdown = {}
    with benchmark_model_cache(shutdown_report=shutdown) as cache:
        try:
            for index, mode in enumerate(("monitor", "enroll", "monitor")):
                child = destination.with_name(destination.stem + f"-{index + 1}-{mode}.json")
                if child.exists():
                    parser.error("A phase report already exists; choose a new report path.")
                # Leave time for cold model preparation as well as useful analysis.
                phase_seconds = max(20., args.seconds) if index == 0 else args.seconds
                code = run_benchmark(settings, mode=mode, seconds=phase_seconds, report_path=child,
                    model_cache=cache, camera_session=session, retain_session=index < 2,
                    collect_enrollment_samples=False)
                rows.append(json.loads(child.read_text(encoding="utf-8")))
                if code:
                    break
        finally:
            session.request_close(reason="handoff_diagnostic_complete")
            deadline = time.monotonic() + 5
            while not session.is_closed() and time.monotonic() < deadline:
                time.sleep(.01)
    index = rows[-1].get("selected_camera_index", settings["camera_index"]) if rows else settings["camera_index"]
    lifecycle = CAMERA_MANAGER.snapshot(index)
    camera_error = camera_shutdown_error(lifecycle)
    report = {"version": __version__, "main_pid": os.getpid(), "sessions": rows, "camera_lifecycle": lifecycle,
        "model_shutdown": shutdown, "camera_shutdown_error": camera_error,
        "closed": session.is_closed(), "close_error": session.close_error,
        "passed": len(rows) == 3 and all(row["passed"] for row in rows) and session.is_closed()
            and not session.close_error and not camera_error and not shutdown.get("error")
            and lifecycle["session_open_calls"] == lifecycle["session_release_calls"] == 1,
        "scope": "Visible real worker/capture handoff. Enrollment models only; no photo/sample capture, no owner quality ground truth. No protection/notification actions."}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "sessions"}, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
