"""Two visible, sequential camera sessions: cold model cache then reused models.

This is source profiling, not a cold OS boot or an end-to-end EXE launch test.
Frames are displayed but never saved. No notification/protection API is used.
"""
from __future__ import annotations
import argparse
import json
import logging
import multiprocessing
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    multiprocessing.freeze_support()
elif __name__ == "__mp_main__":
    # Match the GUI's Windows DLL order before resolving either child target.
    from PySide6 import QtCore  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description="Profile sequential cold/warm model sessions with a visible camera.")
    parser.add_argument("--runs", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--mode", choices=("preview", "monitor"), default="monitor")
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 60:
        parser.error("seconds must be between 1 and 60")
    # Preserve the application's Windows Qt-before-OpenCV DLL load ordering.
    from workplace_guard import startup
    startup.initialize(origin="source_entrypoint")
    startup.mark("qtcore_import_started")
    from PySide6 import QtCore  # noqa: F401
    startup.mark("qtcore_import_ready")
    from workplace_guard.benchmark import benchmark_model_cache, run_benchmark
    from workplace_guard.paths import report_destination
    from workplace_guard.settings import SettingsStore
    from workplace_guard.version import __version__
    destination = report_destination(args.report, ".json")
    if destination.exists():
        parser.error("Choose a new report path; an existing report is not overwritten.")
    logging.basicConfig(level=logging.INFO)
    settings = SettingsStore().load()
    # The benchmark uses an isolated journal and no ProtectionManager. These
    # explicit overrides additionally protect against future callback changes.
    settings.update(protection_enabled=False, protection_mode="monitor", notifications_enabled=False,
                    snapshots_enabled=False, protection_events_enabled=False)
    rows = []
    shutdown = {}
    with benchmark_model_cache(shutdown_report=shutdown) as cache:
        for index in range(args.runs):
            child = destination.with_name(destination.stem + f"-session-{index + 1}.json")
            if child.exists():
                parser.error("A session report already exists; choose a new report path.")
            code = run_benchmark(settings, mode=args.mode, seconds=args.seconds,
                                 report_path=child, model_cache=cache)
            row = json.loads(child.read_text(encoding="utf-8"))
            row["session"] = index + 1
            if index == 0:
                row["cache_condition"] = "new_process_model_cache_empty"
            elif row.get("model_startup", {}).get("yolo_predictor_reused"):
                row["cache_condition"] = "same_process_models_reused"
            else:
                row["cache_condition"] = "shared_model_cache"
            rows.append(row)
            if code:
                break
    report = {"version": __version__, "model_shutdown": shutdown,
              "passed": len(rows) == args.runs and all(row["passed"] for row in rows) and not shutdown.get("error"),
              "measurement_scope": "Source process and visible benchmark view; first run has an empty model cache. "
                  "Later sessions share a model cache. model_startup records actual predictor reuse. "
                  "OS filesystem cache was not flushed. "
                  "This does not measure PyInstaller bootloader or prove face recognition accuracy.",
              "sessions": rows}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Startup report: {destination}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
