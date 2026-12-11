"""Explicit visible long-session CPU/RAM diagnostic. No saved images or OS actions."""
from __future__ import annotations

import argparse
import json
import multiprocessing
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PySide6 import QtCore  # Qt-before-OpenCV, including the spawn child.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minutes', type=int, choices=range(1,31), default=30)
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    from workplace_guard.paths import report_destination
    from workplace_guard.settings import SettingsStore
    from workplace_guard.benchmark import run_benchmark
    destination = report_destination(args.report, '.json')
    if destination.exists():
        parser.error('Choose a new report path; previous evidence is not overwritten.')
    settings = SettingsStore().load() | {'protection_enabled': False, 'protection_mode': 'monitor',
        'notifications_enabled': False, 'snapshots_enabled': False, 'protection_events_enabled': False}
    print('Visible camera monitoring; no session lock, notifications or saved pictures. Close the preview to stop.', flush=True)
    code = run_benchmark(settings, mode='monitor', seconds=args.minutes*60,
                         duration_limit=1800, report_path=destination, progress_interval=60)
    if destination.exists() and not json.loads(destination.read_text(encoding='utf-8')).get('duration_target_reached'):
        print('Resource run ended early; the requested full duration was NOT completed.',flush=True)
        return 1
    return code


if __name__ == '__main__':
    multiprocessing.freeze_support()
    raise SystemExit(main())
