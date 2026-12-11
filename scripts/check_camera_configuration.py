"""One explicit DirectShow configuration-order experiment, without models.

Close other camera applications and recover USB after a shutdown failure first.
No mode scan, fallback, profile changes, exposure setters, images or OS actions.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Also executed by multiprocessing's source child before resolving the native
# camera target. Keep the application's Qt-before-OpenCV DLL load ordering in
# both processes, not only in the parent CLI.
from PySide6 import QtCore  # noqa: E402,F401


def run_check(*, order='format-first', index=0, width=1920, height=1080,
              fps=30, seconds=10., open_timeout=5., camera_factory=None,
              measure=None, manager=None):
    if order not in {'format-first', 'fps-first'}:
        raise ValueError('Select format-first or fps-first')
    if type(seconds) not in (int,float) or not math.isfinite(seconds) or not 1 <= seconds <= 60:
        raise ValueError('seconds must be in 1..60')
    from workplace_guard.camera import Camera, CameraError
    from workplace_guard.camera_modes import measure_capture
    from workplace_guard.camera_lifecycle import CAMERA_MANAGER, camera_shutdown_error
    factory = camera_factory or Camera
    sample = measure or measure_capture
    lifecycle = manager or CAMERA_MANAGER
    started = time.monotonic()
    result = {'experiment': 'single_directshow_configuration_order', 'order': order,
        'requested': {'index': index, 'width': width, 'height': height,
                      'fps': fps, 'fourcc': 'MJPG', 'backend': 'dshow'},
        'seconds_requested': seconds, 'passed': False, 'errors': [],
        'models_used': False, 'images_saved': False, 'owner_profile_modified': False,
        'exposure_changed': False, 'production_default_changed': False}
    try:
        with factory(index, width, height, backend='dshow', fps=fps, fourcc='MJPG',
                     auto_mode=False, open_timeout=open_timeout, read_timeout=3.,
                     requester='configuration_order_diagnostic',
                     configuration_order=order) as camera:
            result['open_seconds'] = time.monotonic()-started
            result['capture'] = sample(camera._capture, seconds)
            result['mode'] = camera.info
            applied = camera.info.get('applied', {})
            result['mode_matches'] = (applied.get('frame_width') == width
                and applied.get('frame_height') == height and applied.get('fourcc') == 'MJPG')
            actual_fps = result['capture'].get('device_fps')
            if type(actual_fps) not in (int,float) or not math.isfinite(actual_fps):
                actual_fps = result['capture'].get('measured_fps')
            result['fps_target_reached'] = (type(actual_fps) in (int,float)
                and math.isfinite(actual_fps) and actual_fps >= fps*.8)
            result['pass_semantics'] = 'Capture/mode/cleanup valid; fps_target_reached is reported separately, not implied.'
            result['passed'] = result['mode_matches'] and result['capture'].get('frames', 0) >= 2
    except (CameraError, OSError) as error:
        result['errors'].append({'code': getattr(error, 'code', 'io_error'), 'message': str(error)})
    finally:
        result['lifecycle'] = lifecycle.snapshot(index)
        result['shutdown_error'] = camera_shutdown_error(result['lifecycle'])
        result['passed'] = result['passed'] and not result['errors'] and not result['shutdown_error']
        result['elapsed_seconds'] = time.monotonic()-started
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--order', choices=('format-first', 'fps-first'), default='format-first')
    parser.add_argument('--camera-index', type=int, default=0)
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--seconds', type=float, default=10.)
    parser.add_argument('--cycles', type=int, choices=range(1,11), default=1,
                        help='explicit sequential Start/Stop stress, stop on first failure')
    parser.add_argument('--open-timeout', type=float, default=5.)
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    if sys.platform != 'win32':
        parser.error('This experiment requires a real Windows DirectShow device.')
    # Match application DLL ordering; raw OpenCV-only source stress is a
    # different environment from the Qt/frozen application.
    from workplace_guard.paths import report_destination
    destination = report_destination(args.report, '.json')
    if destination.exists():
        parser.error('Choose a new report path; previous evidence is not overwritten.')
    logging.basicConfig(level=logging.INFO)
    print('CAMERA ACTIVE DURING THIS ONE TEST. No images or face data are saved.', flush=True)
    rows = []
    for cycle in range(args.cycles):
        row = run_check(order=args.order, index=args.camera_index, width=args.width,
            height=args.height, seconds=args.seconds, open_timeout=args.open_timeout)
        rows.append(row)
        print(f'Cycle {cycle+1}/{args.cycles}: capture={row["passed"]}; fps_target={row.get("fps_target_reached")}',flush=True)
        if not row['passed']:
            break
    result = rows[0] if args.cycles == 1 else {'experiment':'sequential_configuration_order_stress',
        'order':args.order, 'cycles':rows, 'requested_cycles':args.cycles,
        'passed':len(rows)==args.cycles and all(row['passed'] for row in rows),
        'scope':'One owned capture per sequential cycle; physical FPS separately measured; no models/OS actions.'}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    multiprocessing.freeze_support()
    raise SystemExit(main())
