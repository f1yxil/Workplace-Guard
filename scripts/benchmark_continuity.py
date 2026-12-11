"""Measure lightweight continuity CPU cost on synthetic frames, without cameras.

No images/descriptors/biometric data are written. This is not a face accuracy
test or measured application FPS; it profiles only this extra continuation step.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)
    if not 20 <= args.samples <= 10000:
        parser.error("--samples must be in 20..10000")
    import cv2
    import numpy as np
    from workplace_guard.identity_continuity import TrackContinuity
    from workplace_guard.paths import report_destination
    from workplace_guard.version import __version__
    destination = report_destination(args.report, ".json")
    if destination.exists():
        parser.error("Choose a new report path; an existing report is not overwritten.")
    cv2.setNumThreads(2)
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    image[50:1050, 600:1250] = (180, 70, 30)
    cv2.line(image, (800, 650), (1050, 740), (90, 100, 130), 12)
    box = (600, 50, 650, 1000)
    controller = TrackContinuity(1, 1)
    controller.observe(image, box, now=10., track_id=1, identity_epoch=1,
        face_confirmed=True, face_checked_at=10., face_outcome="owner_match")
    for index in range(20):
        controller.observe(image, box, now=10.001+index*.0001, track_id=1, identity_epoch=1)
    try:
        import psutil
        process = psutil.Process()
        memory_before = process.memory_info().rss
    except (ImportError, OSError):
        process, memory_before = None, None
    wall_started, cpu_started = time.perf_counter(), time.process_time()
    timings, accepted = [], 0
    for index in range(args.samples):
        started = time.perf_counter()
        result = controller.observe(image, box, now=10.1+index*.1/args.samples,
            track_id=1, identity_epoch=1)
        timings.append((time.perf_counter()-started)*1000)
        accepted += int(result.owner_authorized)
    wall, cpu = time.perf_counter()-wall_started, time.process_time()-cpu_started
    try:
        memory_after = process.memory_info().rss if process is not None else None
    except OSError:
        memory_after = None
    report = {"version": __version__, "scope": "synthetic 1920x1080 BGR, one already face-anchored track; "
                  "continuation CPU cost only, not camera/application FPS or identity accuracy",
              "passed": accepted == args.samples, "samples": args.samples,
              "mean_ms": statistics.mean(timings), "median_ms": statistics.median(timings),
              "p95_ms": sorted(timings)[min(len(timings)-1, int(len(timings)*.95))],
              "maximum_ms": max(timings), "cpu_seconds": cpu, "wall_seconds": wall,
              "average_cpu_core_equivalents": cpu/max(wall, 1e-9),
              "rss_before_bytes": memory_before, "rss_after_bytes": memory_after,
              "descriptor_bytes_per_track": controller._anchor.color.nbytes+controller._anchor.edges.nbytes,
              "additional_model_bytes": 0, "frame_saved": False,
              "features_exported": False, "camera_opened": False}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
