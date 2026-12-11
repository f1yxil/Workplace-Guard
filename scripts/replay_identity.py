"""Offline, metadata-only comparison on an explicitly supplied owner-only video.

The input must be a local video file, never a webcam index. Frames/embeddings
stay in memory, the owner profile is read-only, and no event/protection manager
is instantiated. Recorded GUI overlays/compression can bias this comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class ReplayClock:
    def __init__(self, now):
        self.now = float(now)

    def __call__(self):
        return self.now


def parse_roi(value):
    try:
        roi = tuple(int(part.strip()) for part in value.split(","))
    except (ValueError, AttributeError) as error:
        raise argparse.ArgumentTypeError("ROI must be x,y,width,height integers") from error
    if len(roi) != 4 or min(roi[:2]) < 0 or min(roi[2:]) <= 0:
        raise argparse.ArgumentTypeError("ROI must have nonnegative origin and positive dimensions")
    return roi


def parse_roi_change(value):
    try:
        moment, region = value.split(":", 1)
        moment = float(moment)
    except (ValueError, AttributeError) as error:
        raise argparse.ArgumentTypeError("ROI change must be TIME:X,Y,WIDTH,HEIGHT") from error
    if not math.isfinite(moment) or moment < 0:
        raise argparse.ArgumentTypeError("ROI change time must be finite and nonnegative")
    return moment, parse_roi(region)


def _layout_schedule(roi, changes, normalize_width):
    def valid_region(region):
        try:
            region = tuple(region)
        except TypeError as error:
            raise ValueError("ROI must contain four integers") from error
        if (len(region) != 4 or any(type(number) is not int for number in region)
                or min(region[:2]) < 0 or min(region[2:]) <= 0):
            raise ValueError("ROI must have a nonnegative integer origin and positive dimensions")
        return region

    initial = valid_region(roi)
    changes = tuple(changes or ())
    if len(changes) > 8:
        raise ValueError("Choose at most eight ROI changes")
    if normalize_width is not None and (type(normalize_width) is not int or not 64 <= normalize_width <= 3840):
        raise ValueError("Normalization width must be an integer in 64..3840")
    schedule = [(0., initial)]
    previous = float("-inf")
    for change in changes:
        if not isinstance(change, (list, tuple)) or len(change) != 2:
            raise ValueError("ROI change must contain a timestamp and four ROI integers")
        moment, region = change
        if (type(moment) not in (int, float) or not math.isfinite(moment)
                or moment < 0 or moment <= previous):
            raise ValueError("ROI changes must have strictly increasing finite nonnegative times")
        region = valid_region(region)
        if normalize_width is not None and abs((region[2]/region[3])/(initial[2]/initial[3])-1.) > .02:
            raise ValueError("Normalized ROI layouts must preserve the camera aspect ratio within two percent")
        schedule.append((float(moment), region))
        previous = moment
    shape = ((normalize_width, max(1, round(initial[3]*normalize_width/initial[2])))
             if normalize_width is not None else None)
    return schedule, shape


def _active_roi(schedule, video_seconds):
    return next(region for moment, region in reversed(schedule) if video_seconds >= moment)


def variant_options(values):
    if not 1 <= len(values) <= 4:
        raise ValueError("Choose one to four variants")
    variants = []
    for value in values:
        lighting_retry = value == "2-lighting"
        refine_faces = value in {"2-refined", "2-lighting", "2-baseline"}
        if value == "disabled":
            label, enabled, seconds = "face_only_legacy", False, None
        elif refine_faces:
            label, enabled, seconds = ("continuity_2s_lighting" if lighting_retry else
                "continuity_2s_previous" if value == "2-baseline" else "continuity_2s_refined"), True, 2.
        else:
            try:
                seconds = float(value)
            except (ValueError, TypeError) as error:
                raise ValueError("Variants are disabled or a continuity budget from 2 to 10 seconds") from error
            if not math.isfinite(seconds) or not 2 <= seconds <= 10:
                raise ValueError("Continuity diagnostics must use 2..10 seconds")
            label, enabled = f"continuity_{seconds:g}s", True
        if any(item["label"] == label for item in variants):
            raise ValueError("Duplicate replay variant")
        variants.append({"label": label, "enabled": enabled, "seconds": seconds,
                         "refine_faces": refine_faces, "lighting_retry": lighting_retry,
                         "preserve_confirmed_pose": value != "2-baseline"})
    return variants


def _profile_fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            digest.update(block)
    return digest.digest()


def comparison_summary(rows):
    baseline = next((row for row in rows if row["variant"] == "face_only_legacy"), rows[0] if rows else None)
    if baseline is None:
        return []
    previous = baseline["identity_evaluation"]
    result = []
    for row in rows:
        if row is baseline:
            continue
        current = row["identity_evaluation"]
        old_unknown = previous["evaluated_state_duration_seconds"].get("UNKNOWN", 0.)
        new_unknown = current["evaluated_state_duration_seconds"].get("UNKNOWN", 0.)
        result.append({"variant": row["variant"],
            "baseline_variant": baseline["variant"],
            "unknown_seconds_change": new_unknown-old_unknown,
            "unknown_seconds_reduction_fraction": (old_unknown-new_unknown)/old_unknown if old_unknown > 0 else None,
            "safe_fraction_change": (current["safe_fraction"]-previous["safe_fraction"]
                if current["safe_fraction"] is not None and previous["safe_fraction"] is not None else None),
            "alert_episode_change": current["alert_episodes_after_warmup"]-previous["alert_episodes_after_warmup"],
            "scope": "one_operator_labelled_owner_only_recording_not_replacement_validation_or_FAR"})
    return result


def replay_video(video, *, destination, roi, start=12., end=44., sample_fps=4.,
                 variants=("disabled", "2", "5"), data_directory=None,
                 roi_changes=None, normalize_width=None, auto_screen_roi=False):
    video = Path(video).expanduser().resolve(strict=True)
    if not video.is_file() or video.suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv", ".m4v"}:
        raise ValueError("Choose a real local video file, never a camera index")
    if (not all(type(number) in (float, int) and math.isfinite(number) for number in (start, end, sample_fps))
            or not 0 <= start < end or end-start > 120 or not 2 <= sample_fps <= 8):
        raise ValueError("Replay interval must be 0..120 seconds long with 2..8 samples/second")
    options = variant_options(variants)
    schedule, normalized_shape = _layout_schedule(roi, roi_changes, normalize_width)
    from workplace_guard.paths import report_destination
    destination = report_destination(destination, ".json")
    if destination.exists():
        raise FileExistsError("Choose a new report path; previous evidence is not overwritten")
    directory = Path(data_directory).expanduser().resolve() if data_directory else None
    if directory is None:
        from workplace_guard.platforms import get_platform
        directory = get_platform().data_directory()
    os.environ["WORKPLACE_GUARD_HOME"] = str(directory)
    os.environ["YOLO_OFFLINE"] = "True"
    os.environ["YOLO_AUTOINSTALL"] = "False"
    # Keep Windows Qt-before-OpenCV load ordering even without a GUI window.
    from PySide6 import QtCore  # noqa: F401
    import cv2
    import torch
    from workplace_guard.identity import OwnerProfile, FaceIdentity
    from workplace_guard.identity_evaluation import IdentityEvaluation
    from workplace_guard.identity_recorder import safe_identity_detail
    from workplace_guard.settings import SettingsStore
    from workplace_guard.yolo_detector import YOLOPersonDetector
    from workplace_guard.pose_validator import PoseValidator
    from workplace_guard.paths import resolve_model_path
    from workplace_guard.tracking import PersonTracker, TrackingConfig
    from workplace_guard.security import SecurityStateMachine
    from workplace_guard.version import __version__
    profile = OwnerProfile(directory / "owner")
    if profile.load() is None:
        raise ValueError("A valid existing owner profile is required")
    before = _profile_fingerprint(profile.path)
    settings = SettingsStore(directory / "settings.json").load()
    for name in (settings["model"], settings["pose_model"]):
        if not resolve_model_path(name).is_file():
            raise ValueError("Prepare all local model weights before offline replay")
    torch.set_num_threads(settings.get("cpu_threads", 2))
    cv2.setNumThreads(settings.get("cpu_threads", 2))
    detector = YOLOPersonDetector(settings["model"], settings["confidence"], settings["imgsz"], "cpu")
    detector.warmup()
    pose = PoseValidator(settings["pose_model"], settings["pose_imgsz"], "cpu", settings["pose_keypoint_confidence"])
    models = {}
    trackers, identities, securities, observers, clocks = [], [], [], [], []
    timelines = [[] for _ in options]
    biometric_hold_seconds = settings.get("identity_hold_seconds", 2.)
    for option in options:
        clock = ReplayClock(start)
        clocks.append(clock)
        trackers.append(PersonTracker(TrackingConfig(
            confirm_frames=settings["confirm_frames"], lost_timeout=settings["lost_timeout"],
            match_iou=settings["match_iou"], pose_threshold=settings["pose_threshold"] if settings["pose_enabled"] else 0.,
            pose_recheck_frames=settings["pose_recheck_frames"], pose_cache_seconds=settings["pose_cache_seconds"],
            pose_max_per_frame=settings["pose_max_per_frame"], pose_confirmations=2,
            preserve_confirmed_pose=option["preserve_confirmed_pose"]),
            pose if settings["pose_enabled"] else None, clock=clock))
        identities.append(FaceIdentity(profile, threshold=settings["identity_threshold"], confirm_frames=4,
            hold_seconds=biometric_hold_seconds, use_calibration=True,
            interval_seconds=settings.get("identity_interval_seconds", .3), clock=clock,
            debug=True, model_cache=models, continuity_enabled=option["enabled"],
            continuity_seconds=option["seconds"], refine_faces=option["refine_faces"],
            lighting_retry=option["lighting_retry"]))
        securities.append(SecurityStateMachine(settings["security_confirm_frames"],
            cooldown=settings.get("security_cooldown", .8), clock=clock,
            unverified_grace_seconds=settings.get("security_unverified_grace_seconds", 5.)))
        # The decoder can return e.g. 11.999934 for a requested seek to 12.0.
        # Use the first actual PTS as the observer origin, never reject a valid
        # first sample merely because its timestamp was rounded by the codec.
        observers.append(None)
    identities[0].validate_models()
    identities[0].warmup()
    capture = cv2.VideoCapture(str(video))
    count, skipped = 0, 0
    excluded_layouts = []
    first_pts = last_pts = None
    started = time.perf_counter()
    try:
        if not capture.isOpened():
            raise ValueError("The local video decoder could not open this file")
        video_width, video_height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        for _, (x, y, width, height) in schedule:
            if x+width > video_width or y+height > video_height:
                raise ValueError("Every complete ROI must fit the original video frame")
        moments = min(960, math.ceil((end-start)*sample_fps))
        for index in range(moments):
            requested = start+index/sample_fps
            capture.set(cv2.CAP_PROP_POS_MSEC, requested*1000.)
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            pts = float(capture.get(cv2.CAP_PROP_POS_MSEC))/1000.
            if not math.isfinite(pts) or (last_pts is not None and pts <= last_pts):
                skipped += 1
                continue
            first_pts = pts if first_pts is None else first_pts
            last_pts = pts
            if auto_screen_roi:
                from workplace_guard.screen_replay import camera_roi
                region = camera_roi(frame)
                if region is None:
                    excluded_layouts.append(pts)
                    continue
                x, y, width, height = region
            else:
                x, y, width, height = _active_roi(schedule, max(0., pts))
            frame = frame[y:y+height, x:x+width]
            if normalized_shape is not None:
                interpolation = cv2.INTER_AREA if width > normalized_shape[0] else cv2.INTER_LINEAR
                frame = cv2.resize(frame, normalized_shape, interpolation=interpolation)
            detections = detector.detect(frame)
            for variant_index, (clock, tracker, identity, security) in enumerate(zip(clocks, trackers, identities, securities)):
                clock.now = pts
                if observers[variant_index] is None:
                    observers[variant_index] = IdentityEvaluation("owner", clock=clock, warmup_seconds=2.)
                observer = observers[variant_index]
                tracks = tracker.update(frame, detections)
                matches = identity.update(frame, tracks, captured_at=pts, camera_generation=0)
                decision = security.update(tracks, matches)
                by_track = {track.track_id: track for track in tracks}
                safe_tracks = [safe_identity_detail(item.debug | {
                    "track_id": item.track_id,
                    "owner_basis": getattr(item, "owner_basis", "UNKNOWN_PERSON"),
                    "person_state": by_track[item.track_id].state if item.track_id in by_track else "lost",
                }) for item in matches]
                timelines[variant_index].append({"video_seconds": pts,
                    "security_state": decision.state, "security_kind": decision.kind,
                    "people_count": decision.people_count, "tracks": safe_tracks,
                    "detection": getattr(detector, "last_diagnostics", {}),
                    "tracking": getattr(tracker, "last_diagnostics", {}),
                    "camera_roi": [x, y, width, height]})
                bases = {getattr(item, "owner_basis", "UNKNOWN_PERSON") for item in matches}
                basis = next((name for name in ("OWNER_FACE_CONFIRMED", "OWNER_TRACK_CONTINUITY",
                    "CONFIRMED_NON_OWNER", "OWNER_REVERIFICATION_REQUIRED") if name in bases), "UNKNOWN_PERSON")
                observer.observe({"state": decision.state, "security_kind": decision.kind,
                    "people_count": decision.people_count, "owner_basis": basis,
                    "identity_debug": [item.debug | {"owner_basis": getattr(item, "owner_basis", "UNKNOWN_PERSON")}
                                       for item in matches]})
            count += 1
    finally:
        capture.release()
    unchanged = _profile_fingerprint(profile.path) == before
    if not unchanged:
        raise RuntimeError("Owner profile changed during replay; discard this comparison")
    rows = [{"variant": option["label"], "continuity_seconds": option["seconds"],
             "refine_faces": option["refine_faces"], "biometric_hold_seconds": biometric_hold_seconds,
             "lighting_retry": option["lighting_retry"],
             "preserve_confirmed_pose": option["preserve_confirmed_pose"],
             "frame_timeline": timeline,
             **(observer or IdentityEvaluation("owner", clock=clock)).report()}
            for option, observer, clock, timeline in zip(options, observers, clocks, timelines)]
    confirmed = [any(row.get("owner_basis") == "OWNER_FACE_CONFIRMED"
                     or row.get("identity_state") in {"OWNER_CONFIRMED", "CONFIRMED_OWNER"}
                     for row in result["identity_evaluation"]["rows"]) for result in rows]
    report = {"version": __version__, "mode": "offline_owner_recording_replay", "passed": count > 3 and unchanged,
        "owner_confirmation_seen_per_variant": dict(zip((option["label"] for option in options), confirmed)),
        "interpretation": "comparison_available" if all(confirmed) else "inconclusive_no_owner_confirmation_in_at_least_one_variant",
        "source": {"basename": video.name, "roi": list(roi), "requested_start": start, "requested_end": end,
                   "roi_changes": [{"video_seconds": moment, "roi": list(region)} for moment, region in schedule[1:]],
                   "normalized_frame_size": list(normalized_shape) if normalized_shape else None,
                   "first_sample_pts": first_pts, "last_sample_pts": last_pts, "sample_fps": sample_fps,
                   "processed_samples": count, "duplicate_or_invalid_pts_skipped": skipped},
        "auto_screen_roi": auto_screen_roi, "excluded_screen_layout_pts": excluded_layouts,
        "profile_unchanged": unchanged, "camera_opened": False, "os_actions_available": False,
        "wall_seconds": time.perf_counter()-started, "variants": rows,
        "comparison": comparison_summary(rows) if all(confirmed) else [],
        "privacy": "No frames, embeddings, face landmarks or appearance descriptors are saved; profile is read-only.",
        "limitations": ["Owner-only label was supplied by the operator, not verified automatically.",
            "Recorded GUI bounding boxes, video compression and screen scaling can bias detection and appearance.",
            "Replay PTS drives temporal decisions; this is not live-camera throughput or real-time scheduling.",
            "Moving/resizing GUI frames between supplied ROI checkpoints may be cropped inaccurately; this is not an exact live replay.",
            "Optional normalization keeps one fixed camera geometry; recorded resolution/quality still limits face evidence.",
            "Person-ROI refined faces have negative_evidence_allowed=False; refinement cannot prove a non-owner.",
            "No stranger or replacement recording was tested; false acceptance and FAR cannot be inferred.",
            "A longer diagnostic TTL is not validated for ordinary protection."]}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Replay samples: {count}; interpretation: {report['interpretation']}; report: {destination}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--roi", type=parse_roi, required=True)
    parser.add_argument("--roi-change", type=parse_roi_change, action="append", default=[],
                        help="camera ROI after a screen layout change, TIME:X,Y,WIDTH,HEIGHT; at most eight")
    parser.add_argument("--normalize-width", type=int,
                        help="resize all camera layouts to fixed width and initial aspect ratio, 64..3840")
    parser.add_argument("--auto-screen-roi", action="store_true",
                        help="locate the Workplace Guard blue preview bands in a moving recorded window; ambiguous frames excluded")
    parser.add_argument("--start", type=float, default=12.)
    parser.add_argument("--end", type=float, default=44.)
    parser.add_argument("--sample-fps", type=float, default=4.)
    parser.add_argument("--variants", nargs="+", default=["disabled", "2", "5"])
    parser.add_argument("--data-dir")
    args = parser.parse_args(argv)
    try:
        report = replay_video(args.video, destination=args.report, roi=args.roi, start=args.start,
            end=args.end, sample_fps=args.sample_fps, variants=args.variants, data_directory=args.data_dir,
            roi_changes=args.roi_change, normalize_width=args.normalize_width,
            auto_screen_roi=args.auto_screen_roi)
        return 0 if report["passed"] else 1
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Replay failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
