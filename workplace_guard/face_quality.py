"""Conservative local face quality checks; not a general occlusion detector.

YuNet provides five landmark *positions*, not landmark visibility scores. These
checks can reject observable clipping, implausible geometry and featureless eye
regions. They cannot prove that an arbitrary hand/mask is absent. Negative
identity evidence therefore has a stricter gate than positive recognition.
"""

from dataclasses import dataclass, field
import math

import cv2
import numpy as np


QUALITY_REFERENCE_SIZE = 128
MIN_SHARPNESS = 20.0
ENROLLMENT_MIN_SHARPNESS = 35.0
NEGATIVE_MIN_SHARPNESS = 35.0
MIN_VISIBLE_FRACTION = .90
NEGATIVE_MIN_VISIBLE_FRACTION = .98
MAX_ALIGNMENT_ROLL_DEGREES = 35.


def _level_landmarks(points):
    """Measure yaw/pitch in the eye-aligned plane used by SFace alignment.

    Image x distances mix yaw with an ordinary in-plane head tilt. Rotation
    removes that coordinate error; it cannot reveal an occluded/profile eye.
    Native landmarks/pixels still go unchanged to OpenCV alignCrop.
    """
    eyes = sorted(points[:2], key=lambda point: point[0])
    axis = eyes[1]-eyes[0]
    length = float(np.linalg.norm(axis))
    if length <= 1e-8:
        return None
    axis = axis/length
    return np.column_stack((points @ axis, points @ np.array([-axis[1], axis[0]])))


def head_pose_metrics(landmarks):
    """Five-landmark geometry diagnostics, NOT calibrated 3-D yaw/pitch angles.

    Even a low detector score should explain its geometry in debug reports.
    These values never bypass a quality gate and do not assert visibility.
    """
    try:
        points = np.asarray(landmarks, dtype=np.float64)
        if points.shape != (5, 2) or not np.isfinite(points).all():
            return {}
        native_eyes = sorted(points[:2], key=lambda point: point[0])
        roll = math.degrees(math.atan2(float(native_eyes[1][1]-native_eyes[0][1]),
                                      float(native_eyes[1][0]-native_eyes[0][0])))
        points = _level_landmarks(points)
        if points is None:
            return {}
        eyes = sorted(points[:2], key=lambda point: point[0])
        span = float(eyes[1][0]-eyes[0][0])
        eye_y, mouth_y = float(np.mean(points[:2, 1])), float(np.mean(points[3:5, 1]))
        if span <= 0 or mouth_y-eye_y <= 0:
            return {}
        return {"head_roll_degrees": roll,
                "head_yaw_proxy": float((points[2, 0]-eyes[0][0])/span-.5)*2,
                "head_pitch_proxy": float((points[2, 1]-eye_y)/(mouth_y-eye_y))}
    except (TypeError, ValueError, OverflowError):
        return {}


@dataclass(frozen=True, slots=True)
class FaceQuality:
    reason: str | None = None
    outcome: str = "VALID"
    negative_allowed: bool = False
    metrics: dict = field(default_factory=dict)


def enrollment_quality_score(metrics: dict) -> float:
    """Rank already accepted burst candidates, never override their quality gate.

    Capping sharpness prevents compression/noise from dominating a modestly
    sharper, well exposed image. This is a relative selection score, not an
    identity confidence or evidence that a person is the owner.
    """
    try:
        sharpness = float(metrics["normalized_sharpness"])
        brightness = float(metrics["brightness"])
        confidence = float(metrics["face_confidence"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return 0.0
    if not all(math.isfinite(value) for value in (sharpness, brightness, confidence)):
        return 0.0
    exposure = max(0.0, 1.0 - abs(brightness - 128.0) / 128.0)
    return float(min(max(sharpness, 0.0), 300.0) * max(0.0, confidence) * exposure)


def assess_face(frame, box, confidence, landmarks, *, original_box=None, enrollment=False,
                raw_diagnostics=True):
    """Validate a face before alignment/SFace; return scalar diagnostics only.

    Sharpness is measured at a fixed *face* scale, close to SFace's 112-pixel
    input. A raw Laplacian variance is not comparable between a 100-pixel crop
    and the same face captured at 400 pixels: upsampling alone can lower that
    variance by orders of magnitude. The canonical score drives both enrollment
    and monitoring. Compute the full-resolution score only for diagnostics.
    """
    metrics = head_pose_metrics(landmarks)

    def reject(reason, outcome="LOW_QUALITY"):
        return FaceQuality(reason, outcome, False, dict(metrics))

    try:
        confidence = float(confidence)
    except (TypeError, ValueError, OverflowError):
        return reject("low_detection_confidence")
    metrics["face_confidence"] = confidence if math.isfinite(confidence) else None
    if not math.isfinite(confidence) or not .90 <= confidence <= 1.:
        return reject("low_detection_confidence")
    try:
        nominal = np.asarray(box, dtype=np.float64)
        original = np.asarray(original_box if original_box is not None else box, dtype=np.float64)
        if (nominal.shape != (4,) or original.shape != (4,)
                or not np.isfinite(nominal).all() or not np.isfinite(original).all()
                or min(nominal[2:]) <= 0 or min(original[2:]) <= 0):
            return reject("face_crop_empty", "OCCLUDED")
        nx, ny, nw, nh = map(float, nominal)
        right, bottom = nx + nw, ny + nh
        original_area = float(original[2]) * float(original[3])
        if not all(math.isfinite(value) for value in (right, bottom, original_area)) or original_area <= 0:
            return reject("face_crop_empty", "OCCLUDED")
        x, y = max(0, math.floor(nx)), max(0, math.floor(ny))
        x2, y2 = min(frame.shape[1], math.ceil(right)), min(frame.shape[0], math.ceil(bottom))
    except (TypeError, ValueError, OverflowError):
        return reject("face_crop_empty", "OCCLUDED")
    w, h = x2 - x, y2 - y
    if w <= 0 or h <= 0:
        return reject("face_crop_empty", "OCCLUDED")
    # Measure the pixels that actually exist, not the nominal detector box.
    # Rounding a subpixel box outward can add one pixel; never report >100%.
    visible = min(1., max(0., w * h / original_area))
    metrics.update(visible_fraction=visible, face_width=w, face_height=h)
    if visible < MIN_VISIBLE_FRACTION:
        return reject("face_partially_outside_frame", "OCCLUDED")
    minimum_size = max(36, min(frame.shape[:2]) * .14) if enrollment else 40
    if min(w, h) < minimum_size:
        return reject("face_too_small")
    if enrollment and (w > frame.shape[1] * .92 or h > frame.shape[0] * .92):
        return reject("face_too_close")
    crop = frame[y:y2, x:x2]
    if crop.size == 0:
        return reject("face_crop_empty", "OCCLUDED")
    native_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scale = QUALITY_REFERENCE_SIZE / max(native_gray.shape)
    quality_size = (max(1, round(native_gray.shape[1] * scale)),
                    max(1, round(native_gray.shape[0] * scale)))
    gray = cv2.resize(native_gray, quality_size,
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    brightness = float(np.mean(gray))
    if raw_diagnostics:
        raw_blur = float(cv2.Laplacian(native_gray, cv2.CV_32F).var())
        metrics.update(sharpness=raw_blur, raw_sharpness=raw_blur)
    blur = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    metrics.update(brightness=brightness, normalized_sharpness=blur, face_width=int(w), face_height=int(h),
                   quality_width=quality_size[0], quality_height=quality_size[1],
                   sharpness_threshold=ENROLLMENT_MIN_SHARPNESS if enrollment else MIN_SHARPNESS)
    if brightness < (45 if enrollment else 35):
        return reject("face_too_dark")
    if brightness > (225 if enrollment else 235):
        return reject("face_too_bright")
    if blur < (ENROLLMENT_MIN_SHARPNESS if enrollment else MIN_SHARPNESS):
        return reject("face_blurred")
    if landmarks is None:
        return reject("landmarks_unavailable", "OCCLUDED")
    try:
        points = np.asarray(landmarks, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return reject("landmarks_invalid", "OCCLUDED")
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return reject("landmarks_invalid", "OCCLUDED")
    if not ((points[:, 0] > x) & (points[:, 0] < x+w)
            & (points[:, 1] > y) & (points[:, 1] < y+h)).all():
        return reject("landmarks_outside_face", "OCCLUDED")
    native_eyes = sorted(points[:2], key=lambda point: point[0])
    leveled = _level_landmarks(points)
    if leveled is None:
        return reject("landmarks_invalid", "OCCLUDED")
    eyes = sorted(leveled[:2], key=lambda point: point[0])
    mouth = sorted(leveled[3:5], key=lambda point: point[0])
    span = float(eyes[1][0] - eyes[0][0])
    eye_y = float(np.mean(leveled[:2, 1]))
    mouth_y = float(np.mean(leveled[3:5, 1]))
    nose = leveled[2]
    if span <= 0:
        return reject("landmarks_invalid", "OCCLUDED")
    roll_degrees = abs(metrics.get("head_roll_degrees", 180.))
    roll = math.tan(math.radians(roll_degrees))
    nose_ratio = float((nose[0]-eyes[0][0])/span)
    metrics.update(eye_span_ratio=span/w, head_roll=roll, nose_position=nose_ratio)
    if (not .2 <= span/w <= .75 or roll_degrees > MAX_ALIGNMENT_ROLL_DEGREES
            or not .18 < nose_ratio < .82
            or not eye_y + .025*h < nose[1] < mouth_y - .02*h
            or mouth_y-eye_y < .15*h
            or mouth[1][0]-mouth[0][0] < .12*w):
        return reject("extreme_head_pose")
    # A smooth patch replacing an eye is uncertainty, never a negative vote.
    # This catches only observable occlusion; plausible hallucinated landmarks
    # can still pass and require further temporal/quality evidence.
    eye_contrasts = []
    radius = max(3, round(span * .18 * scale))
    for eye in native_eyes:
        ex, ey = round(float(eye[0]-x) * scale), round(float(eye[1]-y) * scale)
        patch = gray[max(0, ey-radius):ey+radius+1, max(0, ex-radius):ex+radius+1]
        eye_contrasts.append(float(np.std(patch)) if patch.size else 0.)
    metrics["min_eye_contrast"] = min(eye_contrasts)
    if min(eye_contrasts) < 3:
        return reject("eye_region_not_visible", "OCCLUDED")
    # A usable positive match may survive a small crop at the image boundary.
    # The same partially visible face is not strong evidence against an owner.
    negative = (visible >= NEGATIVE_MIN_VISIBLE_FRACTION
                and confidence >= .95 and min(w, h) >= 56 and 45 <= brightness <= 225
                and blur >= NEGATIVE_MIN_SHARPNESS and roll <= .25 and .25 <= nose_ratio <= .75
                and min(eye_contrasts) >= 5)
    metrics["negative_evidence_allowed"] = bool(negative)
    metrics["selection_score"] = enrollment_quality_score(metrics)
    return FaceQuality(None, "VALID", bool(negative), metrics)
