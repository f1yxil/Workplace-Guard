"""Bounded continuation of an already face-confirmed person, never face ReID.

Only an in-memory, face-anchored torso descriptor is retained. Appearance can
veto continuation but cannot identify a new person, revive a disappeared track,
extend a biometric deadline, or produce a non-owner accusation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np


OWNER_FACE_CONFIRMED = "OWNER_FACE_CONFIRMED"
OWNER_TRACK_CONTINUITY = "OWNER_TRACK_CONTINUITY"
OWNER_REVERIFICATION_REQUIRED = "OWNER_REVERIFICATION_REQUIRED"
UNKNOWN_PERSON = "UNKNOWN_PERSON"
CONFIRMED_NON_OWNER = "CONFIRMED_NON_OWNER"


@dataclass(frozen=True, slots=True)
class ContinuityConfig:
    # Preserve the existing trust budget until real positive AND replacement
    # scenes validate a longer budget. Tests/diagnostics may explicitly vary it.
    max_seconds: float = 2.0
    face_hold_seconds: float = 2.0
    # Optional non-authorizing memory. This never extends the biometric lease.
    tracking_seconds: float | None = None
    max_frame_age: float = .5
    max_observation_gap: float = .6
    max_face_check_age: float = .5
    min_iou: float = .55
    min_appearance_similarity: float = .75
    max_center_step: float = .35
    max_scale_ratio: float = 1.8
    max_prediction_error: float = .25
    ambiguous_iou: float = .12

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if name == "tracking_seconds" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.max_seconds > 10 or self.face_hold_seconds > 10:
            raise ValueError("Continuity and face-hold budgets must be bounded by ten seconds")
        if self.tracking_seconds is not None and not self.max_seconds <= self.tracking_seconds <= 10:
            raise ValueError("Non-authorizing tracking memory must be between the face budget and ten seconds")
        for name in ("min_iou", "min_appearance_similarity", "ambiguous_iou"):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must not exceed one")
        if self.max_scale_ratio < 1:
            raise ValueError("max_scale_ratio must be at least one")


@dataclass(frozen=True, slots=True)
class ContinuityDecision:
    state: str
    reason: str
    owner_authorized: bool = False
    biometric_at: float | None = None
    remaining_seconds: float = 0.
    appearance_similarity: float | None = None
    biometric_new: bool = False
    tracking_retained: bool = False
    tracking_remaining: float = 0.

    def diagnostics(self):
        """Scalar proof only: never export clothing pixels or descriptors."""
        return {"continuity_state": self.state, "continuity_reason": self.reason,
                "continuity_authorized": self.owner_authorized,
                "biometric_at": self.biometric_at, "continuity_remaining": self.remaining_seconds,
                "appearance_similarity": self.appearance_similarity,
                "biometric_new": self.biometric_new,
                "tracking_retained": self.tracking_retained,
                "tracking_remaining": self.tracking_remaining}


@dataclass(frozen=True, slots=True)
class _Appearance:
    color: np.ndarray = field(repr=False)
    edges: np.ndarray = field(repr=False)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _box(box):
    try:
        values = tuple(box)
    except TypeError:
        return None
    if len(values) != 4 or not all(_number(value) for value in values) or min(values[2:]) <= 0:
        return None
    return values


def _intersection(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return max(0., min(ax+aw, bx+bw)-max(ax, bx)) * max(0., min(ay+ah, by+bh)-max(ay, by))


def _iou(a, b):
    area = _intersection(a, b)
    return area / max(a[2]*a[3]+b[2]*b[3]-area, 1e-9)


def _appearance(frame, box):
    """Fixed-size spatial torso color/edge layout; no additional model.

    The lower central crop excludes most moving hair, face and hands near the
    head. Coarse HS histograms ignore brightness and circularly smooth hue bins.
    Edge energy represents coarse visual layout, not a claimed body silhouette
    or an independently estimated anatomical pose.
    """
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    h, w = frame.shape[:2]
    x, y, bw, bh = box
    left, top = max(0, int(x+.2*bw)), max(0, int(y+.55*bh))
    right, bottom = min(w, int(x+.8*bw)), min(h, int(y+.95*bh))
    if right-left < 12 or bottom-top < 12:
        return None
    image = cv2.resize(frame[top:bottom, left:right], (64, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Hue is undefined on grey fabric and unstable in very dark pixels.
    # Keep an explicit neutral brightness distribution instead of comparing
    # arbitrary hue caused by sensor noise between successive observations.
    chroma = image.max(axis=2) - image.min(axis=2)
    chromatic = np.uint8((hsv[:, :, 1] >= 40) & (chroma >= 16)) * 255
    descriptors = []
    for row in range(2):
        for column in range(2):
            patch = hsv[row*24:(row+1)*24, column*32:(column+1)*32]
            mask = chromatic[row*24:(row+1)*24, column*32:(column+1)*32]
            histogram = cv2.calcHist([patch], [0, 1], mask, [12, 4], [0, 180, 0, 256])
            histogram = .5*histogram+.25*np.roll(histogram, 1, axis=0)+.25*np.roll(histogram, -1, axis=0)
            padded = np.pad(histogram, ((0, 0), (1, 1)), mode="edge")
            histogram = .5*histogram+.25*padded[:, :-2]+.25*padded[:, 2:]
            neutral = cv2.calcHist([patch], [2], cv2.bitwise_not(mask), [4], [0, 256]).ravel()
            padded_neutral = np.pad(neutral, 1, mode="edge")
            neutral = .5*neutral + .25*(padded_neutral[:-2] + padded_neutral[2:])
            combined = np.concatenate((histogram.ravel(), neutral))
            descriptors.append(np.sqrt(combined / max(float(combined.sum()), 1.)))
    color = np.stack(descriptors).astype(np.float32)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edges = cv2.resize(cv2.magnitude(gx, gy), (8, 6), interpolation=cv2.INTER_AREA).reshape(-1)
    norm = float(np.linalg.norm(edges))
    if norm > 1e-6:
        edges = edges/norm
    edges = edges.astype(np.float32)
    color.setflags(write=False)
    edges.setflags(write=False)
    return _Appearance(color, edges)


def _appearance_similarity(reference, candidate):
    color = float(np.mean(np.sum(reference.color*candidate.color, axis=1)))
    ref_norm, now_norm = float(np.linalg.norm(reference.edges)), float(np.linalg.norm(candidate.edges))
    edges = (1. if ref_norm < 1e-6 and now_norm < 1e-6 else
             0. if min(ref_norm, now_norm) < 1e-6 else float(reference.edges @ candidate.edges))
    return float(np.clip(.7*color+.3*edges, 0., 1.))


class TrackContinuity:
    """Face-anchored evidence for one (person track, identity epoch, camera).

    Call for each newly processed frame, not for repeated GUI paints. A fresh
    face_confirmed flag means temporal recognition has already confirmed the
    owner AND the supplied check was a real qualified positive. It is not a
    substitute for that upstream biometric confirmation.
    """
    def __init__(self, track_id, identity_epoch, *, config=None, generation=0):
        if any(type(value) is not int or value < 0 for value in (track_id, identity_epoch, generation)):
            raise ValueError("Track, epoch and camera generation must be nonnegative integer identifiers")
        self.config = config or ContinuityConfig()
        self._key = (track_id, identity_epoch, generation)
        self._ever_face = False
        self._last_at = self._last_frame_at = self._face_at = self._last_face_check = None
        self._anchor = self._last_box = self._velocity = None
        self._reverify_after = None
        self._face_budget_limited = False
        self._negative_pending = False

    def reset(self):
        barrier = self._last_at
        self._ever_face = False
        self._last_at = self._last_frame_at = self._face_at = self._last_face_check = None
        self._anchor = self._last_box = self._velocity = None
        self._reverify_after = barrier
        self._face_budget_limited = False
        self._negative_pending = False

    def _veto(self, reason, *, stranger=False):
        was_owner = self._ever_face
        self._face_at = self._anchor = self._last_box = self._velocity = None
        self._negative_pending = False
        if self._last_at is not None:
            self._reverify_after = max(self._last_at, self._reverify_after or 0.)
        return ContinuityDecision(CONFIRMED_NON_OWNER if stranger else
            OWNER_REVERIFICATION_REQUIRED if was_owner else UNKNOWN_PERSON, reason)

    def _accept_face(self, sample, box, checked_at, now, *, similarity=None):
        self._anchor = sample
        self._face_at = checked_at
        self._ever_face = True
        self._face_budget_limited = False
        self._negative_pending = False
        self._last_box, self._velocity = box, None
        return ContinuityDecision(OWNER_FACE_CONFIRMED, "fresh_temporal_face_confirmation", True,
            self._face_at, self.config.max_seconds-(now-checked_at), similarity, biometric_new=True)

    def observe(self, frame, box, *, now, track_id, identity_epoch, frame_at=None,
                generation=0, visible=True, person_confirmed=True, face_confirmed=False,
                face_checked_at=None, face_outcome="face_not_found", non_owner_confirmed=False,
                association_reliable=True, other_boxes=()):
        if not _number(now) or now < 0:
            return self._veto("invalid_timestamp")
        frame_at = now if frame_at is None else frame_at
        key = (track_id, identity_epoch, generation)
        if any(type(value) is not int or value < 0 for value in key):
            return self._veto("invalid_track_key")
        if key != self._key:
            self.reset()
            self._key = key
            self._last_at, self._last_frame_at = now, frame_at
            return self._veto("track_epoch_or_camera_changed", stranger=non_owner_confirmed is True)
        if self._last_at is not None and now < self._last_at:
            self.reset()
            self._last_at = now
            return self._veto("clock_moved_backwards")
        gap = now-self._last_at if self._last_at is not None else 0.
        self._last_at = now
        if not _number(frame_at) or not 0 <= now-frame_at <= self.config.max_frame_age:
            return self._veto("stale_camera_frame")
        if self._last_frame_at is not None and frame_at <= self._last_frame_at:
            return self._veto("duplicate_or_reordered_frame")
        self._last_frame_at = frame_at
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
                or frame.shape[2] != 3 or not frame.size):
            return self._veto("invalid_camera_frame")
        box = _box(box)
        if not visible or box is None:
            return self._veto("person_observation_unreliable")
        if non_owner_confirmed is True:
            self._ever_face = False
            return self._veto("biometric_non_owner_confirmed", stranger=True)
        if gap > self.config.max_observation_gap:
            return self._veto("person_observation_gap")
        if association_reliable is not True or face_outcome in {"association_uncertain", "ambiguous_face_association"}:
            return self._veto("face_person_association_ambiguous")
        valid_check = (_number(face_checked_at) and
                       0 <= now-face_checked_at < min(self.config.max_face_check_age, self.config.max_seconds))
        new_check = valid_check and (self._last_face_check is None or face_checked_at > self._last_face_check)
        fresh_face = (person_confirmed is True and face_confirmed is True
                      and face_outcome == "owner_match" and valid_check and new_check
                      and (self._reverify_after is None or face_checked_at > self._reverify_after))
        for other in other_boxes:
            other = _box(other)
            if other is None:
                return self._veto("other_person_geometry_unknown")
            intersection = _intersection(box, other)
            if not fresh_face and (_iou(box, other) >= self.config.ambiguous_iou
                    or intersection/max(min(box[2]*box[3], other[2]*other[3]), 1e-9) >= .35):
                # A new qualified temporal face confirmation with a reliable
                # face/person association is stronger than overlapping body
                # rectangles. Cached positives cannot bypass this veto.
                return self._veto("person_crossing_or_occlusion")
        if valid_check and new_check:
            self._last_face_check = face_checked_at
        if fresh_face and self._anchor is None:
            # The upstream temporal recognizer must first earn a fresh owner
            # window after a body veto; an old cached timestamp cannot do this.
            return self._accept_face(_appearance(frame, box), box, face_checked_at, now)
        if self._face_at is None or self._anchor is None:
            return self._veto("no_face_anchored_continuity")
        if face_outcome == "uncertain_match":
            # Missing the face again is not evidence that an earlier valid
            # uncertain comparison went away. Only new face proof clears this.
            self._face_budget_limited = True
        budget = (min(self.config.max_seconds, self.config.face_hold_seconds)
                  if self._face_budget_limited or self._negative_pending else self.config.max_seconds)
        age = now-self._face_at
        memory_budget = self.config.tracking_seconds or budget
        # A real comparison that contradicts the owner never gets the longer
        # body-only memory. Missing/poor faces are not negative evidence.
        if self._face_budget_limited or self._negative_pending or face_outcome == "strong_non_owner_match":
            memory_budget = budget
        if not fresh_face and not 0 <= age < memory_budget:
            return self._veto("biometric_reverification_deadline")
        previous = self._last_box
        if previous is None:
            return self._veto("body_history_unavailable")
        diagonal = max(math.hypot(previous[2], previous[3]), 1.)
        center = (box[0]+box[2]/2, box[1]+box[3]/2)
        previous_center = (previous[0]+previous[2]/2, previous[1]+previous[3]/2)
        shift = math.hypot(center[0]-previous_center[0], center[1]-previous_center[1])/diagonal
        scale_ratio = max(box[2]/previous[2], previous[2]/box[2], box[3]/previous[3], previous[3]/box[3])
        if _iou(box, previous) < self.config.min_iou or shift > self.config.max_center_step or scale_ratio > self.config.max_scale_ratio:
            return self._veto("body_geometry_discontinuity")
        if self._velocity is not None and gap > 0:
            predicted = (previous_center[0]+self._velocity[0]*gap,
                         previous_center[1]+self._velocity[1]*gap)
            error = math.hypot(center[0]-predicted[0], center[1]-predicted[1])/diagonal
            if error > self.config.max_prediction_error:
                return self._veto("body_motion_discontinuity")
        candidate = _appearance(frame, box)
        if candidate is None:
            return self._veto("appearance_crop_unavailable")
        similarity = _appearance_similarity(self._anchor, candidate)
        if similarity < self.config.min_appearance_similarity:
            result = self._veto("appearance_discontinuity")
            return ContinuityDecision(result.state, result.reason, appearance_similarity=similarity)
        if gap > 0:
            velocity = ((center[0]-previous_center[0])/gap, (center[1]-previous_center[1])/gap)
            self._velocity = velocity if self._velocity is None else tuple(.5*a+.5*b for a, b in zip(self._velocity, velocity))
        self._last_box = box
        if fresh_face:
            # Compare the existing body reference BEFORE replacing it. One
            # accidental positive cannot paint a replacement's clothes into a
            # previously confirmed owner's appearance anchor.
            return self._accept_face(candidate, box, face_checked_at, now, similarity=similarity)
        if face_outcome == "strong_non_owner_match" or self._negative_pending:
            # Keep only the validated descriptor for the caller's original
            # short single-mismatch hold. It cannot authorize continuation,
            # renew biometry or survive any later body/context veto.
            self._negative_pending = True
            self._reverify_after = max(now, self._reverify_after or 0.)
            return ContinuityDecision(OWNER_REVERIFICATION_REQUIRED,
                "qualified_mismatch_requires_reverification", False,
                self._face_at, max(0., min(budget, self.config.face_hold_seconds)-age), similarity)
        if person_confirmed is not True:
            # Pose confidence can briefly demote a still-visible, continuously
            # associated person to candidate. Suspend authorization, but retain
            # the already validated reference until its ORIGINAL face deadline.
            # All camera, gap, crossing, geometry and appearance vetoes above
            # still apply; a candidate cannot add face proof or extend trust.
            return ContinuityDecision(OWNER_REVERIFICATION_REQUIRED,
                "person_confirmation_suspended", False,
                self._face_at, max(0., budget-age), similarity)
        if age >= budget and not fresh_face:
            # Geometry, motion, appearance, visibility, camera and crossing
            # gates have all passed. Retain only a TRACKED label: no owner
            # authorization, new biometric vote, timestamp renewal or SAFE.
            return ContinuityDecision(OWNER_TRACK_CONTINUITY,
                "biometric_expired_tracking_only", False, self._face_at, 0., similarity,
                tracking_retained=True, tracking_remaining=memory_budget-age)
        face_still_fresh = (face_confirmed is True and face_outcome == "owner_match" and valid_check
                            and face_checked_at == self._face_at)
        return ContinuityDecision(OWNER_FACE_CONFIRMED if face_still_fresh else OWNER_TRACK_CONTINUITY,
            "recent_biometric_evidence" if face_still_fresh else "same_visible_face_anchored_person",
            True, self._face_at, budget-age, similarity,
            tracking_retained=not face_still_fresh, tracking_remaining=max(0., memory_budget-age))
