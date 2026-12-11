"""Ограниченный IoU tracker: temporal confirmation и независимая pose-проверка."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable, Protocol

import numpy as np

from .detection import Detection, validate_frame
from .pose_validator import PoseDecision


@dataclass(frozen=True, slots=True)
class TrackingConfig:
    confirm_frames: int = 4
    lost_timeout: float = 0.6
    match_iou: float = 0.3
    pose_threshold: float = 0.7
    pose_recheck_frames: int = 8
    pose_cache_seconds: float = 0.6
    pose_max_per_frame: int = 2
    pose_cache_iou: float = 0.65
    max_tracks: int = 128
    pose_confirmations: int = 1
    preserve_confirmed_pose: bool = True

    def __post_init__(self):
        if not isinstance(self.preserve_confirmed_pose, bool):
            raise ValueError("preserve_confirmed_pose должен быть логическим значением")
        for name in ("confirm_frames", "pose_recheck_frames", "pose_max_per_frame", "max_tracks", "pose_confirmations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} должен быть положительным целым числом")
        for name in ("lost_timeout", "match_iou", "pose_cache_iou"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} должен быть конечным положительным числом")
        if self.match_iou > 1 or self.pose_cache_iou > 1:
            raise ValueError("IoU должен быть в интервале (0, 1]")
        if not math.isfinite(self.pose_threshold) or not 0 <= self.pose_threshold <= 1:
            raise ValueError("pose_threshold должен быть в интервале [0, 1]")
        if not math.isfinite(self.pose_cache_seconds) or self.pose_cache_seconds < 0:
            raise ValueError("pose_cache_seconds должен быть конечным неотрицательным числом")


@dataclass(frozen=True, slots=True)
class TrackedDetection:
    track_id: int
    detection: Detection
    state: str
    reason: str
    visible: bool


class _PoseValidator(Protocol):
    def validate(self, frame: np.ndarray, detection: Detection) -> PoseDecision: ...


@dataclass(slots=True)
class _Track:
    track_id: int
    detection: Detection
    last_seen: float
    state: str = "candidate"
    reason: str = "temporal: waiting"
    visible: bool = True
    hits: int = 0
    high_confidence: bool = False
    pose_decision: PoseDecision | None = None
    pose_frame: int = -1
    pose_time: float = 0
    pose_box: tuple[int, int, int, int] | None = None
    valid_poses: int = 0
    pose_admitted: bool = False
    first_seen: float = 0.
    missed_updates: int = 0


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    intersection = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0, min(ay + ah, by + bh) - max(ay, by),
    )
    union = max(0, aw) * max(0, ah) + max(0, bw) * max(0, bh) - intersection
    return intersection / union if union > 0 else 0


class PersonTracker:
    """Состояния возвращаются снимками; count включает только confirmed.

    Отсутствующий confirmed удерживается до lost_timeout с visible=False. Lost
    выдаётся на один update, затем удаляется; вернувшийся после таймаута объект
    получает новый ID и заново подтверждается. Это IoU-сопоставление, не ReID.
    """

    def __init__(
        self, config: TrackingConfig, pose_validator: _PoseValidator | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.pose_validator = pose_validator
        self.clock = clock
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self._frame = 0
        self.last_diagnostics: dict = {}

    def reset(self):
        self._tracks.clear()
        self._frame = 0
        self.last_diagnostics = {}

    def update(self, frame: np.ndarray, detections: list[Detection]) -> list[TrackedDetection]:
        validate_frame(frame)
        now = self.clock()
        self._frame += 1
        expired = []
        for track_id, track in list(self._tracks.items()):
            if not track.visible and now - track.last_seen >= self.config.lost_timeout:
                expired.append(TrackedDetection(track_id, track.detection, "lost", "lost: timeout", False))
                del self._tracks[track_id]
        detections = [d for d in detections if d.label == "person" and math.isfinite(d.score)
                      and d.box[2] > 0 and d.box[3] > 0]
        # Глобальный порядок IoU обеспечивает one-to-one независимо от порядка YOLO.
        pairs = sorted(
            ((box_iou(track.detection.box, detection.box), track_id, index)
             for track_id, track in self._tracks.items()
             for index, detection in enumerate(detections)),
            reverse=True,
        )
        matched_tracks, matched_detections = set(), set()
        continuous_confirmed = set()
        for overlap, track_id, index in pairs:
            if overlap < self.config.match_iou:
                break
            if track_id in matched_tracks or index in matched_detections:
                continue
            track = self._tracks[track_id]
            if (track.visible and track.state == "confirmed"
                    and overlap >= self.config.pose_cache_iou):
                continuous_confirmed.add(track_id)
            if not track.visible:
                track.hits = 0
                track.pose_decision = None
                track.valid_poses = 0
                track.pose_admitted = False
            if overlap < self.config.pose_cache_iou:
                track.pose_admitted = False
            track.detection = detections[index]
            track.last_seen, track.visible = now, True
            track.missed_updates = 0
            matched_tracks.add(track_id)
            matched_detections.add(index)
        for track_id, track in list(self._tracks.items()):
            if track_id not in matched_tracks:
                if now - track.last_seen >= self.config.lost_timeout:
                    expired.append(TrackedDetection(track_id, track.detection, "lost", "lost: timeout", False))
                    del self._tracks[track_id]
                    continue
                track.visible = False
                track.missed_updates += 1
                track.hits = 0
                track.pose_decision = None
                track.pose_admitted = False
                track.reason = "held: brief miss" if track.state == "confirmed" else "temporal: interrupted"
        for index, detection in enumerate(detections):
            if index not in matched_detections and len(self._tracks) < self.config.max_tracks:
                track = _Track(self._next_id, detection, now, first_seen=now)
                self._tracks[self._next_id] = track
                self._next_id += 1

        budget = self.config.pose_max_per_frame
        # Старейшая проверка первой: отклонённый объект не занимает весь бюджет.
        for track in sorted(self._tracks.values(), key=lambda t: (t.pose_frame, t.track_id)):
            if not track.visible:
                continue
            track.hits += 1
            fresh_positive_pose = False
            high = track.detection.score >= self.config.pose_threshold
            if high:
                decision = PoseDecision(True, "confidence: high")
                # A higher YOLO score is not contrary anatomy evidence. Keep
                # already earned pose checks, without refreshing their age:
                # otherwise .69 -> .71 -> .69 makes the same visible person
                # repeatedly lose confirmation and therefore owner identity.
            else:
                fresh_pose = (
                    track.pose_decision is not None and track.pose_box is not None
                    and now - track.pose_time < self.config.pose_cache_seconds
                    and box_iou(track.pose_box, track.detection.box) >= self.config.pose_cache_iou
                )
                if track.high_confidence and not fresh_pose:
                    # First-ever/high-only or expired anatomy proof is not a
                    # shortcut: doubtful detections still need independent
                    # positive checks after becoming low-confidence.
                    track.pose_decision = None
                    track.valid_poses = 0
                if track.pose_box is not None and box_iou(track.pose_box, track.detection.box) < self.config.pose_cache_iou:
                    track.valid_poses = 0
                cached = (
                    track.pose_decision is not None and track.pose_box is not None
                    and self._frame - track.pose_frame < self.config.pose_recheck_frames
                    and now - track.pose_time < self.config.pose_cache_seconds
                    and box_iou(track.pose_box, track.detection.box) >= self.config.pose_cache_iou
                    and not (track.hits >= self.config.confirm_frames and track.valid_poses < self.config.pose_confirmations)
                )
                if cached:
                    decision = track.pose_decision
                elif self.pose_validator is None:
                    decision = PoseDecision(False, "pose: validator unavailable")
                elif budget:
                    decision = self.pose_validator.validate(frame, track.detection)
                    fresh_positive_pose = bool(decision.accepted)
                    budget -= 1
                    track.pose_decision = decision
                    track.pose_frame, track.pose_time = self._frame, now
                    track.pose_box = track.detection.box
                    track.valid_poses = track.valid_poses + 1 if decision.accepted else 0
                    if track.valid_poses >= self.config.pose_confirmations:
                        track.pose_admitted = True
                else:
                    decision = PoseDecision(False, "pose: waiting for budget")
            track.high_confidence = high
            if not decision.accepted:
                track.state = "candidate"
                track.reason = decision.reason
                # Настоящий отказ требует новой последовательности; ожидание
                # вычислений само по себе не является отрицательным результатом.
                if decision.reason != "pose: waiting for budget":
                    track.hits = 0
                    track.pose_admitted = False
            elif (track.state == "confirmed" or track.hits >= self.config.confirm_frames) and (
                high or track.valid_poses >= self.config.pose_confirmations
                or (self.config.preserve_confirmed_pose and track.track_id in continuous_confirmed
                    and track.pose_admitted and fresh_positive_pose)
            ):
                # Initial doubtful candidates still need independent repeated
                # anatomy checks. A continuously matched, already confirmed
                # body with a NEW positive anatomy result need not repeat its
                # initial admission each time .70 confidence/cache age flips.
                # That admission must previously include all required pose
                # checks; high YOLO scores alone cannot earn this privilege.
                # Cache hits, budget waits, misses and geometry changes cannot
                # use this path. This is person evidence, never owner identity.
                track.state = "confirmed"
                track.reason = decision.reason
            else:
                # A formerly high-confidence track without fresh independent
                # pose evidence still needs the configured confirmations.
                track.state = "candidate"
                track.reason = f"temporal: {track.hits}/{self.config.confirm_frames}; {decision.reason}"
        snapshots = [TrackedDetection(t.track_id, t.detection, t.state, t.reason, t.visible)
                     for t in self._tracks.values()]
        # A People=0 card alone cannot distinguish a detector miss from a
        # present candidate awaiting anatomy/temporal checks. Keep one bounded,
        # metadata-only snapshot; never retain frames or a growing history.
        self.last_diagnostics = {
            "update": self._frame,
            "detections_after_filtering": len(detections),
            "confirmed_tracks": sum(t.state == "confirmed" for t in self._tracks.values()),
            "visible_confirmed_tracks": sum(t.state == "confirmed" and t.visible for t in self._tracks.values()),
            "candidate_tracks": sum(t.state == "candidate" for t in self._tracks.values()),
            "lost_tracks": len(expired),
            "tracks": [{
                "track_id": t.track_id, "state": t.state, "visible": t.visible,
                "reason": t.reason, "confidence": t.detection.score,
                "box": list(t.detection.box), "age_seconds": max(0., now-t.first_seen),
                "last_seen_age_seconds": max(0., now-t.last_seen),
                "missed_updates": t.missed_updates,
                "temporal_hits": t.hits, "required_hits": self.config.confirm_frames,
                "pose_checks_accepted": t.valid_poses,
                "pose_admitted": t.pose_admitted,
                "required_pose_checks": self.config.pose_confirmations,
                "pose_gate": "high_confidence_bypass" if t.high_confidence else "anatomy_required",
                "pose_accepted": t.pose_decision.accepted if t.pose_decision else None,
                "pose_reason": t.pose_decision.reason if t.pose_decision else None,
                "pose_age_seconds": max(0., now-t.pose_time) if t.pose_decision else None,
            } for t in self._tracks.values()],
        }
        return sorted(expired + snapshots, key=lambda t: t.track_id)
