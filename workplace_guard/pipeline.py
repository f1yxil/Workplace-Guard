"""Camera-independent monitoring pipeline; called exclusively by a vision worker."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
import time
import uuid

import cv2
import numpy as np

from .detection import DetectorError, HOGPersonDetector
from .events import EventStore, SnapshotStore, IncidentRecorder
from .performance import Timings
from .identity import FaceIdentity, IdentityError, IdentityResult, OwnerProfile
from .identity_recorder import IdentityRecorder
from .paths import resolve_model_path
from .pose_validator import PoseValidator
from .security import SecurityStateMachine
from .tracking import PersonTracker, TrackingConfig
from .yolo_detector import YOLOPersonDetector

LOGGER = logging.getLogger(__name__)


def _timing_report(value):
    timings = getattr(value, "timings", None)
    return timings.report() if isinstance(timings, Timings) else {}


@dataclass
class PipelineResult:
    frame: np.ndarray
    status: dict
    event: dict | None
    warnings: list[str]
    tracks: list = field(default_factory=list)
    identities: list = field(default_factory=list)


def render_overlay(frame, tracks, identities, debug=False):
    """Draw cached decisions on the latest camera frame without doing inference."""
    preview = frame.copy()
    by_id = {item.track_id: item for item in identities}
    for track in tracks:
        if track.state != "confirmed" and not debug:
            continue
        ident = by_id.get(track.track_id)
        color = (90, 200, 65) if ident and ident.status == "owner" else (40, 170, 240)
        x, y, w, h = track.detection.box
        cv2.rectangle(preview, (x, y), (x+w, y+h), color, 2)
        if debug:
            detail = getattr(ident, "debug", {}) if ident else {}
            def number(key):
                value = detail.get(key)
                return f"{value:.2f}" if isinstance(value, (int, float)) else "n/a"
            def quality_number(key):
                value = detail.get("quality_metrics", {}).get(key)
                return f"{value:.1f}" if isinstance(value, (int, float)) else "n/a"
            lines = [f"#{track.track_id} {track.state} | YOLO {track.detection.score:.2f}",
                     f"basis: {getattr(ident, 'owner_basis', 'UNKNOWN_PERSON')} body={number('appearance_similarity')} ttl={number('continuity_remaining')}s",
                     track.reason,
                     f"identity: {'owner_hold' if detail.get('holding') else detail.get('state', 'UNKNOWN').lower()}",
                     f"face: {detail.get('face_found', False)} conf={number('face_confidence')} crop={detail.get('face_crop')}",
                     f"similarity={number('similarity')} median={number('similarity_median')} threshold={number('threshold')}",
                     f"strong non-owner cutoff: {number('non_owner_threshold')}",
                     f"history: {detail.get('owner_matches', 0)}/{detail.get('history_size', 0)} owner; unknown={detail.get('unknown_count', 0)} mismatch={detail.get('mismatch_count', 0)}",
                     f"quality: {detail.get('face_quality', 'UNCERTAIN')}; {detail.get('quality_reason') or 'no rejection'}",
                     f"blur raw/128px: {quality_number('raw_sharpness')} / {quality_number('normalized_sharpness')}; align={detail.get('alignment', 'n/a')}",
                     "templates: " + ", ".join(f"{v:.2f}" for v in detail.get("template_similarities", [])),
                     f"valid={detail.get('valid_samples', 0)} last valid={number('last_valid_identity_age')}s",
                     f"hold: {number('hold_remaining')}s; {detail.get('outcome', 'waiting')}",
                     ident.reason if ident else "identity: waiting"]
            for index, line in enumerate(lines):
                cv2.putText(preview, line, (max(0, x), max(18, y) + index*17),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1)
    return preview


def make_identity(settings: dict, *, model_cache=None) -> FaceIdentity:
    return FaceIdentity(
        OwnerProfile(), threshold=settings["identity_threshold"],
        confirm_frames=max(4, settings["identity_confirm_frames"]),
        interval_frames=settings["identity_interval_frames"], max_age=settings["identity_max_age"],
        hold_seconds=settings.get("identity_hold_seconds", 2.0),
        use_calibration=settings.get("identity_use_calibration", True),
        interval_seconds=settings.get("identity_interval_seconds", .3),
        window_size=max(6, settings["identity_confirm_frames"]),
        debug=settings.get("debug_detections", False),
        model_cache=model_cache,
        continuity_enabled=settings.get("owner_continuity_enabled", True),
        continuity_seconds=settings.get("owner_continuity_seconds", settings.get("identity_hold_seconds", 2.0)),
        refine_faces=True,
        lighting_retry=True,
        # Eight seconds retain only a non-authorizing OWNER_TRACKED label.
        # The two-second biometric hold and SFace thresholds are unchanged.
        tracking_memory_seconds=max(8., settings.get("owner_continuity_seconds",
                                                   settings.get("identity_hold_seconds", 2.0))),
    )


class MonitoringPipeline:
    def __init__(self, settings: dict, *, detector=None, tracker=None, identity=None,
                 events=None, snapshots=None, clock=time.monotonic, model_cache=None,
                 model_runtime=None):
        self.settings = dict(settings)
        self.clock = clock
        self.startup_metrics = {}
        model_started = time.perf_counter()
        self._warned: set[str] = set()
        self._warnings: list[str] = []
        self.events = events
        self.snapshots = snapshots
        self._last_prune = float("-inf")
        self._basis_pending = None
        self._basis_since = 0.
        self._basis_logged = None
        if self.events is None:
            try:
                self.events = EventStore()
            except Exception:
                self._warn("journal", "Журнал недоступен. Проверьте права записи в локальный каталог.")
        if self.snapshots is None:
            try:
                self.snapshots = SnapshotStore()
            except Exception:
                self._warn("snapshots", "Каталог снимков недоступен; запись снимков отключена.")
        if model_runtime is not None:
            detector = model_runtime.detector
        if detector is None:
            if settings["detector"] == "hog":
                detector = HOGPersonDetector(settings["hog_threshold"])
            else:
                # GUI never downloads in response to starting a camera session.
                if not resolve_model_path(settings["model"]).is_file():
                    raise DetectorError("Модель YOLO не найдена. Восстановите файлы приложения.")
                path = resolve_model_path(settings["model"])
                key = (str(path), path.stat().st_mtime_ns, settings["confidence"], settings["imgsz"], settings["device"])
                cached = model_cache.get("yolo") if model_cache is not None else None
                if cached is not None and cached[0] == key:
                    detector = cached[1]
                    LOGGER.info("YOLO: reuse loaded model for a new monitoring session")
                else:
                    detector = YOLOPersonDetector(settings["model"], settings["confidence"],
                                                  settings["imgsz"], settings["device"])
                    if model_cache is not None:
                        model_cache["yolo"] = (key, detector)
        self.detector = detector
        self.startup_metrics["detector_creation_seconds"] = time.perf_counter() - model_started
        if tracker is None:
            pose = None
            if model_runtime is not None:
                pose = model_runtime.pose
            elif settings["pose_enabled"] and settings["detector"] == "yolo":
                if not resolve_model_path(settings["pose_model"]).is_file():
                    raise DetectorError("Модель проверки позы не найдена. Восстановите файлы приложения.")
                path = resolve_model_path(settings["pose_model"])
                key = (str(path), path.stat().st_mtime_ns, settings["pose_imgsz"],
                       settings["device"], settings["pose_keypoint_confidence"])
                cached = model_cache.get("pose") if model_cache is not None else None
                if cached is not None and cached[0] == key:
                    pose = cached[1]
                    LOGGER.info("Pose: reuse loaded model for a new monitoring session")
                else:
                    pose = PoseValidator(settings["pose_model"], settings["pose_imgsz"],
                                         settings["device"], settings["pose_keypoint_confidence"])
                    if model_cache is not None:
                        model_cache["pose"] = (key, pose)
            tracker = PersonTracker(TrackingConfig(
                confirm_frames=settings["confirm_frames"], lost_timeout=settings["lost_timeout"],
                match_iou=settings["match_iou"], pose_threshold=settings["pose_threshold"] if pose else 0,
                pose_recheck_frames=settings["pose_recheck_frames"],
                pose_cache_seconds=settings["pose_cache_seconds"],
                pose_max_per_frame=settings["pose_max_per_frame"],
                pose_confirmations=2,
            ), pose)
        self.tracker = tracker
        self.startup_metrics["pose_deferred"] = bool(getattr(tracker, "pose_validator", None))
        self.identity = identity if identity is not None else make_identity(settings, model_cache=model_cache)
        self.security = SecurityStateMachine(settings["security_confirm_frames"],
            cooldown=settings.get("security_cooldown", .8), clock=clock,
            unverified_grace_seconds=settings.get("security_unverified_grace_seconds", 5.0))
        self.incidents = IncidentRecorder(self.events, clock, lambda message: self._warn("incident_write", message))
        self.timings = Timings()
        self.frame_is_current = lambda: True
        self.frame_captured_at = None
        self.camera_generation = 0
        self.identity_context = {}
        self._last_output_state = None
        self.stage_observer = lambda stage: None
        self._stages_observed = set()
        self.identity_recorder = IdentityRecorder() if settings.get("debug_detections") else None

    def prepare_analysis(self, *, cancelled=lambda: False, progress=lambda name: None):
        """Prepare required lazy models while capture independently connects.

        Warmup never calls process/update: no synthetic person, identity vote,
        security decision, journal event or action can be generated here. Pose
        stays lazy until a real ambiguous person requires it.
        """
        if isinstance(self.detector, YOLOPersonDetector) and not cancelled():
            progress("yolo_preparing")
            if cancelled():
                return
            started = time.perf_counter()
            reused = self.detector._warmed
            self.detector.warmup()
            if cancelled():
                return
            self.startup_metrics["yolo_warmup_seconds"] = time.perf_counter() - started
            self.startup_metrics["yolo_predictor_reused"] = reused
            progress("yolo_prepared")
        if cancelled():
            return
        if isinstance(self.identity, FaceIdentity) and self.identity.profile.exists:
            progress("identity_preparing")
            if cancelled():
                return
            started = time.perf_counter()
            try:
                self.identity.validate_models()
                if cancelled():
                    return
                self.identity.warmup()
                if cancelled():
                    return
                self.startup_metrics["identity_ready"] = True
            except (IdentityError, OSError, ValueError, cv2.error):
                LOGGER.exception("Identity model preparation unavailable")
                self.startup_metrics["identity_ready"] = False
                self._warn("identity_prepare", "Распознавание владельца недоступно. Проверьте модели в диагностике.")
            self.startup_metrics["identity_prepare_seconds"] = time.perf_counter() - started
            self.startup_metrics["face_model_load_seconds"] = dict(getattr(self.identity, "model_load_seconds", {}))
            self.startup_metrics["face_models_reused"] = bool(getattr(self.identity, "models_reused", False))
            if not cancelled():
                progress("identity_prepared")

    def reset_observations(self):
        self._basis_pending = self._basis_logged = None
        if hasattr(self.tracker, "reset"):
            self.tracker.reset()
        if hasattr(self.identity, "reset"):
            self.identity.reset()
        if hasattr(self.security, "reset"):
            self.security.reset()

    def close(self):
        if self.identity_recorder is not None:
            self.identity_recorder.close()
        try:
            self.incidents.flush(ended=True, reason="Мониторинг остановлен")
        except Exception:
            LOGGER.exception("Could not close incident")

    def model_states(self):
        pose = getattr(self.tracker, "pose_validator", None)
        return {
            "YOLO": "загружена" if isinstance(self.detector, YOLOPersonDetector) else "используется HOG",
            "pose": "выключена" if pose is None else "загружена" if getattr(pose, "_model", None) is not None else "ожидание проверки",
            "YuNet": "загружена" if getattr(self.identity, "_detector", None) is not None else "ожидание лица",
            "SFace": "загружена" if getattr(self.identity, "_recognizer", None) is not None else "ожидание лица",
            "SQLite": "доступен" if self.events is not None else "недоступен",
        }

    def _warn(self, key, message):
        if key not in self._warned:
            self._warned.add(key)
            self._warnings.append(message)
            LOGGER.warning(message)

    def _record_identity_basis(self, decision, identities):
        """A sustained trust-source change is one local event, never a snapshot."""
        now = self.clock()
        owner = next((item for item in identities if item.status in {"owner", "owner_tracked"}), None)
        basis = getattr(owner, "owner_basis", "UNKNOWN_PERSON") if owner else "OWNER_REVERIFICATION_REQUIRED"
        if basis != self._basis_pending:
            self._basis_pending, self._basis_since = basis, now
        if self.events is None:
            return
        text = None
        if (basis == "OWNER_TRACK_CONTINUITY" and now-self._basis_since >= .75
                and self._basis_logged != basis):
            text = "Владелец отслеживается по непрерывности; нового подтверждения лица нет"
        elif self._basis_logged == "OWNER_TRACK_CONTINUITY" and basis != self._basis_logged:
            text = ("Владелец повторно подтверждён по лицу" if basis == "OWNER_FACE_CONFIRMED"
                    else "Нужна повторная проверка владельца; сопровождение прервано")
        if text is not None:
            try:
                self.events.append("identity_continuity", replace(decision, reason=text, confidence=None))
            except Exception:
                self._warn("identity_basis_write", "Не удалось записать основание распознавания в журнал.")
            self._basis_logged = basis

    def process(self, frame: np.ndarray, *, draw=True) -> PipelineResult:
        started = time.perf_counter()
        if not self.frame_is_current():
            return PipelineResult(frame, {}, None, [], [], [])
        with self.timings.measure("yolo"):
            detections = self.detector.detect(frame)
        if "first_yolo_result" not in self._stages_observed:
            self._stages_observed.add("first_yolo_result")
            self.stage_observer("first_yolo_result")
        # The initial lazy model setup can take seconds. Never feed a cold,
        # outdated detection into body/identity history simply because capture
        # kept delivering frames independently in the meantime.
        if not self.frame_is_current():
            return PipelineResult(frame, {}, None, [], [], [])
        with self.timings.measure("tracking_pose"):
            tracks = self.tracker.update(frame, detections)
        if not self.frame_is_current():
            return PipelineResult(frame, {}, None, [], [], [])
        try:
            with self.timings.measure("identity"):
                identities = (self.identity.update(frame, tracks, captured_at=self.frame_captured_at,
                              camera_generation=self.camera_generation)
                              if isinstance(self.identity, FaceIdentity) else self.identity.update(frame, tracks))
        except (IdentityError, OSError, ValueError, cv2.error):
            self._warn("identity", "Идентификация недоступна. Проверьте профиль владельца и модели лица.")
            identities = [IdentityResult(t.track_id, "unknown", None, "identity unavailable",
                                         verification_available=False)
                          for t in tracks if t.state == "confirmed"]
        if not self.frame_is_current():
            # If face inference itself stalled, its mutable histories cannot
            # authorize the next fresh frame. Keep loaded models, discard trust.
            self.reset_observations()
            return PipelineResult(frame, {}, None, [], [], [])
        with self.timings.measure("security_temporal"):
            decision = self.security.update(tracks, identities)
        self._record_identity_basis(decision, identities)
        output = (decision.state, decision.settled)
        if output != self._last_output_state and not decision.changed:
            LOGGER.info("Security provisional output: state=%s settled=%s people=%d reason=%s",
                        decision.state, decision.settled, decision.people_count, decision.reason)
        self._last_output_state = output
        if decision.changed:
            # Always log the honest policy reason, including incidents. These
            # scalar facts explain continuity resets without exporting a face,
            # facial landmarks, similarity measurements or embeddings.
            LOGGER.info("Security state changed: %s; kind=%s; people=%d; reason=%s; tracks=%s",
                        decision.state, decision.kind, decision.people_count, decision.reason,
                        [{"id": item.track_id, "epoch": getattr(item, "identity_epoch", None),
                          "identity": item.status, "state": getattr(item, "identity_state", None),
                          "checks": getattr(item, "identity_checks", 0),
                          "former_owner": getattr(item, "ever_owner_confirmed", False)}
                         for item in identities])
        if self.identity_recorder is not None:
            self.identity_recorder.record(identities, decision, context=self.identity_context)
            self.identity_recorder.record_detection(
                getattr(self.detector, "last_diagnostics", {}),
                getattr(self.tracker, "last_diagnostics", {}), decision,
                context=self.identity_context)
        now = self.clock()
        if self.snapshots is not None and now - self._last_prune >= 60:
            self._last_prune = now
            try:
                self.snapshots.prune(self.settings["snapshot_retention_days"])
            except Exception:
                self._warn("prune", "Не удалось удалить устаревшие снимки. Проверьте права записи.")
        event = None
        if decision.changed and decision.state not in {"WARNING", "ALERT"}:
            event = {"id": str(uuid.uuid4()), "state": decision.state, "reason": decision.reason,
                     "people_count": decision.people_count}
            snapshot = None
            if self.events is not None:
                try:
                    self.events.append("security_change", decision, snapshot_path=snapshot)
                except Exception:
                    self._warn("event_write", "Не удалось записать событие в журнал. Мониторинг продолжается.")
        def incident_snapshot():
            if self.settings["snapshots_enabled"] and self.snapshots:
                try:
                    return self.snapshots.save(frame)
                except Exception:
                    self._warn("snapshot_save", "Не удалось сохранить снимок события. Мониторинг продолжается.")
            return None
        try:
            incident = self.incidents.observe(decision, incident_snapshot)
            event = incident or event
        except Exception:
            self._warn("incident_write", "Не удалось обновить событие в журнале. Мониторинг продолжается.")
        if event is not None:
            event["security_kind"] = decision.kind
            event["confirmed"] = True
        preview = render_overlay(frame, tracks, identities, self.settings["debug_detections"]) if draw else frame
        fps = 1 / max(time.perf_counter() - started, .000001)
        if draw and self.settings["debug_detections"]:
            cv2.putText(preview, f"Processing FPS: {fps:.1f}", (12, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (250, 250, 250), 1)
        statuses = {item.status for item in identities}
        owner_basis = next((getattr(item, "owner_basis", "UNKNOWN_PERSON")
                            for item in identities if item.status in {"owner", "owner_tracked"}),
                           "CONFIRMED_NON_OWNER" if "stranger" in statuses else
                           "OWNER_REVERIFICATION_REQUIRED" if any(item.ever_owner_confirmed for item in identities)
                           else "UNKNOWN_PERSON")
        if decision.people_count == 0:
            owner_status = "Никого нет" if decision.state == "NO_PERSON" else "Ожидание подтверждения"
        elif statuses & {"owner", "owner_tracked"} and decision.people_count > 1:
            owner_status = "Владелец и другой человек"
        elif owner_basis == "OWNER_TRACK_CONTINUITY":
            owner_status = "Владелец сопровождается; лицо не подтверждено"
        elif "owner" in statuses:
            owner_status = "Владелец присутствует"
        elif "stranger" in statuses:
            owner_status = "Посторонний присутствует"
        else:
            owner_status = "Личность не определена"
        warnings, self._warnings = self._warnings, []
        # Internal scalar evidence for the opt-in protection policy. Unlike a
        # debug overlay this must exist with debug off, and never includes an
        # image, embedding or face landmarks. The worker attaches capture age.
        by_id = {item.track_id: item for item in identities}
        proof_tracks = []
        for track in tracks:
            item = by_id.get(track.track_id)
            if item is None:
                continue
            proof_tracks.append({
                "track_id": track.track_id, "identity_epoch": item.identity_epoch,
                "identity_state": item.identity_state, "checked_at": item.checked_at,
                "visible": track.visible, "person_confirmed": track.state == "confirmed",
                "owner_previously_confirmed": item.ever_owner_confirmed,
                "evidence": getattr(item, "evidence", {}),
            })
        protection_observation = {
            "at": now, "state": decision.state, "kind": decision.kind,
            "confirmed": decision.settled,
            "incident_id": self.incidents.active["token"] if self.incidents.active else None,
            "models_ready": bool(identities) and all(item.verification_available for item in identities),
            "tracks": proof_tracks,
        }
        active_incident = self.incidents.active
        notification_incident = None
        if (decision.settled and active_incident is not None
                and decision.state == active_incident["state"]
                and decision.state in {"WARNING", "ALERT"}):
            # Use the same episode as the journal, with evidence from this
            # decision only. A held/debouncing state cannot schedule a toast.
            notification_incident = {
                "episode": active_incident["token"], "state": decision.state,
                "kind": decision.kind, "reason": decision.reason,
                "tracks": tuple(sorted((track.track_id, getattr(by_id.get(track.track_id), "identity_epoch", None))
                                       for track in tracks if track.visible and track.state == "confirmed")),
            }
        return PipelineResult(preview, {
            "state": decision.state, "reason": decision.reason, "people_count": decision.people_count,
            "security_kind": decision.kind,
            "owner_present": decision.owner_present,
            "owner_basis": owner_basis,
            "protection_observation": protection_observation,
            "notification_incident": notification_incident,
            "fps": fps, "owner_status": owner_status, "camera_status": "Камера используется",
            "model_states": self.model_states(),
            **({"identity_debug": [item.debug for item in identities],
                "detection_debug": {"detector": getattr(self.detector, "last_diagnostics", {}),
                                    "tracking": getattr(self.tracker, "last_diagnostics", {})}}
               if self.settings["debug_detections"] else {}),
            "timings": self.timings.report() | _timing_report(self.identity)
                | _timing_report(self.detector) | _timing_report(getattr(self.tracker, "pose_validator", None)),
        }, event, warnings, tracks, identities)
