"""Opt-in, bounded JSONL diagnostics; never serialize an image or embedding."""

from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
import math

from .paths import user_data_dir

LOGGER = logging.getLogger(__name__)


_STATES = {"UNKNOWN", "CANDIDATE_OWNER", "CONFIRMED_OWNER", "CANDIDATE_NON_OWNER", "CONFIRMED_NON_OWNER"}
_SEMANTICS = {"OWNER_CONFIRMED", "NON_OWNER_CONFIRMED", "IDENTITY_UNCERTAIN", "FACE_NOT_FOUND",
              "LOW_QUALITY", "OCCLUDED", "IDENTITY_PENDING"}
_OWNER_BASES = {"OWNER_FACE_CONFIRMED", "OWNER_TRACK_CONTINUITY", "OWNER_REVERIFICATION_REQUIRED",
                "UNKNOWN_PERSON", "CONFIRMED_NON_OWNER"}
_CONTINUITY_REASONS = {"invalid_timestamp", "invalid_track_key", "track_epoch_or_camera_changed",
    "clock_moved_backwards", "stale_camera_frame", "duplicate_or_reordered_frame", "invalid_camera_frame",
    "person_observation_unreliable", "person_confirmation_suspended", "biometric_non_owner_confirmed", "person_observation_gap",
    "face_person_association_ambiguous", "person_crossing_or_occlusion", "qualified_mismatch_requires_reverification",
    "fresh_temporal_face_confirmation", "no_face_anchored_continuity", "biometric_reverification_deadline",
    "body_history_unavailable", "body_geometry_discontinuity", "body_motion_discontinuity",
    "appearance_crop_unavailable", "appearance_discontinuity", "recent_biometric_evidence",
    "same_visible_face_anchored_person", "other_person_geometry_unknown", "biometric_expired_tracking_only"}
_OUTCOMES = {"owner_match", "strong_non_owner_match", "uncertain_match", "face_not_found",
             "low_quality_face", "occluded", "face_occluded", "ambiguous_face_association", "association_uncertain", "uncertain"}
_QUALITY_REASONS = {"low_detection_confidence", "face_too_small", "face_too_close", "face_partially_outside_frame",
                    "face_crop_empty", "face_too_dark", "face_too_bright", "face_blurred", "landmarks_unavailable",
                    "landmarks_invalid", "landmarks_outside_face", "extreme_head_pose", "eye_region_not_visible",
                    "invalid_face_embedding", "insufficient_quality_for_non_owner_evidence"}
_REASONS = {"no identity evidence", "invalid identity timestamp", "identity clock moved backwards",
            "owner hold expired", "non-owner evidence expired", "identity evidence expired",
            "consecutive strong non-owner matches", "owner revalidated", "face temporarily unavailable",
            "face quality temporarily insufficient", "face temporarily occluded",
            "ambiguous face association; awaiting fresh evidence", "strong non-owner evidence awaiting confirmation",
            "similarity uncertain; awaiting fresh owner evidence", "owner confirmed by temporal window and median",
            "non-owner remains confirmed", "non-owner evidence awaiting confirmation", "insufficient fresh owner matches",
            "face not found", "face quality insufficient", "face occluded", "ambiguous face association", "similarity uncertain"}


def _finite(value):
    try:
        return value if type(value) in (int, float) and math.isfinite(value) else None
    except OverflowError:
        return None


def safe_profile_audit(metadata, *, _include_audit=True):
    """Copy only scalar calibration statistics; never serialize a profile object."""
    if not isinstance(metadata, dict):
        return {}
    numeric = {"sample_count", "threshold", "non_owner_threshold", "positive_min", "positive_mean", "positive_median", "positive_p10",
               "negative_max", "near_duplicate_pairs", "quality_policy_version", "leave_one_out_min",
               "leave_one_out_mean", "leave_one_out_median", "leave_one_out_p10", "below_threshold_count",
               "coverage_fraction", "fresh_threshold_reference"}
    boolean = {"negative_calibration_stale", "legacy_quality_unknown", "needs_review", "threshold_changed"}
    result = {key: _finite(value) for key, value in metadata.items() if key in numeric}
    result.update({key: value for key, value in metadata.items() if key in boolean and type(value) is bool})
    warning = metadata.get("warning_code")
    if isinstance(warning, str) and warning in {"", "insufficient_owner_view_coverage", "near_duplicate_samples", "legacy_sample_quality_unknown"}:
        result["warning_code"] = warning
    scope = metadata.get("scope")
    if isinstance(scope, str) and scope == "positive_sample_repeatability_only_not_false_accept_rate":
        result["scope"] = scope
    if _include_audit and isinstance(metadata.get("audit"), dict):
        result["audit"] = safe_profile_audit(metadata["audit"], _include_audit=False)
    return result


def safe_identity_detail(detail):
    """Explicit JSON allowlist shared by opt-in recording and GUI export.

    Values from unknown keys, free text and nested arrays cannot leak through a
    generic dictionary dump. Similarities are intentionally allowed diagnostics;
    embeddings, landmarks, face coordinates and images are never included.
    """
    if not isinstance(detail, dict):
        return {}
    numeric = {"track_id", "identity_epoch", "face_confidence", "similarity", "similarity_median", "threshold", "non_owner_threshold",
               "checked_at", "last_check_at", "identity_checks", "owner_matches", "owner_votes", "mismatch_count",
               "non_owner_votes", "valid_samples", "unknown_count", "consecutive_mismatches", "history_size",
               "window_size", "last_valid_identity_age", "hold_remaining", "number_of_people",
               "biometric_at", "continuity_remaining", "appearance_similarity", "identity_latency_ms",
               "last_owner_confirmation_age", "track_last_seen", "track_appeared_at", "tracking_remaining",
               "face_full_frame_count", "face_hypothesis_count"}
    boolean = {"face_found", "face_detected", "holding", "ever_owner_confirmed", "negative_evidence_allowed",
               "continuity_authorized", "biometric_new", "person_visible", "quality_retry", "tracking_retained"}
    result = {key: _finite(value) for key, value in detail.items() if key in numeric}
    result.update({key: value for key, value in detail.items() if key in boolean and type(value) is bool})
    enums = {"state": _STATES, "identity_state": _STATES | _SEMANTICS, "identity_semantics": _SEMANTICS,
             "owner_basis": _OWNER_BASES, "continuity_state": _OWNER_BASES, "continuity_reason": _CONTINUITY_REASONS,
             "face_quality": {"VALID", "UNCERTAIN", "FACE_NOT_FOUND", "LOW_QUALITY", "OCCLUDED"},
             "outcome": _OUTCOMES, "quality_reason": _QUALITY_REASONS, "reason": _REASONS,
             "alignment": {"ok", "failed", "skipped", "unknown"}, "last_confirmed_identity": _STATES,
             "person_state": {"candidate", "confirmed", "lost"},
             "face_detection_source": {"full_frame", "person_roi"},
             "face_association_conflict": {"multiple_person_tracks", "multiple_face_candidates"},
             "security_state": {"SAFE", "OWNER_TRACKED", "WARNING", "ALERT", "NO_PERSON", "UNKNOWN", "OFFLINE"},
             "security_kind": {"UNVERIFIED_PERSON", "NON_OWNER", "ADDITIONAL_PERSON", "OWNER_ONLY", "OWNER_TRACKED", "NO_PERSON", "UNCERTAIN"}}
    for key, allowed in enums.items():
        value = detail.get(key)
        if isinstance(value, str) and value in allowed:
            result[key] = value
    face_crop = detail.get("face_crop")
    if isinstance(face_crop, (list, tuple)) and len(face_crop) == 2:
        result["face_crop"] = [_finite(value) for value in face_crop]
    similarities = detail.get("template_similarities")
    if isinstance(similarities, (list, tuple)):
        result["template_similarities"] = [value for value in map(_finite, similarities[:20])
                                           if value is not None and -1 <= value <= 1]
    quality = detail.get("quality_metrics")
    if isinstance(quality, dict):
        allowed = {"face_confidence", "visible_fraction", "brightness", "sharpness", "raw_sharpness",
                   "normalized_sharpness", "sharpness_threshold", "face_width", "face_height", "quality_width",
                   "quality_height", "eye_span_ratio", "head_roll", "nose_position", "min_eye_contrast", "selection_score",
                   "head_roll_degrees", "head_yaw_proxy", "head_pitch_proxy", "initial_face_confidence"}
        result["quality_metrics"] = {key: _finite(value) for key, value in quality.items() if key in allowed}
        if type(quality.get('detector_contrast')) is bool:
            result['quality_metrics']['detector_contrast'] = quality['detector_contrast']
    history = detail.get("quality_history")
    if isinstance(history, (list, tuple)):
        result["quality_history"] = [value for value in history[:32] if isinstance(value, str) and value in _OUTCOMES]
    if isinstance(detail.get("calibration"), dict):
        result["calibration"] = safe_profile_audit(detail["calibration"])
    timestamp = detail.get("timestamp")
    if isinstance(timestamp, str) and len(timestamp) <= 40:
        try:
            result["timestamp"] = datetime.fromisoformat(timestamp).isoformat()
        except ValueError:
            pass
    return result



def safe_camera_context(context):
    """Strict scalar-only mailbox snapshot; never query the driver here."""
    if not isinstance(context, dict):
        return {}
    result = {key: _finite(context[key]) for key in
              ('frame_at', 'camera_generation', 'camera_fps', 'camera_native_fps', 'camera_delivery_fps') if key in context}
    mode = context.get('camera_mode')
    if isinstance(mode, dict):
        safe = {key: _finite(mode[key]) for key in ('width', 'height', 'fps') if key in mode}
        safe['backend'] = mode.get('backend') if mode.get('backend') in {'DSHOW','MSMF','AVFOUNDATION','V4L2'} else None
        safe['fourcc'] = mode.get('fourcc') if mode.get('fourcc') in {'MJPG','YUY2','YUYV','NV12','H264','AVC1','RGB3','BGR3'} else None
        result['camera_mode'] = safe
    controls = context.get('camera_controls')
    if isinstance(controls, dict):
        values = controls.get('image_controls', {})
        result['camera_controls'] = {'image_controls':
            {key: _finite(values[key]) for key in ('exposure','auto_exposure','gain','focus','autofocus')
             if isinstance(values, dict) and key in values},
            'query_latency_ms': _finite(controls.get('query_latency_ms')), 'read_only': controls.get('read_only') is True}
        stamp = controls.get('timestamp')
        if isinstance(stamp, str) and len(stamp) <= 40:
            try:
                result['camera_controls']['timestamp'] = datetime.fromisoformat(stamp).isoformat()
            except ValueError:
                pass
    return result


class IdentityRecorder:
    def __init__(self, path=None, *, max_bytes=2 * 1024 * 1024, backups=2):
        self.path = path or user_data_dir() / 'logs' / 'identity-diagnostics.jsonl'
        self._handler = None
        self._checked = {}
        self._last_scene = None
        self._last_detection_at = None
        self._failed = False
        self._max_bytes, self._backups = max_bytes, backups

    def record(self, identities, decision, *, context=None):
        if self._failed:
            return
        active = {item.track_id for item in identities}
        self._checked = {key: value for key, value in self._checked.items() if key in active}
        try:
            for item in identities:
                detail = item.debug
                checked = detail.get('checked_at')
                key = (detail.get('identity_epoch'), checked, detail.get('state'),
                       detail.get('owner_basis'), detail.get('continuity_reason'),
                       detail.get('person_state'), decision.state)
                previous = self._checked.get(item.track_id)
                if previous == key:
                    continue
                self._checked[item.track_id] = key
                safe = safe_identity_detail(detail)
                # The allowlist removes vectors, landmarks, pixels and free text.
                row = dict(safe)
                row.update(timestamp=datetime.now(timezone.utc).isoformat(),
                    record_type='identity_check' if previous is None or previous[1] != checked else 'state_transition',
                    track_id=item.track_id, face_detected=detail.get('face_found') is True,
                    face_quality=safe.get('face_quality', 'UNCERTAIN'),
                    outcome=safe.get('outcome', 'uncertain'),
                    identity_state=safe.get('state') if safe.get('state') in _STATES else 'UNKNOWN',
                    identity_semantics=safe.get('identity_state') if safe.get('identity_state') in _SEMANTICS else 'IDENTITY_PENDING',
                    owner_votes=safe.get('owner_matches'), non_owner_votes=safe.get('mismatch_count'),
                    security_state=decision.state,
                    security_kind=getattr(decision, 'kind', 'UNCERTAIN')
                        if getattr(decision, 'kind', None) in {'UNVERIFIED_PERSON','NON_OWNER','ADDITIONAL_PERSON','OWNER_ONLY','OWNER_TRACKED','NO_PERSON'} else 'UNCERTAIN',
                    number_of_people=decision.people_count)
                metrics = safe.get('quality_metrics', {})
                row['head_pose'] = {'method': 'yunet_five_landmark_geometry_proxy_not_3d_angles',
                    **{name: metrics[key] for name, key in (('roll_degrees','head_roll_degrees'),
                       ('yaw_proxy','head_yaw_proxy'), ('pitch_proxy','head_pitch_proxy')) if key in metrics}}
                row['biometric_state'] = safe.get('state')
                row['tracking_continuity'] = safe.get('continuity_state')
                row['owner_reset_reason'] = (safe.get('continuity_reason')
                    if safe.get('owner_basis') == 'OWNER_REVERIFICATION_REQUIRED'
                    and safe.get('continuity_authorized') is not True else None)
                row['unknown_reason'] = ((safe.get('continuity_reason') or safe.get('quality_reason')
                    or safe.get('outcome') or 'waiting_temporal_confirmation')
                    if decision.state == 'UNKNOWN' else None)
                row.update(safe_camera_context(context))
                self._emit(row)
            scene = (decision.state, getattr(decision, 'kind', None), decision.people_count)
            if not identities and scene != self._last_scene:
                self._emit({'timestamp': datetime.now(timezone.utc).isoformat(), 'record_type': 'scene_state',
                            'security_state': decision.state, 'number_of_people': decision.people_count,
                            **safe_camera_context(context)})
            self._last_scene = scene
        except (OSError, ValueError, TypeError):
            self._failed = True
            self.close()
            LOGGER.warning('Identity diagnostic recording disabled: cannot write report', exc_info=True)

    def _emit(self, row):
        if self._handler is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handler = RotatingFileHandler(self.path, maxBytes=self._max_bytes,
                                               backupCount=self._backups, encoding='utf-8')
            self._handler.handleError = self._write_failed
        record = logging.LogRecord(__name__, logging.INFO, '', 0,
                                  json.dumps(row, ensure_ascii=False, allow_nan=False), (), None)
        self._handler.emit(record)

    def record_detection(self, detector, tracking, decision, *, context=None):
        """Record bounded detector metadata at 4Hz and whenever People changes.

        A strict allowlist strips arbitrary objects, coordinates and free text.
        Network output here is already filtered by Ultralytics confidence/NMS.
        """
        if self._failed:
            return
        context = safe_camera_context(context)
        at = context.get('frame_at')
        key = (decision.people_count, decision.state)
        previous = self._last_detection_at
        if (previous is not None and key == previous[1] and at is not None
                and previous[0] is not None and 0 <= at-previous[0] < .25):
            return
        self._last_detection_at = (at, key)
        detector = detector if isinstance(detector, dict) else {}
        tracking = tracking if isinstance(tracking, dict) else {}
        safe_detector = {key: _finite(detector.get(key)) for key in
                         ('confidence_threshold', 'returned_detections', 'accepted_detections')}
        safe_detector['stage'] = 'ultralytics_post_nms_confidence_filtered'
        safe_detector['detections'] = []
        for item in detector.get('detections', [])[:128]:
            if not isinstance(item, dict):
                continue
            reason = item.get('reason')
            safe_detector['detections'].append({
                'confidence': _finite(item.get('confidence')), 'class_id': _finite(item.get('class_id')),
                'accepted': item.get('accepted') is True,
                'reason': reason if reason in {'other_class_or_confidence','invalid_coordinates',
                           'person_accepted','empty_box'} else 'unknown'})
        safe_tracking = {key: _finite(tracking.get(key)) for key in
                         ('update','detections_after_filtering','confirmed_tracks',
                          'visible_confirmed_tracks','candidate_tracks','lost_tracks')}
        safe_tracking['tracks'] = []
        for item in tracking.get('tracks', [])[:128]:
            if not isinstance(item, dict):
                continue
            row = {key: _finite(item.get(key)) for key in
                   ('track_id','confidence','age_seconds','last_seen_age_seconds','missed_updates',
                    'temporal_hits','required_hits','pose_checks_accepted','required_pose_checks','pose_age_seconds')}
            row['state'] = item.get('state') if item.get('state') in {'candidate','confirmed','lost'} else None
            row['visible'] = item.get('visible') is True
            row['pose_admitted'] = item.get('pose_admitted') is True
            row['pose_accepted'] = item.get('pose_accepted') if type(item.get('pose_accepted')) is bool else None
            reason = item.get('pose_reason')
            row['pose_reason'] = reason if reason in {'pose: face keypoints','pose: head and shoulders',
                'pose: torso and limb','pose: arm and torso','pose: insufficient coherent keypoints',
                'pose: empty candidate','pose: candidate outside frame','pose: no keypoints',
                'pose: waiting for budget','pose: validator unavailable'} else None
            row['people_exclusion'] = ('lost' if row['state'] == 'lost' else
                'not_visible' if not row['visible'] else 'awaiting_person_confirmation'
                if row['state'] == 'candidate' else None)
            safe_tracking['tracks'].append(row)
        try:
            self._emit({'timestamp': datetime.now(timezone.utc).isoformat(), 'record_type': 'detection_check',
                'security_state': decision.state, 'number_of_people': decision.people_count,
                'detector': safe_detector, 'tracking': safe_tracking, **context})
        except (OSError, ValueError, TypeError):
            self._failed = True
            self.close()
            LOGGER.warning('Detection diagnostic recording disabled: cannot write report', exc_info=True)

    @staticmethod
    def _write_failed(record):
        raise OSError('Identity diagnostic report write failed')

    def close(self):
        if self._handler is not None:
            self._handler.close()
            self._handler = None
