"""Локальный профиль владельца и подтверждение личности по свежим наблюдениям.

YuNet находит лицо, SFace формирует 128-мерное представление. Кадры и векторы
не передаются в сеть и не попадают в лог. Это сравнение с одним добровольно
зарегистрированным владельцем, а не поиск личности в базе людей.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
import math
from pathlib import Path
import time
from typing import Callable

import cv2
import numpy as np

from .detection import validate_frame
from .paths import resolve_haar_cascade_path, resolve_model_path
from .owner_profile import IdentityError, OwnerProfile, _normalized
from .tracking import TrackedDetection, box_iou
from .performance import Timings
from .identity_temporal import TemporalIdentity
from .identity_calibration import non_owner_cutoff
from .face_quality import assess_face
from .face_association import associate_faces, contains_face
from .identity_recorder import safe_identity_detail
from .identity_continuity import (TrackContinuity, ContinuityConfig,
    OWNER_FACE_CONFIRMED, OWNER_TRACK_CONTINUITY, OWNER_REVERIFICATION_REQUIRED,
    UNKNOWN_PERSON, CONFIRMED_NON_OWNER)


DEFAULT_FACE_MODEL = "models/face_detection_yunet_2023mar.onnx"
DEFAULT_FACE_RECOGNITION_MODEL = "models/face_recognition_sface_2021dec.onnx"
LOGGER = logging.getLogger(__name__)


def load_face_cascade() -> cv2.CascadeClassifier:
    """Прочитать XML через Python, исключая Windows ANSI-пути в OpenCV.

    FileStorage в режиме MEMORY получает сам XML, а не имя файла. Поэтому
    кириллица в имени пользователя, пути установки и sys._MEIPASS безопасна.
    Каскад сохранён для диагностики; идентификация использует только SFace.
    """
    path = resolve_haar_cascade_path()
    storage = None
    try:
        xml = path.read_text(encoding="utf-8")
        storage = cv2.FileStorage(xml, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        cascade = cv2.CascadeClassifier()
        if not storage.isOpened() or not cascade.read(storage.getFirstTopLevelNode()) or cascade.empty():
            raise ValueError("OpenCV could not parse cascade XML")
        return cascade
    except (OSError, UnicodeError, cv2.error, ValueError, SystemError) as exc:
        LOGGER.error("Face cascade unavailable: path=%s; cause=%s: %s", path, type(exc).__name__, exc)
        raise IdentityError(
            "Не удалось прочитать файл обнаружения лиц haarcascade_frontalface_default.xml. "
            "Восстановите файлы приложения или переустановите его. Подробности — в журнале программы."
        ) from exc
    finally:
        if storage is not None:
            storage.release()


@dataclass(frozen=True, slots=True)
class FaceSample:
    box: tuple[int, int, int, int]
    embedding: np.ndarray | None
    confidence: float = 1.0
    landmarks: np.ndarray | None = None
    quality_reason: str | None = None
    quality_outcome: str = "VALID"
    negative_evidence_allowed: bool = True
    quality_metrics: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class IdentityResult:
    track_id: int
    status: str
    confidence: float | None
    reason: str
    debug: dict = field(default_factory=dict)
    # Policy facts are always available, including when debug logging is off.
    # No frame, facial landmarks or embedding is exposed to SecurityStateMachine.
    identity_state: str = "IDENTITY_PENDING"
    identity_checks: int = 0
    track_appeared_at: float | None = None
    checked_at: float | None = None
    ever_owner_confirmed: bool = False
    verification_available: bool = True
    identity_epoch: int | None = None
    # Fresh, quality-qualified policy evidence is separate from optional debug
    # presentation. Protection must never depend on a debug switch or infer a
    # negative face observation from the retained status alone. No pixels,
    # landmark coordinates, embeddings or per-template vectors enter this map.
    evidence: dict = field(default_factory=dict)
    owner_basis: str = UNKNOWN_PERSON


@dataclass(slots=True)
class _IdentityTrack:
    box: tuple[int, int, int, int]
    temporal: TemporalIdentity
    diagnostic: dict = field(default_factory=dict)
    face_box: tuple[int, int, int, int] | None = None
    # Time of the actual valid face-position observation. Failed checks must
    # not renew spatial association history through diagnostic.checked_at.
    face_box_at: float | None = None
    appeared_at: float = 0.
    last_seen: float = 0.
    suspended: bool = False
    epoch: int = 0
    last_logged_state: tuple | None = None
    continuity: TrackContinuity | None = None
    last_owner_at: float | None = None


class FaceIdentity:
    """Ограниченный CPU inference вне GUI-потока; кэш не подтверждает личность.

    Confidence здесь — cosine similarity с шаблонами владельца, не вероятность.
    Статус stranger возможен только после нескольких пригодных изображений лица.
    Исчезновение лица, неоднозначное сопоставление и устаревание дают unknown.
    """

    # Body continuity is independent of face hold. A brief detector miss must
    # not turn a former owner into a brand-new unverified person; a sustained
    # absence must. This matches the default person track loss deadline.
    CONTINUITY_GAP_SECONDS = .6

    def __init__(
        self, profile: OwnerProfile, threshold: float = 0.45, margin: float = 0.08,
        confirm_frames: int = 3, interval_frames: int = 5, max_age: float = 1.5,
        face_model: str | Path = DEFAULT_FACE_MODEL,
        recognition_model: str | Path = DEFAULT_FACE_RECOGNITION_MODEL,
        clock: Callable[[], float] = time.monotonic,
        hold_seconds: float = 2.0, use_calibration: bool = False,
        interval_seconds: float | None = None, window_size: int = 6,
        debug: bool = False,
        model_cache: dict | None = None,
        continuity_enabled: bool = False, continuity_seconds: float | None = None,
        refine_faces: bool = False,
        lighting_retry: bool = False,
        tracking_memory_seconds: float | None = None,
    ) -> None:
        if not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("Порог идентификации должен быть в диапазоне (0, 1].")
        if not math.isfinite(margin) or not 0 <= margin < threshold:
            raise ValueError("Зона неопределённости должна быть меньше порога идентификации.")
        for value in (confirm_frames, interval_frames):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Количество кадров должно быть положительным целым числом.")
        if not math.isfinite(max_age) or max_age <= 0:
            raise ValueError("Срок актуальности личности должен быть положительным числом.")
        if not math.isfinite(hold_seconds) or hold_seconds <= 0:
            raise ValueError("Время удержания личности должно быть конечным положительным числом.")
        if type(use_calibration) is not bool:
            raise ValueError("Флаг персональной калибровки должен быть логическим значением.")
        if interval_seconds is not None and (not math.isfinite(interval_seconds) or interval_seconds <= 0):
            raise ValueError("Интервал проверки личности должен быть положительным числом.")
        if type(window_size) is not int or window_size < confirm_frames:
            raise ValueError("Окно личности должно вмещать все подтверждения.")
        self.profile = profile
        self.threshold, self.margin = threshold, margin
        self.non_owner_threshold = threshold - margin
        self.confirm_frames, self.interval_frames, self.max_age = confirm_frames, interval_frames, max_age
        self.face_model, self.recognition_model = face_model, recognition_model
        self.clock = clock
        self.hold_seconds, self.use_calibration = hold_seconds, use_calibration
        if type(continuity_enabled) is not bool:
            raise ValueError("Continuity flag must be boolean")
        self.continuity_enabled = continuity_enabled
        if type(refine_faces) is not bool:
            raise ValueError("Face refinement flag must be boolean")
        self.refine_faces = refine_faces
        if type(lighting_retry) is not bool:
            raise ValueError("Face lighting retry flag must be boolean")
        self.lighting_retry = lighting_retry
        budget = hold_seconds if continuity_seconds is None else continuity_seconds
        self.continuity_config = ContinuityConfig(max_seconds=budget,
            face_hold_seconds=min(hold_seconds, budget), tracking_seconds=tracking_memory_seconds)
        self._manual_threshold = threshold
        self.interval_seconds, self.window_size, self.debug_enabled = interval_seconds, window_size, debug
        self._profile_statistics = {}
        self.timings = Timings()
        self._detector = None
        self._recognizer = None
        self.model_load_seconds = {"yunet": None, "sface": None}
        self.models_reused = False
        self._last_face_count = 0
        self._model_cache = model_cache
        self._models_key = None
        self.reset()

    def reset(self) -> None:
        if getattr(self, "_states", None):
            LOGGER.info("Identity histories reset: reason=pipeline_reset tracks=%s", sorted(self._states))
        self._frame = 0
        self._last_inference = -self.interval_frames
        self._last_check_at = float("-inf")
        self._states: dict[int, _IdentityTrack] = {}
        self._next_epoch = getattr(self, "_next_epoch", 0)
        self._camera_generation = None
        self._last_captured_at = None
        self._signature: tuple[int, int, int] | None = None
        self._templates: np.ndarray | None = None

    def _discard_track(self, track_id: int, reason: str, now: float) -> None:
        cache = self._states.pop(track_id, None)
        if cache is not None:
            LOGGER.info("Identity epoch reset: track=%d epoch=%d reason=%s former_owner=%s",
                        track_id, cache.epoch, reason,
                        cache.temporal.snapshot(now=now)["ever_owner_confirmed"])

    def _new_track(self, track_id: int, box: tuple, now: float, reason: str, *, camera_generation=0) -> _IdentityTrack:
        self._next_epoch += 1
        cache = _IdentityTrack(
            box, TemporalIdentity(threshold=self.threshold,
                margin=self.threshold-self.non_owner_threshold,
                required_matches=self.confirm_frames, window_size=self.window_size,
                hold_seconds=self.hold_seconds, max_history_age=max(3.0, self.max_age)),
            appeared_at=now, last_seen=now, epoch=self._next_epoch)
        cache.continuity = TrackContinuity(track_id, cache.epoch, config=self.continuity_config,
                                           generation=camera_generation)
        self._states[track_id] = cache
        LOGGER.info("Identity epoch opened: track=%d epoch=%d reason=%s", track_id, cache.epoch, reason)
        return cache

    def _load_models(self) -> None:
        if self._detector is not None and self._recognizer is not None:
            return
        face_path, recognition_path = resolve_model_path(self.face_model), resolve_model_path(self.recognition_model)
        missing = [path for path in (face_path, recognition_path) if not path.is_file()]
        if missing:
            LOGGER.error("Required face model missing: %s", ", ".join(str(path) for path in missing))
            raise IdentityError(f"Не найдена модель распознавания лица: {missing[0].name}. Восстановите модели или переустановите приложение.")
        # Shared only between sequential worker sessions. Inference must remain
        # serialized by their lifecycle owner; observation state is never cached.
        self._models_key = tuple((str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size)
                                 for path in (face_path, recognition_path))
        cached = self._model_cache.get("face_models") if self._model_cache is not None else None
        if cached is not None and cached[0] == self._models_key:
            self._detector, self._recognizer, self._warmed = cached[1:]
            self.models_reused = True
            return
        try:
            # Python handles Unicode filenames on Windows. The native OpenCV
            # ONNX readers receive bytes, including in a Cyrillic _MEIPASS.
            empty_config = np.empty(0, dtype=np.uint8)
            loading_at = time.perf_counter()
            detector = cv2.FaceDetectorYN.create(
                "onnx", np.frombuffer(face_path.read_bytes(), dtype=np.uint8),
                empty_config, (320, 320), 0.85, 0.3, 1000,
            )
            self.model_load_seconds["yunet"] = max(0., time.perf_counter() - loading_at)
            loading_at = time.perf_counter()
            recognizer = cv2.FaceRecognizerSF.create(
                "onnx", np.frombuffer(recognition_path.read_bytes(), dtype=np.uint8), empty_config,
            )
            self.model_load_seconds["sface"] = max(0., time.perf_counter() - loading_at)
        except (cv2.error, AttributeError, OSError) as exc:
            LOGGER.error("Face models failed to load: detector=%s recognizer=%s; cause=%s: %s",
                         face_path, recognition_path, type(exc).__name__, exc)
            raise IdentityError("Не удалось загрузить модели лица. Проверьте установку OpenCV и файлы моделей.") from exc
        self._detector, self._recognizer = detector, recognizer
        if self._model_cache is not None:
            self._model_cache["face_models"] = (self._models_key, detector, recognizer, False)
        LOGGER.info("Face models ready: YuNet=%s; SFace=%s; local CPU inference",
                    face_path.name, recognition_path.name)

    def validate_models(self) -> None:
        """Загрузить обе локальные модели; вызывать вне GUI-потока."""
        self._load_models()

    def warmup(self):
        """Pay lazy DNN initialization before enabling the capture button."""
        if getattr(self, "_warmed", False):
            return
        self.self_test_models()
        self.timings = Timings()
        self._warmed = True
        if self._model_cache is not None:
            self._model_cache["face_models"] = (self._models_key, self._detector, self._recognizer, True)

    def self_test_models(self) -> str:
        """Проверить реальный CPU inference YuNet и SFace без камеры/биометрии."""
        self.validate_models()
        self.inspect(np.zeros((320, 320, 3), dtype=np.uint8))
        try:
            _normalized(self._recognizer.feature(np.zeros((112, 112, 3), dtype=np.uint8)))
        except cv2.error as exc:
            LOGGER.error("SFace self-test inference failed: %s", exc)
            raise IdentityError("Модель SFace загрузилась, но не смогла обработать проверочное изображение.") from exc
        return "YuNet + SFace: local model loading and CPU inference passed"

    def inspect(self, frame: np.ndarray, *, enrollment: bool = False,
                detector_contrast: bool = False, _enrollment_retry: bool = True) -> list[FaceSample]:
        validate_frame(frame)
        if type(detector_contrast) is not bool or enrollment and detector_contrast:
            raise ValueError("Detector contrast recovery is a monitoring-only boolean option")
        self._load_models()
        height, width = frame.shape[:2]
        scale = min(1.0, 640 / max(height, width))
        if scale < 1:
            with self.timings.measure("face_resize"):
                resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
        else:
            resized = frame
        if detector_contrast:
            # Backlit YuNet detections may be rejected before SFace is tried.
            # Normalize only the bounded detector input, never the source BGR
            # pixels used by quality checks, alignment or the face recognizer.
            # Replacing the existing ROI retry adds no neural inference pass.
            with self.timings.measure("face_detector_contrast"):
                lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(lab[:, :, 0])
                resized = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        try:
            self._detector.setInputSize((resized.shape[1], resized.shape[0]))
            with self.timings.measure("face_detection"):
                _, faces = self._detector.detect(resized)
            self._last_face_count = 0 if faces is None else len(faces)
            if faces is None:
                return []
            if enrollment and self._last_face_count > 1:
                raise IdentityError("В кадре должно быть одно лицо. Уберите другие лица из кадра.")
            result = []
            # Ограничение распознаваний защищает CPU при постерах/групповом кадре.
            for detected in sorted(faces, key=lambda item: float(item[-1]), reverse=True)[:16]:
                face = np.asarray(detected, dtype=np.float32).copy()
                if face.size != 15 or not np.isfinite(face).all() or face[-1] < 0.85:
                    continue
                face[:14] /= scale
                x, y, w, h = face[:4]
                x1, y1 = max(0, int(x)), max(0, int(y))
                x2, y2 = min(width, int(math.ceil(x + w))), min(height, int(math.ceil(y + h)))
                box = (x1, y1, x2-x1, y2-y1)
                points = face[4:14].reshape(5, 2)
                # Same BGR crop, coordinate system and scale-normalized quality
                # evaluator for enrollment and recognition. Only the enrollment
                # minimum size/exposure/sharpness requirements are stricter.
                with self.timings.measure("quality_checks"):
                    quality = assess_face(frame, box, float(face[-1]), points,
                                          original_box=face[:4], enrollment=enrollment,
                                          raw_diagnostics=enrollment or self.debug_enabled)
                if quality.reason:
                    if enrollment:
                        if _enrollment_retry and quality.reason in {
                                "low_detection_confidence", "extreme_head_pose", "landmarks_outside_face",
                                "landmarks_invalid", "face_blurred"}:
                            recovered = self._enrollment_refinement(frame, box)
                            if recovered is not None:
                                result.append(recovered)
                                continue
                        raise IdentityError(self._quality_message(quality.reason))
                    result.append(FaceSample(box, None, float(face[-1]), points, quality.reason,
                                             quality.outcome, False, quality.metrics | {"alignment": "skipped",
                                                 "detector_contrast": detector_contrast}))
                    continue
                try:
                    with self.timings.measure("alignment"):
                        aligned = self._recognizer.alignCrop(frame, face)
                        if (not isinstance(aligned, np.ndarray) or aligned.shape != (112, 112, 3)
                                or aligned.dtype != np.uint8):
                            raise IdentityError("Некорректное выравнивание лица.")
                    with self.timings.measure("sface"):
                        embedding = _normalized(self._recognizer.feature(aligned).copy())
                except (cv2.error, IdentityError):
                    if enrollment:
                        raise IdentityError("Не удалось получить качественный снимок лица. Посмотрите прямо в камеру и повторите.")
                    result.append(FaceSample(box, None, float(face[-1]), points,
                                             "invalid_face_embedding", "LOW_QUALITY", False,
                                             quality.metrics | {"alignment": "failed",
                                                 "detector_contrast": detector_contrast}))
                    continue
                result.append(FaceSample(box, embedding, float(face[-1]), points,
                                         negative_evidence_allowed=(not detector_contrast and
                                             (True if enrollment else quality.negative_allowed)),
                                         quality_metrics=quality.metrics | {"alignment": "ok",
                                             "detector_contrast": detector_contrast}))
            return result
        except cv2.error as exc:
            raise IdentityError("Не удалось обработать изображение лица. Проверьте камеру, освещение и модели.") from exc

    def _enrollment_refinement(self, frame, box):
        """One native-detail retry after the global single-face check.

        Registration previously failed immediately on reduced-frame landmarks,
        while monitoring could recover them in a native-detail crop. Recheck
        original-frame size/quality after mapping; no gate or model is changed.
        """
        x, y, w, h = box
        left, top = max(0, int(x-.7*w)), max(0, int(y-.5*h))
        right, bottom = min(frame.shape[1], int(x+1.7*w)), min(frame.shape[0], int(y+1.5*h))
        if min(right-left, bottom-top) < 64 or (right-left)*(bottom-top) >= .85*frame.shape[0]*frame.shape[1]:
            return None
        global_count = self._last_face_count
        try:
            with self.timings.measure("enrollment_refinement"):
                samples = self.inspect(frame[top:bottom, left:right], enrollment=True, _enrollment_retry=False)
            if len(samples) != 1 or self._last_face_count != 1:
                return None
            sample = samples[0]
            bx, by, bw, bh = sample.box
            points = sample.landmarks+np.array([left, top]) if sample.landmarks is not None else None
            mapped = replace(sample, box=(bx+left, by+top, bw, bh), landmarks=points)
            quality = assess_face(frame, mapped.box, mapped.confidence, points, enrollment=True)
            if quality.reason or mapped.embedding is None:
                return None
            return replace(mapped, quality_metrics=quality.metrics | {"alignment": "ok",
                           "detection_source": "enrollment_roi", "detector_contrast": False})
        except IdentityError:
            return None
        finally:
            self._last_face_count = global_count

    def enrollment_sample(self, frame: np.ndarray) -> np.ndarray:
        return self.enrollment_candidate(frame)[0]

    @staticmethod
    def _same_face_hypothesis(first: FaceSample, second: FaceSample, *, single_view_retry=False) -> bool:
        """Consolidate a failed primary/retry only with matching landmarks.

        A retry can expand an inaccurate detector box so IoU alone falls below
        the duplicate cutoff. It must not invent a second face in that case.
        Five-point agreement is geometric only. A single-person, single-face
        retry may tolerate more landmark drift when the two boxes and eye
        scales agree closely. Never use this allowance for a multi-face pass.
        """
        try:
            overlap = box_iou(first.box, second.box)
            if overlap <= 0:
                return False
            a = np.asarray(first.landmarks, dtype=np.float64)
            b = np.asarray(second.landmarks, dtype=np.float64)
            if a.shape != (5, 2) or b.shape != (5, 2) or not np.isfinite(a).all() or not np.isfinite(b).all():
                return False
            spans = (float(np.linalg.norm(a[1]-a[0])), float(np.linalg.norm(b[1]-b[0])))
            span = min(spans)
            if span < 8:
                return False
            residual = np.linalg.norm(a-b, axis=1)
            median, maximum = float(np.median(residual)), float(np.max(residual))
            if median <= .2*span and maximum <= .35*span:
                return True
            if not (single_view_retry and overlap >= .82 and span >= .8*max(spans)):
                return False
            if median <= .26*span and maximum <= .45*span:
                return True
            # On a turn or with a hand over the mouth, one mouth corner may
            # move between two detector scales. Require both eyes, the nose
            # and the other mouth corner to coincide much more tightly.
            return (max(residual[:3]) <= .15*span and min(residual[3:]) <= .15*span
                    and maximum <= .55*span)
        except (TypeError, ValueError, OverflowError):
            return False

    def _refine_person_faces(self, frame, tracks, samples, *, single_person_scene=False):
        """Recover native detail before rejecting a visible face, with the same gates.

        The full-frame pass remains authoritative for finding multiple faces.
        At most two cropped detector passes run, only for missing/poor faces.
        All coordinates return to the ORIGINAL BGR frame before global spatial
        association. A crop never adds temporal votes or bypasses SFace quality.
        """
        matches, ambiguous = associate_faces(tracks, samples)
        refined = list(samples)
        height, width = frame.shape[:2]
        regions = []
        single_full_face = single_person_scene and len(samples) == 1 and self._last_face_count <= 1
        for track in tracks:
            if track.track_id in ambiguous:
                continue
            original = samples[matches[track.track_id]] if track.track_id in matches else None
            if original is not None and original.embedding is not None and not original.quality_reason:
                continue
            if original is not None:
                x, y, w, h = original.box
                region = (x-.7*w, y-.5*h, x+1.7*w, y+1.5*h)
            else:
                x, y, w, h = track.detection.box
                region = (x+.12*w, y-.08*h, x+.88*w, y+.65*h)
                cache = self._states.get(track.track_id)
                if (single_person_scene and not samples and cache is not None
                        and cache.face_box is not None and cache.face_box_at is not None
                        and 0 <= self.clock()-cache.face_box_at <= self.hold_seconds
                        and contains_face(track.detection.box, cache.face_box)):
                    # In seated close-ups the generic upper-body crop can cut
                    # through the chin. Only use the recent geometry to aim
                    # YuNet. Identity still requires a detection in this frame.
                    fx, fy, fw, fh = cache.face_box
                    region = (fx-.7*fw, fy-.5*fh, fx+1.7*fw, fy+1.5*fh)
            left, top = max(0, int(region[0])), max(0, int(region[1]))
            right, bottom = min(width, int(math.ceil(region[2]))), min(height, int(math.ceil(region[3])))
            if min(right-left, bottom-top) < 64 or (right-left)*(bottom-top) >= .85*width*height:
                continue
            roi_box = (left, top, right-left, bottom-top)
            if any(box_iou(roi_box, prior) > .8 for prior in regions):
                continue
            regions.append(roi_box)
            # Photometric recovery is useful for a missing/backlit face, but
            # unconditionally applying CLAHE also shifts good-light landmarks.
            # Prefer native BGR detail when a detected face is well exposed.
            contrast = self.lighting_retry
            if original is not None and contrast:
                ox, oy, ow, oh = original.box
                patch = frame[max(0, oy):min(height, oy+oh), max(0, ox):min(width, ox+ow)]
                if patch.size:
                    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                    contrast = float(np.mean(gray)) < 70 or float(np.std(gray)) < 20
            with self.timings.measure("face_refinement"):
                if contrast:
                    candidates = self.inspect(frame[top:bottom, left:right], detector_contrast=True)
                else:
                    candidates = self.inspect(frame[top:bottom, left:right])
            for sample in candidates:
                bx, by, bw, bh = sample.box
                mapped_box = (bx+left, by+top, bw, bh)
                if not contains_face(track.detection.box, mapped_box):
                    continue
                landmarks = (None if sample.landmarks is None else
                             np.asarray(sample.landmarks).copy()+np.array([left, top]))
                # A second view may recover a positive; it must not turn the
                # primary view's bad/occluded face into new negative evidence.
                mapped = replace(sample, box=mapped_box, landmarks=landmarks, negative_evidence_allowed=False,
                    quality_metrics=sample.quality_metrics | {"detection_source": "person_roi",
                        "detector_contrast": contrast,
                        "initial_face_confidence": original.confidence if original is not None else None})
                rank = lambda value: (value.embedding is not None and not value.quality_reason, value.confidence)
                if original is not None and self._same_face_hypothesis(original, mapped,
                        single_view_retry=single_full_face and len(candidates) == 1 and self._last_face_count <= 1):
                    # Replace only this track's already matched failed primary.
                    # Other global faces and incoherent ROI candidates remain
                    # separate; they can still veto identity as ambiguous.
                    index = matches[track.track_id]
                    if rank(mapped) > rank(refined[index]):
                        refined[index] = mapped
                    continue
                if (single_full_face and original is not None and len(candidates) == self._last_face_count == 1
                        and self._same_unusable_face(original, mapped)):
                    # Both views have already failed quality. Keep one failed
                    # observation; neither view can cast a biometric vote.
                    continue
                overlaps = [(box_iou(mapped_box, existing.box), index)
                            for index, existing in enumerate(refined)]
                overlap, index = max(overlaps, default=(0., -1))
                if overlap >= .3:
                    prior = refined[index]
                    if (mapped.landmarks is not None and prior.landmarks is not None
                            and not self._same_face_hypothesis(prior, mapped)):
                        # Overlapping rectangles do not prove these are the
                        # same face. Keep distinct landmark constellations so
                        # global association can reject a crossing/occlusion.
                        refined.append(mapped)
                    elif rank(mapped) > rank(prior):
                        refined[index] = mapped
                else:
                    refined.append(mapped)
            if len(regions) >= 2:
                break
        return refined

    @staticmethod
    def _same_unusable_face(first: FaceSample, second: FaceSample) -> bool:
        """Group uncertain landmarks only across two singleton detector passes.

        Inter-eye distance collapses on a profile. For two rejected views
        compare all five positions relative to the smaller face extent. This
        deliberately cannot merge a usable SFace hypothesis.
        """
        rejected = {"low_detection_confidence", "extreme_head_pose"}
        if (first.embedding is not None or second.embedding is not None
                or first.quality_reason not in rejected or second.quality_reason not in rejected
                or box_iou(first.box, second.box) < .85):
            return False
        a, b = np.asarray(first.landmarks), np.asarray(second.landmarks)
        if a.shape != (5, 2) or b.shape != (5, 2):
            return False
        size = min(*first.box[2:], *second.box[2:])
        offsets = np.linalg.norm(a-b, axis=1)
        return bool(np.max(offsets) <= .12*size and np.median(offsets) <= .08*size)

    def enrollment_candidate(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        """Return an accepted sample and scalar score for a bounded fresh burst."""
        samples = self.inspect(frame, enrollment=True)
        if len(samples) != 1 or self._last_face_count > 1:
            if len(samples) > 1 or self._last_face_count > 1:
                raise IdentityError("Для регистрации в кадре должен быть только один человек. Уберите другие лица из кадра.")
            raise IdentityError("Лицо не найдено. Посмотрите в камеру и проверьте освещение.")
        with self.timings.measure("sample_copy"):
            if samples[0].embedding is None:
                raise IdentityError("Не удалось получить качественный снимок лица. Повторите снимок.")
            return samples[0].embedding.copy(), float(samples[0].quality_metrics.get("selection_score", 0.))

    @staticmethod
    def _quality_message(reason):
        return {
            "face_too_small": "Подойдите ближе: лицо слишком маленькое.",
            "face_too_close": "Слишком близко. Немного отодвиньтесь от камеры.",
            "face_too_dark": "Слишком темно. Добавьте освещение перед лицом.",
            "face_too_bright": "Слишком светло. Уберите свет, направленный прямо в камеру.",
            "face_blurred": "Не двигайтесь: изображение лица размыто.",
            "low_detection_confidence": "Лицо видно недостаточно чётко. Посмотрите прямо в камеру.",
            "extreme_head_pose": "Посмотрите прямо в камеру: поворот головы слишком сильный.",
            "eye_region_not_visible": "Глаза недостаточно видны. Уберите руку от лица и посмотрите в камеру.",
        }.get(reason, "Посмотрите прямо в камеру: лицо и глаза должны быть полностью видны.")

    @staticmethod
    def check_enrollment_quality(frame, sample):
        quality = assess_face(frame, sample.box, sample.confidence, sample.landmarks, enrollment=True)
        if quality.reason:
            raise IdentityError(FaceIdentity._quality_message(quality.reason))
        return quality

    @staticmethod
    def _contains_face(person: tuple[int, int, int, int], face: tuple[int, int, int, int]) -> bool:
        return contains_face(person, face)

    def update(self, frame: np.ndarray, tracks: list[TrackedDetection], *, captured_at=None,
               camera_generation=0) -> list[IdentityResult]:
        validate_frame(frame)
        self._frame += 1
        now = self.clock()
        # Reject reused camera observations BEFORE detector retries, temporal
        # votes or a non-owner epoch replacement can erase freshness history.
        # The legacy API without captured_at still treats each update as new.
        fresh_camera_frame = True
        generation_valid = type(camera_generation) is int and camera_generation >= 0
        if not generation_valid:
            fresh_camera_frame = False
        elif self._camera_generation != camera_generation:
            if self._camera_generation is not None:
                for track_id in list(self._states):
                    self._discard_track(track_id, "camera_generation_changed", now)
                self._states.clear()
                self._last_inference = -self.interval_frames
                self._last_check_at = float("-inf")
            self._camera_generation = camera_generation
            self._last_captured_at = None
        if captured_at is not None:
            timestamp_valid = (type(captured_at) in (int, float) and math.isfinite(captured_at)
                and 0 <= now-captured_at <= self.continuity_config.max_frame_age)
            if (not timestamp_valid or not generation_valid
                    or (self._last_captured_at is not None and captured_at <= self._last_captured_at)):
                fresh_camera_frame = False
            else:
                self._last_captured_at = captured_at
        if not fresh_camera_frame:
            for cache in self._states.values():
                former_owner = cache.temporal.snapshot(now=now)["ever_owner_confirmed"]
                cache.temporal.reset(preserve_owner_provenance=former_owner)
        signature = self.profile.signature()
        if signature != self._signature:
            for track_id in list(self._states):
                self._discard_track(track_id, "owner_profile_changed", now)
            self._states.clear()
            self._templates = self.profile.load() if signature is not None else None
            metadata = self.profile.metadata() if signature is not None else {}
            self._profile_statistics = {key: metadata.get(key) for key in (
                "positive_min", "positive_mean", "positive_median", "positive_p10", "sample_count", "near_duplicate_pairs")}
            self._profile_statistics["audit"] = metadata.get("audit", {})
            self.threshold = (metadata.get("threshold", self._manual_threshold)
                              if self.use_calibration and signature is not None else self._manual_threshold)
            self.non_owner_threshold = non_owner_cutoff(
                self.threshold, self._profile_statistics["audit"], margin=self.margin)
            self._profile_statistics["non_owner_threshold"] = self.non_owner_threshold
            self._profile_statistics["non_owner_cutoff_method"] = "independent-owner-view-safety-margin"
            self._signature = signature
            self._last_inference = -self.interval_frames
            self._last_check_at = float("-inf")
        if self._templates is None:
            return [IdentityResult(track.track_id, "unknown", None, "identity: owner profile absent",
                                   verification_available=False) for track in tracks]
        visible = [track for track in tracks if track.state == "confirmed" and track.visible][:64]
        active_tracks = {track.track_id: track for track in tracks
                         if track.state in {"confirmed", "candidate"}}
        for track_id, cache in list(self._states.items()):
            track = active_tracks.get(track_id)
            if track is None:
                self._discard_track(track_id, "person_track_ended", now)
            elif (not track.visible or cache.suspended) and now-cache.last_seen >= self.CONTINUITY_GAP_SECONDS:
                self._discard_track(track_id, "body_absence_timeout", now)
        for track in active_tracks.values():
            cached = self._states.get(track.track_id)
            if not track.visible:
                if cached is not None and not cached.suspended:
                    # Remove current authorization immediately, but do not erase
                    # the former-owner fact on a single missed person detection.
                    cached.temporal.reset(preserve_owner_provenance=True)
                    if cached.continuity is not None:
                        cached.continuity.reset()
                    cached.face_box = None
                    cached.face_box_at = None
                    cached.suspended = True
                    LOGGER.info("Identity evidence suspended: track=%d epoch=%d reason=brief_body_miss",
                                track.track_id, cached.epoch)
                continue
            # Compare adjacent person boxes, not the box from an old face check.
            # A visible pose candidate remains the same observed body. It may
            # not authorize SAFE, but must not erase the owner's provenance.
            if cached is not None and box_iou(cached.box, track.detection.box) < 0.15:
                self._discard_track(track.track_id, "body_geometry_discontinuity", now)
                cached = None
            elif cached is not None:
                cached.box = track.detection.box
                cached.last_seen = now
                cached.suspended = False
            if cached is None and track.state == "confirmed":
                self._new_track(track.track_id, track.detection.box, now, "confirmed_person",
                                camera_generation=self._camera_generation or 0)
        # A rejected face used to wait the normal interval again. At 6--8 FPS
        # this could miss the few usable frames between head/hand movements.
        # Recover on a NEW frame at most four times/second, with unchanged
        # quality/threshold/window rules and no expiry extension.
        retry_quality = self.refine_faces and any(
            self._states[track.track_id].diagnostic.get("outcome") in
            {"face_not_found", "low_quality_face", "face_occluded", "ambiguous_face_association"}
            for track in visible if track.track_id in self._states)
        interval = (min(self.interval_seconds, .25) if retry_quality and self.interval_seconds is not None
                    else self.interval_seconds)
        # A first good view can be brief both at startup and after an occlusion.
        # A live positive vote schedules sampling while this single body is visible.
        if interval is not None and len(visible) == 1 and sum(t.visible for t in active_tracks.values()) == 1:
            returning = self._states[visible[0].track_id]
            pending = returning.temporal.snapshot(now=now)
            if (pending["state"] == "CANDIDATE_OWNER"
                    and pending["owner_matches"] > 0
                    and not pending["mismatch_count"] and pending["candidate_until"] is not None
                    and now < pending["candidate_until"]):
                # A short frontal glimpse can contain the entire confirmation
                # window. Inspect the next distinct frames while the first
                # vote is live. This changes sampling, never the vote count.
                interval = min(interval, .12)
            elif retry_quality and returning.last_owner_at is not None:
                if now-returning.last_owner_at <= self.hold_seconds:
                    interval = min(interval, .18)
        due = (now - self._last_check_at >= interval if interval is not None
               else self._frame - self._last_inference >= self.interval_frames)
        checked_this_frame = bool(visible and due and fresh_camera_frame)
        if checked_this_frame:
            visible_people = sum(track.visible for track in active_tracks.values())
            self._last_inference = self._frame
            self._last_check_at = now
            checking_at = time.perf_counter()
            try:
                samples = self.inspect(frame)
                full_face_count = len(samples)
                if self.refine_faces:
                    samples = self._refine_person_faces(frame, visible, samples,
                                                        single_person_scene=visible_people == 1)
            except IdentityError:
                for track_id in list(self._states):
                    self._discard_track(track_id, "face_inference_failed", now)
                self._states.clear()
                raise
            with self.timings.measure("face_association"):
                matches, ambiguous = associate_faces(visible, samples,
                    {key: cache.face_box for key, cache in self._states.items()
                     if cache.face_box is not None and cache.face_box_at is not None
                     and 0 <= now-cache.face_box_at <= self.hold_seconds})
                # Candidates cannot earn votes, but their bodies still occupy
                # space. A face inside both bodies cannot clear a crossing.
                candidate_boxes = [t.detection.box for t in active_tracks.values()
                                   if t.visible and t.state == "candidate"]
                for track_id, index in list(matches.items()):
                    if any(contains_face(box, samples[index].box) for box in candidate_boxes):
                        ambiguous.add(track_id)
                        del matches[track_id]
            for track in visible:
                track_id = track.track_id
                cache = self._states[track_id]
                former = cache.temporal.snapshot(now=now)
                face_index = matches.get(track_id)
                detail = {"track_id": track_id, "face_found": face_index is not None or track_id in ambiguous,
                          "face_confidence": None, "face_crop": None, "similarity": None,
                          "threshold": self.threshold, "non_owner_threshold": self.non_owner_threshold,
                          "checked_at": now, "face_quality": "UNCERTAIN",
                          "identity_latency_ms": (time.perf_counter()-checking_at)*1000,
                          "quality_retry": retry_quality,
                          "track_appeared_at": cache.appeared_at, "track_last_seen": cache.last_seen}
                if track_id in ambiguous:
                    detail["outcome"] = "ambiguous_face_association"
                    detail["identity_outcome"] = "UNCERTAIN"
                    detail["face_association_conflict"] = ("multiple_person_tracks" if visible_people > 1
                                                           else "multiple_face_candidates")
                    detail["face_full_frame_count"] = full_face_count
                    detail["face_hypothesis_count"] = len(samples)
                    cache.temporal.observe("association_uncertain", now=now)
                elif face_index is None:
                    detail["outcome"] = "face_not_found"
                    detail["identity_outcome"] = "FACE_NOT_FOUND"
                    detail["face_quality"] = "FACE_NOT_FOUND"
                    cache.temporal.observe("face_not_found", now=now)
                else:
                    face = samples[face_index]
                    detail.update(face_confidence=float(face.confidence), face_crop=list(face.box[2:]),
                                  quality_reason=face.quality_reason, face_quality=face.quality_outcome,
                                  quality_metrics=face.quality_metrics,
                                  face_detection_source=face.quality_metrics.get("detection_source", "full_frame"),
                                  alignment=face.quality_metrics.get("alignment", "unknown"),
                                  negative_evidence_allowed=(face.negative_evidence_allowed
                                      and face.quality_reason is None and face.embedding is not None
                                      and face.quality_outcome == "VALID"))
                    if face.quality_reason or face.embedding is None:
                        outcome = "face_occluded" if face.quality_outcome == "OCCLUDED" else "low_quality_face"
                        similarity = None
                        detail["face_quality"] = "OCCLUDED" if outcome == "face_occluded" else "LOW_QUALITY"
                    else:
                        cache.face_box = face.box
                        cache.face_box_at = now
                        similarities = self._templates @ _normalized(face.embedding)
                        if self.debug_enabled:
                            detail["template_similarities"] = [float(value) for value in similarities]
                        # Require agreement with two stored owner examples; a
                        # single accidental high similarity is not enough.
                        similarity = float(np.clip(np.mean(np.sort(similarities)[-2:]), -1, 1))
                        outcome = ("owner_match" if similarity >= self.threshold else
                                   "strong_non_owner_match" if detail["negative_evidence_allowed"]
                                   and float(np.max(similarities)) <= self.non_owner_threshold else "uncertain_match")
                        if similarity <= self.non_owner_threshold and not face.negative_evidence_allowed:
                            detail["quality_reason"] = "insufficient_quality_for_non_owner_evidence"
                    detail.update(outcome=outcome, similarity=similarity)
                    detail["identity_outcome"] = {
                        "owner_match": "OWNER", "strong_non_owner_match": "NON_OWNER",
                        "uncertain_match": "UNCERTAIN", "low_quality_face": "LOW_QUALITY",
                        "face_occluded": "OCCLUDED"}[outcome]
                    cache.temporal.observe(outcome, similarity=similarity, now=now)
                current = cache.temporal.snapshot(now=now)
                if (current["state"] == "CONFIRMED_NON_OWNER"
                        and former["state"] != "CONFIRMED_NON_OWNER"):
                    prior_epoch = cache.epoch
                    self._next_epoch += 1
                    cache.epoch = self._next_epoch
                    cache.last_owner_at = None
                    cache.continuity = TrackContinuity(track_id, cache.epoch, config=self.continuity_config,
                                                       generation=camera_generation)
                    cache.appeared_at = now
                    LOGGER.info("Identity epoch replaced: track=%d old_epoch=%d epoch=%d "
                                "reason=qualified_non_owner_evidence evidence=%d",
                                track_id, prior_epoch, cache.epoch, current["consecutive_mismatches"])
                cache.diagnostic = detail
                if self.debug_enabled:
                    LOGGER.info("Identity check: %s", detail | cache.temporal.snapshot(now=now)
                                | {"calibration": self._profile_statistics})
        results = []
        for track in tracks:
            cache = self._states.get(track.track_id)
            if cache is not None:
                state = cache.temporal.snapshot(now=now)
                eligible = track.visible and track.state == "confirmed"
                detail = cache.diagnostic
                face_confirmed = (eligible and state["status"] == "owner" and not state["holding"]
                    and detail.get("outcome") == "owner_match" and detail.get("face_quality") == "VALID")
                continuity = None
                if self.continuity_enabled and cache.continuity is not None:
                    continuity = cache.continuity.observe(frame, track.detection.box, now=now,
                        frame_at=now if captured_at is None else captured_at,
                        track_id=track.track_id, identity_epoch=cache.epoch, generation=camera_generation,
                        visible=track.visible, person_confirmed=eligible, face_confirmed=face_confirmed,
                        face_checked_at=state["last_check_at"], face_outcome=detail.get("outcome", "face_not_found"),
                        non_owner_confirmed=state["status"] == "stranger",
                        association_reliable=detail.get("outcome") != "ambiguous_face_association",
                        other_boxes=[other.detection.box for other in tracks
                                     if other.track_id != track.track_id and other.visible
                                     and other.state in {"candidate", "confirmed"}])
                status = state["status"] if eligible else "unknown"
                basis = (CONFIRMED_NON_OWNER if status == "stranger" else
                         OWNER_FACE_CONFIRMED if status == "owner" and face_confirmed else
                         OWNER_TRACK_CONTINUITY if status == "owner" else
                         OWNER_REVERIFICATION_REQUIRED if state["ever_owner_confirmed"] else UNKNOWN_PERSON)
                if continuity is not None:
                    hard_veto = continuity.reason in {
                        "appearance_discontinuity", "body_geometry_discontinuity", "body_motion_discontinuity",
                        "face_person_association_ambiguous", "person_crossing_or_occlusion", "person_observation_gap",
                        "track_epoch_or_camera_changed", "stale_camera_frame", "duplicate_or_reordered_frame",
                        "invalid_camera_frame", "invalid_timestamp", "invalid_track_key", "clock_moved_backwards",
                        "person_observation_unreliable", "other_person_geometry_unknown", "appearance_crop_unavailable"}
                    if hard_veto:
                        # Candidate votes are evidence too: repeated/stale frames
                        # must not contribute three votes followed by one fresh
                        # score that immediately authorizes a new person.
                        # Only an already face-anchored owner has provenance;
                        # a fourth vote on this invalid frame cannot create it.
                        cache.temporal.reset(preserve_owner_provenance=(
                            continuity.state == OWNER_REVERIFICATION_REQUIRED or
                            (cache.suspended and state["ever_owner_confirmed"] and
                             continuity.reason == "person_observation_unreliable")))
                        state = cache.temporal.snapshot(now=now)
                        status = "unknown"
                        basis = OWNER_REVERIFICATION_REQUIRED if state["ever_owner_confirmed"] else UNKNOWN_PERSON
                    elif eligible and continuity.owner_authorized:
                        status, basis = "owner", continuity.state
                    elif eligible and continuity.tracking_retained:
                        status, basis = "owner_tracked", OWNER_TRACK_CONTINUITY
                    elif eligible and status == "owner":
                        # One qualified mismatch retains only the original short
                        # biometric hold; a visible candidate merely suspends.
                        short_hold = continuity.reason == "qualified_mismatch_requires_reverification"
                        if not short_hold:
                            status, basis = "unknown", OWNER_REVERIFICATION_REQUIRED
                # This is the age of a FINAL accepted owner confirmation, not
                # a high face score later rejected by a body/context veto.
                # Cached face results and TRACKED memory do not renew it.
                if (eligible and status == "owner" and basis == OWNER_FACE_CONFIRMED
                        and face_confirmed and type(state.get("last_check_at")) in (float, int)
                        and (continuity is None or continuity.biometric_new)):
                    cache.last_owner_at = state["last_check_at"]
                continuity_detail = continuity.diagnostics() if continuity is not None else {}
                reason = ("identity: person detection awaiting confirmation" if not eligible else
                          "identity: ambiguous face association" if cache.diagnostic.get("outcome") == "ambiguous_face_association" else state["reason"])
                # A generic "quality insufficient" message cannot explain an
                # owner hold expiring in a real session with debug disabled.
                # Reuse the diagnostics allowlist for reason *codes* only;
                # no scores, vectors, paths or arbitrary adapter text go into
                # the normal log. Different rejection causes are meaningful
                # changes, while repeats of the same failure remain bounded.
                safe_cause = safe_identity_detail({
                    "outcome": cache.diagnostic.get("outcome"),
                    "quality_reason": cache.diagnostic.get("quality_reason"),
                })
                face_outcome = safe_cause.get("outcome", "not_checked")
                quality_reason = safe_cause.get("quality_reason", "none")
                conflict = detail.get("face_association_conflict")
                owner_confirmation_age = (max(0., now-cache.last_owner_at)
                                          if cache.last_owner_at is not None else None)
                transition = (state["state"], state["holding"], eligible, face_outcome, quality_reason, basis, conflict)
                if transition != cache.last_logged_state:
                    LOGGER.info("Identity state changed: track=%d epoch=%d state=%s "
                                "person_state=%s visible=%s eligible=%s former_owner=%s reason=%s "
                                "face_outcome=%s quality_reason=%s owner_basis=%s continuity_reason=%s "
                                "face_conflict=%s full_faces=%s hypotheses=%s owner_confirmation_age=%s",
                                track.track_id, cache.epoch, state["state"], track.state,
                                track.visible, eligible, state["ever_owner_confirmed"], reason,
                                face_outcome, quality_reason, basis,
                                continuity.reason if continuity is not None else "disabled",
                                conflict, detail.get("face_full_frame_count"), detail.get("face_hypothesis_count"),
                                round(owner_confirmation_age, 3) if owner_confirmation_age is not None else None)
                    cache.last_logged_state = transition
                diagnostic = (cache.diagnostic | state | {"threshold": self.threshold,
                              "non_owner_threshold": self.non_owner_threshold,
                              "calibration": self._profile_statistics,
                              "identity_epoch": cache.epoch, "owner_basis": basis,
                              "person_state": track.state, "person_visible": track.visible,
                              "track_last_seen": cache.last_seen,
                              "last_owner_confirmation_age": owner_confirmation_age,
                              **continuity_detail}) if self.debug_enabled else {}
                detail = cache.diagnostic
                evidence = {
                    "outcome": detail.get("outcome"),
                    "face_quality": detail.get("face_quality", "UNCERTAIN"),
                    "face_association_conflict": conflict,
                    "quality_reason": safe_cause.get("quality_reason"),
                    "uncertainty_reason": (continuity.reason if continuity is not None and
                        not continuity.owner_authorized else safe_cause.get("quality_reason")
                        or detail.get("outcome")),
                    "face_confidence": detail.get("face_confidence"),
                    "face_detection_source": detail.get("face_detection_source"),
                    "negative_evidence_allowed": eligible and bool(detail.get("negative_evidence_allowed", False)),
                    "similarity": detail.get("similarity"),
                    "similarity_median": state["similarity_median"],
                    "threshold": self.threshold,
                    "non_owner_threshold": self.non_owner_threshold,
                    "owner_votes": state["owner_matches"],
                    "owner_window_started_at": state["owner_window_started_at"],
                    # The policy runs later in the same frame, after SFace.
                    # A cached positive must never backdate a new solo window.
                    "first_solo_vote_at": (now if checked_this_frame and visible_people == 1
                        and eligible and detail.get("outcome") == "owner_match"
                        and state["owner_matches"] == 1 and state["last_check_at"] == now else None),
                    "candidate_until": state["candidate_until"],
                    "non_owner_votes": state["mismatch_count"],
                    "consecutive_mismatches": state["consecutive_mismatches"],
                    "valid_samples": state["valid_samples"],
                    "checked_at": state["last_check_at"],
                    "last_valid_identity_age": state["last_valid_identity_age"],
                    "last_owner_confirmation_age": owner_confirmation_age,
                    "holding": state["holding"],
                    "hold_remaining": state["hold_remaining"],
                    "identity_state": state["identity_state"] if eligible else "IDENTITY_UNCERTAIN",
                    "identity_epoch": cache.epoch,
                    "identity_checks": state["identity_checks"],
                    "person_confirmed": eligible,
                    "owner_basis": basis,
                    **continuity_detail,
                }
                results.append(IdentityResult(
                    track.track_id, status, state["similarity_median"], reason, diagnostic,
                    identity_state=state["identity_state"] if eligible else "IDENTITY_UNCERTAIN", identity_checks=state["identity_checks"],
                    track_appeared_at=cache.appeared_at, checked_at=state["last_check_at"],
                    ever_owner_confirmed=state["ever_owner_confirmed"], identity_epoch=cache.epoch,
                    evidence=evidence, owner_basis=basis))
            else:
                reason = "identity: track not visible" if not track.visible else "identity: waiting for fresh face"
                results.append(IdentityResult(track.track_id, "unknown", None, reason))
        return results
