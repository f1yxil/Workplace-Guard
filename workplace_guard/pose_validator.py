"""Подтверждение сомнительного person через COCO keypoints в его области кадра.

Это дополнительный вероятностный фильтр, а не распознавание личности. Проверки
не требуют ног или полного роста и работают с головой/верхней частью тела.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import logging
import math
from pathlib import Path

import numpy as np

from .detection import Detection, DetectorError, validate_frame
from .device import predict_with_device_fallback
from .paths import DEFAULT_POSE_MODEL
from . import yolo_detector
from .performance import Timings

LOGGER = logging.getLogger(__name__)



@dataclass(frozen=True, slots=True)
class PoseDecision:
    accepted: bool
    reason: str


def _spread(points: np.ndarray) -> bool:
    """Отбросить совпавшие точки и вырожденную линию, не фильтруя размер bbox."""
    distances = [float(np.linalg.norm(a - b)) for a, b in combinations(points, 2)]
    if not distances or min(distances) < 2 or max(distances) / min(distances) > 12:
        return False
    largest_area = max(
        abs(float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])))
        for a, b, c in combinations(points, 3)
    )
    return largest_area > 0.025 * max(distances) ** 2


def _anatomy(points: np.ndarray, valid: np.ndarray) -> PoseDecision:
    """COCO17: лицо; плечи с головой; либо связанная цепочка тела и конечностей."""
    head = [i for i in range(5) if valid[i]]
    if valid[0]:
        for pair in combinations([i for i in head if i != 0], 2):
            if _spread(points[[0, *pair]]):
                return PoseDecision(True, "pose: face keypoints")
    if valid[5] and valid[6]:
        shoulders = points[[5, 6]]
        shoulder_width = float(np.linalg.norm(shoulders[0] - shoulders[1]))
        midpoint = shoulders.mean(axis=0)
        for i in head:
            distance = float(np.linalg.norm(points[i] - midpoint))
            if (
                shoulder_width >= 2
                and 0.12 * shoulder_width <= distance <= 2.5 * shoulder_width
                and points[i, 1] <= midpoint[1] + 0.25 * shoulder_width
                and _spread(points[[5, 6, i]])
            ):
                return PoseDecision(True, "pose: head and shoulders")
        for hip in (11, 12):
            for limb in (7, 8, 9, 10, 13, 14):
                if valid[hip] and valid[limb] and _spread(points[[5, 6, hip, limb]]):
                    return PoseDecision(True, "pose: torso and limb")
    for side in ((5, 7, 9, 11), (6, 8, 10, 12)):
        if valid[list(side)].all() and _spread(points[list(side)]):
            return PoseDecision(True, "pose: arm and torso")
    return PoseDecision(False, "pose: insufficient coherent keypoints")


class PoseValidator:
    """Ленивая YOLO11n-pose: CPU и маленький crop только при запросе tracker."""

    def __init__(
        self, model_path: str = DEFAULT_POSE_MODEL, imgsz: int = 256,
        device: str = "cpu", keypoint_confidence: float = 0.4, *, allow_mps_fallback: bool = True,
    ) -> None:
        if imgsz <= 0 or imgsz % 32:
            raise ValueError("Размер входа pose должен быть положительным и кратным 32")
        if not math.isfinite(keypoint_confidence) or not 0 < keypoint_confidence <= 1:
            raise ValueError("Confidence keypoints должен быть в интервале (0, 1]")
        if not device.strip():
            raise ValueError("Устройство pose не должно быть пустым")
        self.model_path = Path(model_path).expanduser()
        if self.model_path.suffix.lower() != ".pt":
            raise ValueError("Укажите pose-модель в формате .pt")
        self.imgsz = imgsz
        self.device = device
        self.requested_device = device
        self.allow_mps_fallback = allow_mps_fallback
        self.keypoint_confidence = keypoint_confidence
        self._model = None
        self.timings = Timings()

    def validate(self, frame: np.ndarray, detection: Detection) -> PoseDecision:
        validate_frame(frame)
        x, y, width, height = detection.box
        if width <= 0 or height <= 0:
            return PoseDecision(False, "pose: empty candidate")
        frame_height, frame_width = frame.shape[:2]
        left, top = max(0, x), max(0, y)
        right, bottom = min(frame_width, x + width), min(frame_height, y + height)
        if right <= left or bottom <= top:
            return PoseDecision(False, "pose: candidate outside frame")
        # Немного контекста; точки из padding не подтверждают исходный bbox.
        pad_x, pad_y = math.ceil(width * 0.05), math.ceil(height * 0.05)
        crop_x, crop_y = max(0, left - pad_x), max(0, top - pad_y)
        crop = frame[crop_y:min(frame_height, bottom + pad_y),
                     crop_x:min(frame_width, right + pad_x)]
        if self._model is None:
            with self.timings.measure("pose_load"):
                self._model = yolo_detector._load_model(self.model_path)
            if self._model.task != "pose":
                self._model = None
                raise DetectorError("Для проверки анатомии нужна pose-модель, например yolo11n-pose.pt")
            LOGGER.info("Pose: загружена %s; устройство %s; imgsz=%d; keypoint confidence=%.2f",
                        self.model_path, self.device, self.imgsz, self.keypoint_confidence)
        try:
            with self.timings.measure("pose"):
                results = predict_with_device_fallback(self,
                    source=crop, classes=[0], conf=0.25, imgsz=self.imgsz,
                    verbose=False, save=False, save_txt=False, show=False,
                )
            return self._evaluate(results, (left, top, right, bottom), crop_x, crop_y)
        except DetectorError:
            raise
        except Exception as error:
            raise DetectorError(f"Ошибка проверки pose: {error}") from error

    def _evaluate(self, results, candidate, crop_x, crop_y) -> PoseDecision:
        left, top, right, bottom = candidate
        candidate_area = (right - left) * (bottom - top)
        reason = "pose: no keypoints"
        for result in results:
            if result.boxes is None or result.keypoints is None:
                continue
            boxes = result.boxes.cpu().numpy()
            keypoints = result.keypoints.cpu().numpy()
            if keypoints.conf is None:
                continue
            for box, class_id, points, confidence in zip(
                boxes.xyxy, boxes.cls, keypoints.xy, keypoints.conf,
            ):
                if class_id != 0 or points.shape != (17, 2) or confidence.shape != (17,):
                    continue
                if not np.isfinite(box).all():
                    continue
                px1, py1, px2, py2 = np.asarray(box) + (crop_x, crop_y, crop_x, crop_y)
                pose_area = max(0, px2 - px1) * max(0, py2 - py1)
                intersection = max(0, min(right, px2) - max(left, px1)) * max(
                    0, min(bottom, py2) - max(top, py1),
                )
                union = candidate_area + pose_area - intersection
                # Сопоставление двух обнаружений, а не фильтр формы/размера человека.
                if not pose_area or not union or intersection / union < 0.3 or intersection / pose_area < 0.75:
                    reason = "pose: another object / box mismatch"
                    continue
                points = np.asarray(points, dtype=float) + (crop_x, crop_y)
                valid = (
                    np.isfinite(points).all(axis=1) & np.isfinite(confidence)
                    & (confidence >= self.keypoint_confidence)
                    & (points[:, 0] >= left) & (points[:, 0] <= right)
                    & (points[:, 1] >= top) & (points[:, 1] <= bottom)
                )
                decision = _anatomy(points, valid)
                if decision.accepted:
                    return decision
                reason = decision.reason
        return PoseDecision(False, reason)
