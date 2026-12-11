"""Адаптер Ultralytics YOLO: BGR-кадр → только person → общий Detection.

Тяжёлые зависимости импортируются при создании детектора. Импорт пакета
в дочернем процессе камеры не загружает PyTorch и не скачивает веса.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

import numpy as np

from .detection import Detection, DetectorError, validate_frame
from .device import predict_with_device_fallback
from .paths import DEFAULT_PERSON_MODEL as DEFAULT_MODEL, is_frozen, resolve_model_path, user_data_dir
from .performance import Timings

LOGGER = logging.getLogger(__name__)


def _load_model(model_path: Path):
    """Source may download weights; a distributed application must be self-contained."""
    model_path = resolve_model_path(model_path)
    if is_frozen() and not model_path.is_file():
        raise DetectorError(
            f"В сборке отсутствуют веса: {model_path}. Переустановите Workplace Guard "
            "из полного Setup или укажите существующий локальный .pt."
        )
    config_dir = user_data_dir() / "ultralytics"
    config_dir = Path(os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir)))
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    if is_frozen():
        os.environ["YOLO_OFFLINE"] = "True"
    try:
        # В некоторых версиях Ultralytics проверяет существование родителя
        # до mkdir и иначе сохраняет настройки в рабочую папку.
        config_dir.mkdir(parents=True, exist_ok=True)
        from ultralytics import YOLO, settings

        settings.update({"sync": False})
        return YOLO(str(model_path))
    except ImportError as error:
        raise DetectorError(
            "Не установлены зависимости YOLO. Выполните python -m pip install "
            "-r requirements.txt или выберите --detector hog."
        ) from error
    except Exception as error:
        if is_frozen():
            raise DetectorError(
                f"Не удалось загрузить встроенную модель {model_path}: {error}. "
                "Переустановите полную сборку Workplace Guard."
            ) from error
        raise DetectorError(
            f"Не удалось загрузить YOLO из {model_path}: {error}. "
            "Для первой загрузки весов нужен интернет; можно указать локальный "
            ".pt через --model или запустить --detector hog."
        ) from error


class YOLOPersonDetector:
    """Лёгкая YOLO11n на CPU по умолчанию; совместим с PersonDetector."""

    def __init__(
        self, model_path: str = DEFAULT_MODEL, confidence_threshold: float = 0.3,
        imgsz: int = 320, device: str = "cpu", *, allow_mps_fallback: bool = True,
    ) -> None:
        if not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
            raise ValueError("Confidence YOLO должен быть от 0 до 1")
        if imgsz <= 0 or imgsz % 32:
            raise ValueError("Размер входа YOLO должен быть положительным и кратным 32")
        if not device.strip():
            raise ValueError("Устройство YOLO не должно быть пустым; используйте cpu")
        model_file = Path(model_path).expanduser()
        if model_file.suffix.lower() != ".pt":
            raise ValueError("Укажите предобученную модель обнаружения в формате .pt")
        self.confidence_threshold = confidence_threshold
        self.imgsz = imgsz
        self.device = device
        self.requested_device = device
        self.allow_mps_fallback = allow_mps_fallback
        LOGGER.info("YOLO: загрузка %s; устройство %s; imgsz=%d; confidence=%.2f",
                    model_file, device, imgsz, confidence_threshold)
        if not resolve_model_path(model_file).is_file() and not is_frozen():
            LOGGER.info("YOLO: локальных весов нет; первая загрузка требует интернета")
        self._model = _load_model(model_file)
        if self._model.task != "detect":
            raise DetectorError("Нужна YOLO-модель обнаружения объектов, например yolo11n.pt")
        names = self._model.names
        items = names.items() if isinstance(names, dict) else enumerate(names)
        self._person_class_id = next((int(i) for i, name in items if name == "person"), None)
        if self._person_class_id is None:
            raise DetectorError("В выбранной модели YOLO отсутствует класс person")
        LOGGER.info("YOLO готова: обрабатывается только person (класс %d)", self._person_class_id)
        self._warmed = False
        self.last_diagnostics: dict = {}
        self.timings = Timings()

    def warmup(self):
        """Initialize lazy inference off the GUI thread, without any identity.

        No detection from this artificial image enters tracking/security. The
        cached detector keeps its prepared predictor across Start/Stop cycles.
        """
        if not self._warmed:
            self.detect(np.zeros((360, 640, 3), dtype=np.uint8))
            self._warmed = True

    def detect(self, frame: np.ndarray) -> list[Detection]:
        validate_frame(frame)
        try:
            # Ultralytics принимает BGR numpy и возвращает xyxy исходного кадра.
            results = predict_with_device_fallback(self,
                source=frame, classes=[self._person_class_id],
                conf=self.confidence_threshold, imgsz=self.imgsz,
                verbose=False, save=False, save_txt=False, show=False,
            )
        except Exception as error:
            raise DetectorError(
                f"Ошибка обнаружения YOLO: {error}. "
                "Для обычного ПК используйте --device cpu."
            ) from error
        detections = []
        diagnostic_rows = []
        raw_count = 0
        height, width = frame.shape[:2]
        for result in results:
            speed = getattr(result, "speed", None)
            if isinstance(speed, dict):
                for stage in ("preprocess", "inference", "postprocess"):
                    milliseconds = speed.get(stage)
                    if type(milliseconds) in (int, float) and 0 <= milliseconds < float("inf"):
                        self.timings.record("yolo_" + stage, milliseconds / 1000.)
            if result.boxes is None:
                continue
            boxes = result.boxes.cpu().numpy()
            for xyxy, score, class_id in zip(boxes.xyxy, boxes.conf, boxes.cls):
                raw_count += 1
                row = {"confidence": float(score) if math.isfinite(float(score)) else None,
                       "class_id": int(class_id) if math.isfinite(float(class_id)) else None,
                       "accepted": False, "reason": "other_class_or_confidence"}
                if len(diagnostic_rows) < 128:
                    diagnostic_rows.append(row)
                # Дополнительная проверка сохраняет контракт при замене весов.
                if class_id != self._person_class_id or not self.confidence_threshold <= score <= 1:
                    continue
                if not np.isfinite(xyxy).all():
                    row["reason"] = "invalid_coordinates"
                    continue
                x1, y1, x2, y2 = xyxy
                left = max(0, min(width, math.floor(x1)))
                top = max(0, min(height, math.floor(y1)))
                right = max(0, min(width, math.ceil(x2)))
                bottom = max(0, min(height, math.ceil(y2)))
                if right > left and bottom > top:
                    detections.append(Detection((left, top, right - left, bottom - top), float(score)))
                    row.update(accepted=True, reason="person_accepted",
                               box=[left, top, right-left, bottom-top])
                else:
                    row["reason"] = "empty_box"
        self.last_diagnostics = {
            # Ultralytics already applies its confidence/NMS stage. These are
            # returned boxes, never a claim to expose pre-NMS network logits.
            "stage": "ultralytics_post_nms_confidence_filtered",
            "confidence_threshold": self.confidence_threshold,
            "returned_detections": raw_count,
            "accepted_detections": len(detections),
            "detections": diagnostic_rows,
        }
        return detections
