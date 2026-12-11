"""Общий интерфейс детектора людей и резервная реализация на OpenCV HOG."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

import cv2
import numpy as np


class DetectorError(RuntimeError):
    """Не удалось загрузить модель или выполнить обнаружение людей."""


def validate_frame(frame: np.ndarray) -> None:
    """Проверить общий для всех детекторов формат входного кадра."""
    if (
        not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
    ):
        raise ValueError("Детектор ожидает непустой BGR-кадр с типом uint8")


@dataclass(frozen=True, slots=True)
class Detection:
    """Рамка (x, y, width, height) в исходном кадре и оценка модели.

    score у YOLO — confidence от 0 до 1; у HOG — оценка SVM,
    которая может быть больше 1 и не является вероятностью.
    """

    box: tuple[int, int, int, int]
    score: float
    label: str = "person"


class PersonDetector(Protocol):
    """Interface to be implemented by HOG, YOLO, or another backend."""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Найти людей в BGR uint8 кадре, не изменяя входной массив.

        Рамки возвращаются в пикселях исходного кадра; результат содержит
        только людей, независимо от используемой модели.
        """
        ...


class HOGPersonDetector:
    """Detect pedestrians with OpenCV's pre-trained default HOG descriptor."""

    def __init__(self, score_threshold: float = 0.5) -> None:
        if not math.isfinite(score_threshold):
            raise ValueError("Порог HOG должен быть конечным числом")
        self.score_threshold = score_threshold
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Запустить HOG; оценка относится к людям преимущественно в полный рост."""
        validate_frame(frame)
        # Стандартное окно HOG имеет размер 64 × 128. Меньший кадр нельзя
        # безопасно передать нативному детектору OpenCV.
        if frame.shape[1] < 64 or frame.shape[0] < 128:
            return []
        boxes, weights = self._hog.detectMultiScale(
            frame,
            hitThreshold=self.score_threshold,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.05,
        )
        detections: list[Detection] = []
        for box, weight in zip(boxes, np.asarray(weights).reshape(-1)):
            score = float(weight)
            if score >= self.score_threshold:
                detections.append(
                    Detection(tuple(int(value) for value in box), score)
                )
        return detections
