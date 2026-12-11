"""Небольшие виджеты без вычислений компьютерного зрения."""

from collections import deque
import time
from ..performance import percentile

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout


class VideoView(QLabel):
    """Хранит один кадр; copy() отделяет изображение от памяти worker."""

    first_frame_painted = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("videoPlaceholder")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 220)
        self.setStyleSheet("background: #102036; border-radius: 12px; color: #abbcd1;")
        self._image = None
        self.reset_metrics()
        self.clear_frame()

    def reset_metrics(self):
        self._render_times = deque(maxlen=120)
        self._render_costs = deque(maxlen=120)
        self._rendered_frames = 0
        self._first_render = None
        self._last_render = None
        self._new_frame = False
        self._prepared_frames = 0
        self._preparation_seconds = 0.

    def metrics(self):
        now = time.perf_counter()
        span = now - self._render_times[0] if self._render_times else 0
        total_span = (self._last_render or now) - (self._first_render or now)
        return {
            "gui_render_fps": (len(self._render_times) - 1) / span if span > 0 else 0.0,
            "average_gui_render_fps": (self._rendered_frames - 1) / total_span if total_span > 0 else 0.0,
            "rendered_frames": self._rendered_frames,
            "prepared_frames": self._prepared_frames,
            "total_preview_preparation_ms": self._preparation_seconds * 1000,
            "mean_render_ms": sum(self._render_costs) / len(self._render_costs) * 1000 if self._render_costs else 0.0,
            "p50_render_ms": percentile(self._render_costs, .5) * 1000,
            "p95_render_ms": percentile(self._render_costs, .95) * 1000,
        }

    def clear_frame(self, message="Камера выключена\nНажмите «Начать мониторинг»"):
        self._image = None
        self._new_frame = False
        self.clear()
        self.setText(message)

    def set_frame(self, frame):
        if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3:
            return
        started = time.perf_counter()
        # Crops may be non-contiguous; QImage requires a contiguous buffer.
        if not frame.flags.c_contiguous:
            frame = frame.copy()
        height, width = frame.shape[:2]
        self._image = QImage(frame.data, width, height, frame.strides[0],
                             QImage.Format.Format_BGR888).copy()
        self._render()
        self._new_frame = True
        elapsed = time.perf_counter() - started
        self._render_costs.append(elapsed)
        self._prepared_frames += 1
        self._preparation_seconds += elapsed

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._new_frame and self._image is not None:
            now = time.perf_counter()
            self._new_frame = False
            self._render_times.append(now)
            self._first_render = self._first_render or now
            self._last_render = now
            self._rendered_frames += 1
            if self._rendered_frames == 1:
                self.first_frame_painted.emit()

    def _render(self):
        if self._image is not None:
            self.setPixmap(QPixmap.fromImage(self._image).scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._render()


def metric_card(title, value="—"):
    card = QFrame()
    card.setObjectName("card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(17, 14, 17, 14)
    label = QLabel(title)
    label.setObjectName("subheading")
    number = QLabel(value)
    number.setObjectName("metric")
    layout.addWidget(label)
    layout.addWidget(number)
    return card, number

