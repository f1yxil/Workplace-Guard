"""PySide6 desktop application for Workplace Guard.

The window only presents data. Camera access and inference live in
``VisionWorker`` so a slow CPU model never blocks the Qt event loop.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QAction, QSessionManager
from PySide6.QtWidgets import (
    QApplication, QDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QFrame, QSystemTrayIcon, QMenu, QVBoxLayout, QWidget,
)

from ..events import EventStore, SnapshotStore
from ..owner_profile import OwnerProfile
from ..logging_setup import configure_logging
from ..settings import SettingsStore
from ..version import __version__
from ..paths import user_data_dir
from ..session import SessionGuard
from ..notifications import NotificationPolicy
from .. import startup
from .tasks import tasks_running
from .dialogs import (
    EnrollmentDialog, JournalDialog, SettingsDialog, SetupDialog,
    _WorkerSignals, _terminal_metrics,
)
from .theme import STYLE, app_icon
from .widgets import VideoView, metric_card

LOGGER = logging.getLogger(__name__)

STATE_TEXT = {
    "SAFE": ("SAFE", "Обнаружен только владелец", "#66dfac"),
    "OWNER_TRACKED": ("OWNER_TRACKED", "Ранее подтверждённый владелец сопровождается; нужна проверка лица", "#8dd5ef"),
    "WARNING": ("WARNING", "Рядом с владельцем обнаружен ещё один человек", "#ffd080"),
    "ALERT": ("ALERT", "Обнаружен неизвестный человек", "#ff8b9c"),
    "NO_PERSON": ("NO_PERSON", "Людей в кадре нет", "#b5c4d8"),
    "UNKNOWN": ("UNKNOWN", "Недостаточно данных для решения", "#b5c4d8"),
    "OFFLINE": ("OFFLINE", "Мониторинг выключен", "#b5c4d8"),
    "STOPPING": ("Остановка…", "Останавливаю мониторинг…", "#b5c4d8"),
}

OWNER_BASIS_TEXT = {
    "OWNER_FACE_CONFIRMED": ("Владелец подтверждён", "Личность недавно подтверждена по качественному изображению лица."),
    "OWNER_TRACK_CONTINUITY": ("Владелец отслеживается", "Сохраняется только непрерывность ранее подтверждённого человека. Это не новое распознавание лица; требуется периодическая повторная проверка."),
    "OWNER_REVERIFICATION_REQUIRED": ("Нужна повторная проверка", "Надёжного подтверждения больше нет. Посмотрите в камеру; прежний статус владельца не даёт бесконечного доверия."),
    "UNKNOWN_PERSON": ("Личность не определена", "Недостаточно качественных данных для подтверждения личности."),
    "CONFIRMED_NON_OWNER": ("Посторонний подтверждён", "Получены повторные качественные данные, подтверждающие несовпадение с владельцем."),
}


def _button(text, callback, *, primary=False):
    button = QPushButton(text)
    button.setObjectName("primary" if primary else "")
    button.clicked.connect(callback)
    return button


class MainWindow(QMainWindow):
    """Главное окно и жизненный цикл единственного camera worker."""

    exit_ready = Signal()

    def __init__(self, settings: dict, store: SettingsStore, profile: OwnerProfile,
                 events: EventStore, snapshots: SnapshotStore, parent=None,
                 worker_factory=None, *, model_cache=None):
        startup.mark("main_window_creation_started")
        super().__init__(parent)
        self._startup_painted = False
        self._startup_actions_scheduled = False
        self._prefetch_metadata_after_paint = False
        self.settings = dict(settings)
        self.store, self.profile, self.events, self.snapshots = store, profile, events, snapshots
        self.worker_factory = worker_factory
        self.worker = None
        self._closing = False
        self._exit_complete = False
        self._shutdown_failed = False
        self._tray_hint_shown = False
        self._monitor_start_queued = False
        self._monitor_start_epoch = 0
        self._monitor_requested_at = None
        self._owner_requested_at = None
        self._stopping = False
        self._pending_action = None
        self._pending_action_epoch = 0
        self._enrollment_dialog = None
        self._camera_session = None
        self._idle_session_closing = False
        self._idle_close_message = None
        self._resume_monitor_after_enrollment = False
        self._worker_failure = None
        self._worker_fatal = False
        self._worker_signals = None
        self._model_cache = model_cache if model_cache is not None else {}
        self._metrics = {}
        self._camera_generation = 0
        self._camera_available = None
        self._camera_initializing = True
        self._analysis_ready = False
        self._notifications = NotificationPolicy()
        self._protection_warning = None
        self._protection_paused = False
        self._protection_generation = None
        self._lock_identity_basis = None
        self._configure_protection()
        self._demo = None
        self.setWindowTitle(f"Workplace Guard {__version__}")
        if self.windowIcon().isNull():
            self.setWindowIcon(app_icon())
        self.resize(1160, 760)
        self._build_ui()
        if events is None:
            self.journal_button.setEnabled(False)
            self.journal_button.setToolTip("Журнал недоступен. Проверьте права записи в каталог данных и свободное место.")
        self._build_tray()
        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.timeout.connect(self._poll_worker)
        self._set_state("OFFLINE", "Мониторинг выключен")
        startup.mark("main_window_created")
        self._metrics["startup_profile"] = startup.snapshot()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self._startup_painted:
            self._startup_painted = True
            startup.mark("main_window_first_paint")
            app = QApplication.instance()
            gui_at = app.property("workplace_guard_gui_started") if app is not None else None
            if type(gui_at) in (int, float):
                self._gui_ready_seconds = max(0., time.monotonic() - gui_at)
                self._metrics["gui_startup_seconds"] = self._gui_ready_seconds
            self._metrics["startup_profile"] = startup.snapshot()
            LOGGER.info("Startup first Qt main-window paint: %s", self._metrics["startup_profile"])
            # A zero-delay timer queued before show() can run metadata process
            # startup (or monitoring) before Qt has painted the window. Defer
            # all optional background work until this first genuine paint.
            if not self._startup_actions_scheduled:
                self._startup_actions_scheduled = True
                QTimer.singleShot(0, self._after_first_paint)

    def _after_first_paint(self):
        if self._closing:
            return
        self._show_tray()
        if self._demo is None:
            if self._prefetch_metadata_after_paint:
                from ..camera_devices import prefetch_camera_devices
                prefetch_camera_devices()
            if self.settings.get("monitor_on_start"):
                self.start_monitoring()

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(220)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(18, 26, 18, 18)
        brand = QLabel("Workplace Guard")
        brand.setObjectName("brand")
        side.addWidget(brand)
        subtitle = QLabel("Локальная защита рабочего места")
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color:#9fb4cf; margin-bottom:18px;")
        side.addWidget(subtitle)
        self.start_button = _button("▶  Начать мониторинг", self.start_monitoring, primary=True)
        side.addWidget(self.start_button)
        self.stop_button = _button("■  Остановить", self.stop_monitoring)
        self.stop_button.setEnabled(False)
        side.addWidget(self.stop_button)
        self.retry_camera_button = _button("Повторить подключение", self.retry_camera)
        self.retry_camera_button.setVisible(False)
        side.addWidget(self.retry_camera_button)
        side.addWidget(_button("Диагностика", self.open_diagnostics))
        side.addSpacing(18)
        self.owner_button = _button("Регистрация владельца", self.register_owner)
        self.settings_button = _button("Настройки", self.open_settings)
        self.journal_button = _button("Журнал событий", self.open_journal)
        for button in (self.owner_button, self.settings_button, self.journal_button):
            button.setObjectName("nav")
            side.addWidget(button)
        side.addStretch()
        side.addWidget(_button("Полностью выйти", self._quit_from_tray))
        privacy = QLabel("Обработка и данные остаются на этом компьютере.")
        privacy.setWordWrap(True)
        privacy.setStyleSheet("color:#9fb4cf; font-size:11px;")
        side.addWidget(privacy)
        outer.addWidget(sidebar)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(28, 25, 28, 22)
        heading = QHBoxLayout()
        title = QLabel("Мониторинг рабочего места")
        title.setObjectName("heading")
        heading.addWidget(title)
        heading.addStretch()
        self.system_label = QLabel("Мониторинг выключен")
        self.system_label.setStyleSheet("font-weight:600; color:#b5c4d8;")
        heading.addWidget(self.system_label)
        layout.addLayout(heading)
        from .protection import protection_label
        self.protection_indicator = QLabel(protection_label(self.settings))
        self.protection_indicator.setObjectName("subheading")
        layout.addWidget(self.protection_indicator)
        self.state_card = QFrame()
        self.state_card.setObjectName("card")
        state_layout = QVBoxLayout(self.state_card)
        state_layout.setContentsMargins(19, 15, 19, 15)
        state_header = QHBoxLayout()
        self.state_value = QLabel("OFFLINE")
        self.state_value.setStyleSheet("font-size:24px; font-weight:700; color:#b5c4d8;")
        state_header.addWidget(self.state_value)
        state_header.addStretch()
        self.state_reason = QLabel("Мониторинг выключен")
        self.state_reason.setObjectName("subheading")
        state_header.addWidget(self.state_reason)
        state_layout.addLayout(state_header)
        layout.addWidget(self.state_card)
        body = QHBoxLayout()
        self.video = VideoView()
        self.video.first_frame_painted.connect(self._record_preview_paint)
        self.video.setMinimumSize(680, 430)
        body.addWidget(self.video, 3)
        metrics = QVBoxLayout()
        self.people_card, self.people_value = metric_card("Людей", "0")
        self.fps_card, self.fps_value = metric_card("FPS камеры / обработки", "— / —")
        self.fps_value.setToolTip("Частота захвата камеры / частота завершённых проверок изображения")
        self.camera_card, self.camera_value = metric_card("Камера", "Выключена")
        self.owner_card, self.owner_value = metric_card("Владелец", "Не определён")
        for card in (self.people_card, self.fps_card, self.camera_card, self.owner_card):
            metrics.addWidget(card)
        metrics.addStretch()
        body.addLayout(metrics, 1)
        layout.addLayout(body, 1)
        self.status_bar = QLabel("Нажмите «Начать мониторинг», чтобы включить защиту.")
        self.status_bar.setObjectName("subheading")
        self.status_bar.setWordWrap(True)
        layout.addWidget(self.status_bar)
        outer.addWidget(content, 1)

    def _build_tray(self):
        self.tray = QSystemTrayIcon(self.windowIcon(), self)
        menu = QMenu(self)
        open_action = QAction("Открыть", self)
        open_action.triggered.connect(self._show_from_tray)
        status_action = QAction("Статус: OFFLINE", self)
        status_action.setEnabled(False)
        toggle_action = QAction("Начать мониторинг", self)
        toggle_action.triggered.connect(self._toggle_monitoring)
        exit_action = QAction("Полностью выйти", self)
        exit_action.triggered.connect(self._quit_from_tray)
        menu.addAction(open_action)
        menu.addAction(status_action)
        menu.addAction(toggle_action)
        settings_action = QAction("Настройки", self)
        settings_action.triggered.connect(self.open_settings)
        menu.addAction(settings_action)
        menu.addSeparator()
        menu.addAction(exit_action)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(lambda reason: self._show_from_tray() if reason == QSystemTrayIcon.ActivationReason.DoubleClick else None)
        self._tray_status = status_action
        self._tray_toggle = toggle_action
        self._show_tray()

    def _show_tray(self):
        # Keep registration requested even while Explorer is restarting.
        if not self.tray.isVisible():
            with startup.measure("system_tray_registration"):
                self.tray.show()
        return self.tray.isVisible() and QSystemTrayIcon.isSystemTrayAvailable()

    def _show_from_tray(self):
        if self._closing:
            return
        if self.isMinimized():
            self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()
        LOGGER.info("Main window restored from tray; monitoring=%s", self.worker is not None)

    def _toggle_monitoring(self):
        active = self._demo.timer.isActive() if self._demo is not None else self.worker and self.worker.isRunning()
        active = active or self._monitor_start_queued or bool(getattr(self, "_camera_permission_request", None))
        self.stop_monitoring(reason="tray_stop") if active else self.start_monitoring()

    def _quit_from_tray(self):
        self._closing = True
        from .permissions import cancel_camera_permission
        cancel_camera_permission(self)
        self._reset_protection()
        self.close()

    def _commit_session_shutdown(self, manager):
        # Windows logout/shutdown is an explicit exit, even when closing the
        # window normally hides it. Request teardown immediately; the OS
        # remains in control of the time allowed to finish it.
        manager.setRestartHint(QSessionManager.RestartHint.RestartNever)
        LOGGER.info("GUI shutdown requested by the operating system")
        self._quit_from_tray()

    def _set_state(self, state, reason=None):
        title, default_reason, color = STATE_TEXT.get(state, STATE_TEXT["UNKNOWN"])
        self.state_value.setText(title)
        self.state_value.setStyleSheet(f"font-size:24px; font-weight:700; color:{color};")
        self.state_reason.setText(reason or default_reason)
        self._refresh_system_label()
        if hasattr(self, "_tray_status"):
            self._tray_status.setText(f"Статус: {title}")

    def _refresh_system_label(self):
        """Describe monitoring readiness independently of active protection mode."""
        if self._worker_fatal:
            text = "Мониторинг недоступен"
        elif self._stopping:
            text = "Остановка мониторинга…"
        elif self.state_value.text() == "OFFLINE":
            text = "Мониторинг выключен"
        elif self._demo is not None:
            text = "Демонстрация активна"
        elif self._camera_initializing and self._metrics.get("camera_connection_state") == "waiting_access":
            text = "Ожидание доступа к камере…"
        elif self._camera_available is False and not self._camera_initializing:
            text = "Мониторинг недоступен"
        elif self._camera_available is not True:
            text = "Подготовка камеры…"
        elif not self._analysis_ready:
            text = "Подготовка анализа…"
        else:
            text = "Мониторинг активен"
        self.system_label.setText(text)
        camera = "Камера используется" if self._camera_available is True else f"Камера: {self.camera_value.text()}"
        tooltip = f"Workplace Guard — {text}\n{camera}"
        if self.tray.toolTip() != tooltip:
            self.tray.setToolTip(tooltip)

    def _ensure_worker_class(self):
        if self.worker_factory is None:
            with startup.measure("monitor_worker_module_import"):
                from ..worker import VisionWorker
            self.worker_factory = VisionWorker

    def _bind_camera_session(self, worker):
        # The factory may be a lightweight test/developer worker without
        # session support. It retains the existing stop/start contract.
        if callable(getattr(worker, "retain_camera_for_handoff", None)):
            if self._camera_session is None:
                from ..camera_session import CameraSession
                self._camera_session = CameraSession()
            worker.camera_session = self._camera_session

    def _close_idle_camera_session(self, reason, *, message=None):
        session = self._camera_session
        if session is None:
            return False
        if session.is_closed():
            self._record_camera_session_close_error(session)
            return False
        session.request_close(reason=reason)
        if not self._idle_session_closing:
            self._idle_session_closing = True
            self._idle_close_message = message
            self.start_button.setEnabled(False)
            self.owner_button.setEnabled(False)
            self.camera_value.setText("Отключение…")
            QTimer.singleShot(0, self._idle_camera_session_closed)
        return True

    def _record_camera_session_close_error(self, session):
        if session is not None and session.close_error:
            self._shutdown_failed = True
            if not self._worker_fatal:
                LOGGER.error("Idle camera session shutdown failed: %s", session.close_error)
            self._worker_failure = "Не удалось полностью освободить камеру. Откройте диагностику перед повторным подключением."
            self._worker_fatal = True

    def _idle_camera_session_closed(self):
        session = self._camera_session
        if session is not None and not session.is_closed():
            QTimer.singleShot(50, self._idle_camera_session_closed)
            return
        self._idle_session_closing = False
        self._camera_available = False
        self._record_camera_session_close_error(session)
        if self._closing:
            QTimer.singleShot(0, self.close)
        elif self.worker is None and self._enrollment_dialog is None:
            self.start_button.setEnabled(True)
            self.owner_button.setEnabled(True)
            if self._worker_fatal:
                self._show_terminal_failure()
            else:
                self.camera_value.setText("Выключена")
                self.video.clear_frame()
                self._set_state("OFFLINE")
                self.status_bar.setText(self._idle_close_message or "Мониторинг выключен. Камера освобождена.")

    def start_monitoring(self):
        if self._closing:
            return
        if self.worker is None and not self._monitor_start_queued and not getattr(self, "_camera_permission_request", None):
            self._monitor_requested_at = time.monotonic()
        if self._demo is not None:
            return self._start_monitoring_permitted()
        from .permissions import ensure_camera_permission
        ensure_camera_permission(self, self._start_monitoring_permitted,
                                 self._monitor_camera_permission_denied)
        if getattr(self, "_camera_permission_request", None) and self.worker is None:
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            self._tray_toggle.setText("Отменить запуск мониторинга")
            self.status_bar.setText("Ожидаю разрешение на использование камеры…")

    def _monitor_camera_permission_denied(self):
        from ..platforms import get_platform
        message = get_platform().camera_guidance
        self._resume_monitor_after_enrollment = False
        self._reset_protection()
        self.status_bar.setText(message)
        if self.worker is None and not self._closing:
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            self._tray_toggle.setText("Начать мониторинг")
        # A re-check on returning from registration may be denied after the
        # session was retained. Never leave that idle device open indefinitely.
        self._close_idle_camera_session("permission_denied", message=message)

    def _start_monitoring_permitted(self):
        if self._closing:
            return
        if self._demo is not None:
            self._demo.timer.start()
            self._demo.advance()
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            self._tray_toggle.setText("Остановить демонстрацию")
            return
        if (self.worker is not None or self._closing or self._enrollment_dialog is not None
                or self._idle_session_closing):
            return
        if self.worker_factory is None:
            # Let Qt display the button/status change before the first lazy
            # worker import. Stop/Close invalidates this intent before any
            # capture thread, model or camera session can be constructed.
            if self._monitor_start_queued:
                return
            self._monitor_start_queued = True
            epoch = self._monitor_start_epoch
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            self._tray_toggle.setText("Отменить запуск мониторинга")
            self.status_bar.setText("Подключение камеры…")
            self._set_state("UNKNOWN", "Подключение камеры…")
            QTimer.singleShot(0, lambda: self._start_monitoring_deferred(epoch))
            return
        try:
            self._ensure_worker_class()
            self._worker_failure = None
            self._worker_fatal = False
            self.retry_camera_button.setVisible(False)
            self._metrics = {"gui_startup_seconds": getattr(self, "_gui_ready_seconds", None),
                             "startup_profile": startup.snapshot()}
            self._camera_generation = 0
            self._camera_available = None
            self._camera_initializing = True
            self._analysis_ready = False
            self.video.reset_metrics()
            self.video.clear_frame("Подготовка камеры…")
            self.camera_value.setText("Подготовка…")
            self.people_value.setText("—")
            self.owner_value.setText("Не определён")
            self.fps_value.setText("— / —")
            self.worker = self.worker_factory(self.settings, mode="monitor")
            origin = getattr(self.worker, "set_startup_origin", None)
            if callable(origin) and self._monitor_requested_at is not None:
                origin(self._monitor_requested_at)
            self.worker.model_cache = self._model_cache
            self.worker.keep_warm_on_stop = True
            self._bind_camera_session(self.worker)
            self._worker_signals = _WorkerSignals(self, self.worker, {
                "result_ready": self._update_status, "metrics_ready": self._update_metrics,
                "status": self._update_camera_status, "error": self._worker_error,
                "fatal_error": self._worker_fatal_error,
                "finished": self._worker_finished,
            })
            self.worker.start()
            self.timer.start()
            self.start_button.setEnabled(False); self.stop_button.setEnabled(True)
            self._tray_toggle.setText("Остановить мониторинг")
            self.status_bar.setText("Запуск моделей и камеры…")
            self._set_state("UNKNOWN", "Подготовка камеры и загрузка модели…")
        except Exception:
            LOGGER.exception("Не удалось запустить мониторинг")
            self._show_worker_fatal_error("Не удалось запустить мониторинг. Проверьте камеру и модели.")
            if self.worker is not None:
                self.stop_monitoring(reason="startup_failed")
            else:
                self._show_terminal_failure()

    def _start_monitoring_deferred(self, epoch):
        if (epoch != self._monitor_start_epoch or not self._monitor_start_queued or self._closing
                or self.worker is not None or self._enrollment_dialog is not None):
            return
        self._monitor_start_queued = False
        try:
            self._ensure_worker_class()
            self._start_monitoring_permitted()
        except Exception:
            LOGGER.exception("Deferred monitoring initialization failed")
            self._show_worker_fatal_error("Не удалось подготовить обработку. Откройте диагностику.")

    def stop_monitoring(self, *, reason="user_stop"):
        self._monitor_start_epoch += 1
        self._monitor_start_queued = False
        from .permissions import cancel_camera_permission
        cancel_camera_permission(self)
        self._reset_protection()
        if reason != "owner_registration":
            self._pending_action_epoch += 1
            if self._resume_monitor_after_enrollment:
                self._pending_action = None
            self._resume_monitor_after_enrollment = False
            if self._camera_session is not None:
                self._camera_session.request_close(reason=reason)
        if self._demo is not None:
            self._demo.timer.stop()
            self._set_state("OFFLINE", "Демонстрация остановлена. Камера выключена.")
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            self._tray_toggle.setText("Начать демонстрацию")
            return
        worker = self.worker
        if worker is None:
            if self._enrollment_dialog is not None and reason != "owner_registration":
                self._enrollment_dialog.reject()
            if self._close_idle_camera_session(reason):
                return
            self._camera_available = False
            self.start_button.setEnabled(not self._closing)
            self.stop_button.setEnabled(False)
            self._tray_toggle.setText("Начать мониторинг")
            self.camera_value.setText("Выключена")
            if self._worker_fatal:
                self._show_terminal_failure()
            else:
                self._set_state("OFFLINE")
                self.video.clear_frame()
                self.status_bar.setText("Мониторинг выключен. Камера освобождена.")
            return
        if worker.isRunning():
            if self._stopping:
                return
            self._stopping = True
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(False)
            self.owner_button.setEnabled(False)
            self._tray_toggle.setEnabled(False)
            if not self._worker_fatal:
                # Results are ignored from Stop until finished. Retire the last
                # decision and preview at the same boundary, including in the tray.
                self._analysis_ready = False
                handoff = reason == "owner_registration"
                message = ("Останавливаю анализ для регистрации владельца…" if handoff
                           else "Останавливаю обработку и освобождаю камеру…")
                self.people_value.setText("—")
                self.owner_value.setText("Не определён")
                self.owner_value.setToolTip("")
                self.fps_value.setText("— / —")
                self.camera_value.setText("Передача в регистрацию…" if handoff else "Завершение сеанса…")
                self.video.clear_frame(message)
                self._set_state("STOPPING", message)
                self.status_bar.setText(message)
            LOGGER.info("GUI requested monitoring stop: reason=%s", reason)
            worker.request_stop(reason=reason)
            return
        self._worker_finished()

    def retry_camera(self):
        if self._closing or self._stopping or self._enrollment_dialog is not None:
            return
        self.retry_camera_button.setEnabled(False)
        if self.worker is not None and self.worker.isRunning():
            retry = getattr(self.worker, "request_camera_retry", None)
            if callable(retry):
                retry()
                self._worker_failure = None
                self._camera_available = False
                self._camera_initializing = False
                self._analysis_ready = False
                self._refresh_system_label()
                self.camera_value.setText("Подключение…")
                self.video.clear_frame("Повторное подключение камеры…")
                self.status_bar.setText("Повторное подключение камеры…")
            return
        if self.worker is None:
            self.start_monitoring()

    def _worker_finished(self):
        # Never delete a live QThread or run a second worker before it finishes.
        if self.worker is None:
            return
        if self.worker.isRunning():
            return
        self._reset_protection()
        terminal = _terminal_metrics(self.worker)
        self._metrics.update(terminal)
        terminal_reason = terminal.get("terminal_reason")
        unexpected = (not self._stopping and not self._closing
                      and terminal_reason != "requested_stop")
        if terminal_reason == "shutdown_failed":
            self._shutdown_failed = True
        if terminal_reason in {"fatal_error", "unexpected_exit", "shutdown_failed"} or unexpected:
            self._worker_fatal = True
            self._worker_failure = (terminal.get("last_worker_error") or self._worker_failure
                or "Обработка неожиданно остановилась. Повторите подключение камеры.")
        if not self._worker_fatal:
            self._worker_failure = None
        self.timer.stop()
        self.worker.deleteLater(); self.worker = None
        if self._worker_signals is not None:
            self._worker_signals.deleteLater(); self._worker_signals = None
        self._stopping = False
        self.start_button.setEnabled(not self._closing); self.stop_button.setEnabled(False)
        self.owner_button.setEnabled(not self._closing)
        self._tray_toggle.setEnabled(not self._closing)
        self._tray_toggle.setText("Начать мониторинг")
        retained = (self._resume_monitor_after_enrollment and self._camera_session is not None
                    and self._camera_session.is_active)
        self.camera_value.setText("Передача в регистрацию…" if retained else "Выключена")
        self.people_value.setText("0")
        self.owner_value.setText("Не определён")
        self._camera_available = False
        self.retry_camera_button.setVisible(self._worker_fatal and not self._closing)
        self.retry_camera_button.setEnabled(not self._closing)
        self.fps_value.setText("— / —")
        if self._worker_fatal:
            self._show_terminal_failure()
        else:
            self._set_state("OFFLINE")
            self.status_bar.setText("Камера используется для регистрации владельца; анализ остановлен."
                                    if retained else "Мониторинг выключен. Камера освобождена.")
            self.video.clear_frame("Камера используется для регистрации владельца" if retained
                                   else "Камера выключена\nНажмите «Начать мониторинг»")
        action, self._pending_action = self._pending_action, None
        if self._closing:
            QTimer.singleShot(0, self.close)
        elif action is not None:
            epoch = self._pending_action_epoch
            # A Stop/Exit arriving after finished but before this Qt turn must
            # cancel the scheduled handoff/restart too, not open a new camera.
            def continue_if_requested():
                if not self._closing and epoch == self._pending_action_epoch:
                    action()
            QTimer.singleShot(0, continue_if_requested)

    def _show_terminal_failure(self):
        message = self._worker_failure or "Мониторинг остановлен из-за ошибки. Повторите подключение."
        self._set_state("UNKNOWN", message)
        self.camera_value.setText("Остановлена")
        self.status_bar.setText(message)
        self.video.clear_frame("Мониторинг остановлен из-за ошибки.\nНажмите «Повторить подключение».")
        self.retry_camera_button.setVisible(not self._closing)
        self.retry_camera_button.setEnabled(not self._closing)
        self.start_button.setEnabled(not self._closing and self.worker is None)
        self.stop_button.setEnabled(False)

    def _poll_worker(self):
        if self.worker is None or self._worker_fatal or self._stopping:
            return
        if not self.isVisible() or self.isMinimized():
            # Analysis/events continue independently. Do not copy/draw/scale
            # full-HD images when no preview can be seen.
            return
        frame = self.worker.take_frame()
        if frame is not None:
            self.video.set_frame(frame)
            stage = getattr(self.worker, "_startup_stage", None)
            if callable(stage):
                stage("first_gui_frame_delivered_seconds")
            self._metrics.update(self.video.metrics())

    def _current_worker_signal(self):
        sender = self.sender()
        return sender is None or sender is self.worker or sender is self._demo

    def _record_preview_paint(self):
        stage = getattr(self.worker, "_startup_stage", None)
        if callable(stage):
            stage("first_gui_frame_painted_seconds")

    def _update_camera_status(self, text):
        if self._stopping or self._worker_fatal or not self._current_worker_signal():
            return
        if self._metrics.get("camera_connection_state") in {"waiting_access", "retry_required"}:
            # Model progress may arrive while the native camera open is waiting
            # for a security prompt. Keep the actionable camera message visible.
            return
        # The worker's final cleanup must not turn a failed session into a
        # successful user stop; finished() owns the terminal presentation.
        if text == "Камера выключена":
            return
        analysis_stage = text.rstrip(" .…")
        if analysis_stage in {"Загрузка модели", "Загрузка моделей", "Загрузка анализа",
                              "Подготовка анализа", "Подготовка распознавания владельца",
                              "Ожидание видеопотока", "Анализ запускается", "Запуск анализа",
                              "Мониторинг активен", "Защита активна"}:
            if self._camera_available is False and not self._camera_initializing:
                return
            if analysis_stage in {"Мониторинг активен", "Защита активна"}:
                # A late readiness message cannot reactivate a failed camera.
                self._analysis_ready = self._camera_available is True
            elif self._camera_available is not False:
                self.state_reason.setText(text)
        else:
            self.camera_value.setText("Используется" if "использ" in text.lower() else text)
        self.status_bar.setText("Мониторинг активен" if analysis_stage == "Защита активна" else text)
        if "недоступна" in text.lower():
            self._reset_protection()
            self.retry_camera_button.setVisible(True)
            self.retry_camera_button.setEnabled(True)
            self._camera_available = False
            self._camera_initializing = False
            self._analysis_ready = False
            self.video.clear_frame("Камера недоступна. Повторное подключение…")
            self._set_state("UNKNOWN", "Камера недоступна")
        self._refresh_system_label()

    def _update_metrics(self, metrics):
        if self._stopping or self._worker_fatal or not self._current_worker_signal():
            return
        generation = metrics.get("camera_generation", self._camera_generation)
        if generation < self._camera_generation:
            return
        generation_changed = generation != self._camera_generation
        if generation_changed:
            self._reset_protection()
            self._analysis_ready = False
        self._camera_generation = generation
        self._metrics.update(metrics)
        self._metrics["startup_profile"] = startup.snapshot()
        self._metrics.update(self.video.metrics())
        if "camera_available" in metrics:
            connection = metrics.get("camera_connection_state")
            initializing = connection in {"opening", "waiting_access"} or (connection is None
                            and metrics["camera_available"] is False
                            and not metrics.get("last_camera_error")
                            and metrics.get("camera_generation", 0) == 0
                            and not metrics.get("captured_frames", 0))
            was_available = self._camera_available
            self._camera_available = metrics["camera_available"]
            self._camera_initializing = initializing
            self.retry_camera_button.setVisible(not self._camera_available and not initializing)
            self.retry_camera_button.setEnabled(not self._camera_available and not initializing)
            if not self._camera_available:
                self._reset_protection()
                self._notify_current_decision(None)
                self._analysis_ready = False
                self.people_value.setText("—")
                self.owner_value.setText("Не определён")
                self.owner_value.setToolTip("")
                if connection == "waiting_access":
                    message = ("Подключение камеры занимает больше времени. "
                               "Если появилось окно Windows или антивируса, ответьте на запрос доступа.")
                    self.camera_value.setText("Ожидание подключения")
                    self.video.clear_frame(message)
                    self._set_state("UNKNOWN", message)
                    self.status_bar.setText(message)
                elif connection == "retry_required":
                    error = metrics.get("last_camera_error") or {}
                    message = error.get("message") or "Проверьте доступ к камере и повторите подключение."
                    self.camera_value.setText("Нужно подключение")
                    self.video.clear_frame(message)
                    self._set_state("UNKNOWN", message)
                    self.status_bar.setText(message)
                elif initializing:
                    self.camera_value.setText("Подготовка…")
                    self.video.clear_frame("Подготовка камеры…")
                else:
                    self.camera_value.setText("Недоступна")
                    self.video.clear_frame("Камера недоступна. Повторное подключение…")
                    self._set_state("UNKNOWN", "Камера недоступна")
                    self.status_bar.setText(self.video.text())
            elif was_available is not True or generation_changed:
                self.camera_value.setText("Используется")
                self.people_value.setText("—")
                self.owner_value.setText("Не определён")
                self.owner_value.setToolTip("")
                message = "Камера готова. Ожидаю результат анализа…"
                if self.video.pixmap().isNull() or generation_changed:
                    self.video.clear_frame(message)
                self._set_state("UNKNOWN", message)
                self.status_bar.setText(message)
        def value(key):
            number = metrics.get(key)
            return f"{number:.1f}" if isinstance(number, (int, float)) else "—"
        self.fps_value.setText(f"{value('camera_fps')} / {value('inference_fps')}")
        self._refresh_system_label()

    def _update_status(self, status):
        if self._stopping or self._worker_fatal or not self._current_worker_signal():
            return
        if status.get("camera_generation", self._camera_generation) < self._camera_generation:
            return
        if self._camera_available is False or status.get("camera_available") is False:
            return
        self.people_value.setText(str(status.get("people_count", 0)))
        if "camera_fps" in status or "inference_fps" in status:
            self._update_metrics(status)
        self._analysis_ready = self._camera_available is True
        self._worker_failure = None
        owner_basis = status.get("owner_basis")
        if isinstance(owner_basis, str) and owner_basis in OWNER_BASIS_TEXT:
            owner_title, owner_help = OWNER_BASIS_TEXT[owner_basis]
            self.owner_value.setText(owner_title)
            self.owner_value.setToolTip(owner_help)
        else:
            self.owner_value.setText(status.get("owner_status", "Не определён"))
            self.owner_value.setToolTip("")
        self._set_state(status.get("state", "UNKNOWN"), status.get("reason"))
        self.camera_value.setText(status.get("camera_status", "Используется"))
        self.status_bar.setText(status.get("reason", "Мониторинг активен"))
        self._notify_current_decision(status.get("notification_observation"))
        self._apply_protection(status)

    def _worker_error(self, message):
        if self._worker_fatal or self._stopping or not self._current_worker_signal():
            return
        self._worker_failure = message
        self._reset_protection()
        self._notify_current_decision(None)
        self._set_state("UNKNOWN" if self.worker is not None else "OFFLINE", message)
        self.status_bar.setText(message)
        if self._camera_available is not True:
            self.retry_camera_button.setVisible(True)
            self.retry_camera_button.setEnabled(True)
            from ..platforms import get_platform
            self.status_bar.setText(message + "\n" + get_platform().camera_guidance)

    def _worker_fatal_error(self, message):
        if not self._current_worker_signal():
            return
        self._show_worker_fatal_error(message)

    def _show_worker_fatal_error(self, message):
        self._reset_protection()
        self._worker_failure = message
        self._worker_fatal = True
        self._set_state("UNKNOWN", message)
        self.status_bar.setText(message)
        self.video.clear_frame("Мониторинг остановлен из-за ошибки.\nОсвобождаю камеру…")

    def _notifications_enabled(self):
        enabled = self.settings.get("notifications_enabled", True)
        if self.settings.get("protection_enabled") and self.settings.get("protection_mode") != "monitor":
            enabled = enabled and self.settings.get("protection_notifications_enabled", True)
        return enabled

    def _notify_current_decision(self, observation):
        check_current = getattr(self.worker, "notification_current", None)
        if not callable(check_current) or self._closing or self._stopping:
            return
        if self._notifications.observe(observation, enabled=self._notifications_enabled(),
                                       is_current=check_current):
            if not check_current(observation):
                LOGGER.info("Notification suppressed: episode=%s reason=newer_decision", observation.episode)
                return
            if not self._notifications.accept({"id": f"{observation.episode}:{observation.state}",
                                               "state": observation.state}):
                LOGGER.info("Notification suppressed: episode=%s reason=cooldown_or_duplicate", observation.episode)
                return
            observed_at = observation.observed_at.strftime("%H:%M:%S")
            message = f"Событие в {observed_at}. {observation.reason}"
            self.tray.showMessage("Workplace Guard", message, QSystemTrayIcon.MessageIcon.Warning, 7000)
            LOGGER.info("Notification submitted to system tray: episode=%s state=%s generation=%d sequence=%d",
                        observation.episode, observation.state, observation.generation, observation.sequence)

    def _event_received(self, event):
        # Only the explicit demo publishes simulated events without live evidence.
        if (self._demo is not None and event.get("demo") and not self._closing
                and self._current_worker_signal()
                and self._notifications.accept(event, enabled=self._notifications_enabled())):
            message = event.get("reason") or "Обнаружен дополнительный человек у рабочего места."
            self.tray.showMessage("Workplace Guard", "ДЕМОНСТРАЦИЯ. " + message,
                                  QSystemTrayIcon.MessageIcon.Warning, 7000)

    def _configure_protection(self):
        from ..protection import ProtectionConfig, ProtectionManager
        from ..platforms import get_platform
        platform = get_platform()
        config = ProtectionConfig.from_settings(self.settings)
        if hasattr(self, "_protection"):
            # Settings edits cancel pending evidence, but must not erase the
            # user's incident veto or the cooldown after a previous action.
            self._protection.policy.config = config
            self._protection.reset()
            return
        self._protection = ProtectionManager(
            config, show_warning=self._show_protection_warning,
            lock_session=self._request_session_lock if platform.system_lock_supported else None,
            dry_run=False)

    def _protection_health_current(self):
        worker = self.worker
        if (worker is None or not worker.isRunning() or self._stopping or self._worker_fatal
                or not callable(getattr(worker, "protection_health", None))):
            return False
        health = worker.protection_health()
        age = time.monotonic() - health.get("frame_at", 0.)
        return (health.get("camera_ready") is True
                and health.get("camera_generation") == self._protection_generation
                and 0 <= age <= 1.5)

    def _request_session_lock(self):
        # Recheck at the native-action boundary, not only when the queued
        # analysis signal was accepted. Camera/worker errors veto locking.
        if (self._demo is not None or self._closing or self._protection_paused
                or not self._protection_health_current()
                or (self._lock_identity_basis is not None
                    and self._lock_identity_basis != "CONFIRMED_NON_OWNER")):
            return False
        from ..platforms import get_platform
        return get_platform().lock_session()

    def _close_protection_warning(self):
        warning, self._protection_warning = self._protection_warning, None
        if warning is not None:
            # accept is an automatic dismissal; reject is an explicit user veto.
            warning.accept()
            warning.deleteLater()

    def _reset_protection(self):
        self._protection_generation = None
        self._lock_identity_basis = None
        self._protection.reset()
        self._close_protection_warning()

    def _show_protection_warning(self, decision):
        from .protection import ProtectionWarning
        if self._protection_warning is None:
            warning = ProtectionWarning(self)
            incident_id = decision.incident_id
            warning.dismissed.connect(lambda: self._protection.dismiss(incident_id))
            warning.finished.connect(lambda: self._warning_finished(warning))
            self._protection_warning = warning
            warning.showFullScreen()
        remaining = (max(0., decision.ready_at-time.monotonic())
                     if decision.ready_at is not None else None)
        self._protection_warning.update_decision(
            "Подтверждён посторонний человек." if decision.ready_at else
            "Обнаружено присутствие человека, требующее проверки.", remaining)

    def _warning_finished(self, warning):
        if self._protection_warning is warning:
            self._protection_warning = None
        warning.deleteLater()

    def _apply_protection(self, status):
        if (self._demo is not None or self._closing or self._protection_paused
                or self._camera_available is not True):
            self._reset_protection()
            return
        proof = dict(status.get("protection_observation") or {})
        self._lock_identity_basis = status.get("owner_basis")
        self._protection_generation = status.get("camera_generation")
        if not self._protection_health_current():
            self._reset_protection()
            return
        # Re-check delivery age on the GUI thread. A queued result must not
        # authorize a lock after a long GUI pause or a stopped camera session.
        proof["at"] = time.monotonic()
        decision = self._protection.apply(proof)
        if status.get("state") not in {"WARNING", "ALERT"} or not proof.get("confirmed"):
            self._close_protection_warning()
        elif self._protection_warning is not None and decision.ready_at is not None:
            self._protection_warning.update_decision("Проверяю подтверждение доступа…",
                max(0., decision.ready_at-time.monotonic()))
        if decision.action == "lock":
            self._close_protection_warning()
        if decision.error:
            self.status_bar.setText(decision.error)
        if decision.performed and self.settings.get("protection_events_enabled", True) and self.events is not None:
            from types import SimpleNamespace
            from .tasks import run_task
            record = SimpleNamespace(state=status.get("state", "UNKNOWN"),
                reason=("Показано предупреждение активной защиты" if decision.action == "warning"
                        else "Запрошена штатная блокировка Windows"),
                people_count=status.get("people_count", 0), confidence=None,
                owner_present=status.get("owner_present"))
            event_type = "protection_" + decision.action
            run_task(lambda: self.events.append(event_type, record), lambda _: None,
                     lambda _: LOGGER.error("Could not store protection action"))

    def register_owner(self):
        if self._closing or self._enrollment_dialog is not None or self._idle_session_closing:
            return
        self._owner_requested_at = time.monotonic()
        if self._monitor_start_queued:
            self.stop_monitoring(reason="owner_registration")
        if self.worker is not None:
            retain = getattr(self.worker, "retain_camera_for_handoff", None)
            self._resume_monitor_after_enrollment = bool(
                not self._stopping and not self._worker_fatal and callable(retain) and retain())
            self._pending_action = self._open_enrollment
            self.stop_monitoring(reason="owner_registration")
            return
        self._open_enrollment()

    def _open_enrollment(self):
        if self._closing or self.worker is not None or self._enrollment_dialog is not None:
            return
        self._enrollment_dialog = EnrollmentDialog(
            self.settings, self.profile, self, self.worker_factory,
            model_cache=self._model_cache,
            camera_session=self._camera_session,
            resume_monitoring=self._resume_monitor_after_enrollment,
        )
        if self._owner_requested_at is not None:
            self._enrollment_dialog._startup_requested_at = self._owner_requested_at
        self._owner_requested_at = None
        self._enrollment_dialog.finished.connect(self._enrollment_finished)
        self.start_button.setEnabled(False)
        self.owner_button.setEnabled(False)
        self._enrollment_dialog.open()

    def _enrollment_finished(self, result):
        dialog, self._enrollment_dialog = self._enrollment_dialog, None
        resume = bool(self._resume_monitor_after_enrollment and dialog is not None
                      and dialog._retained_for_monitoring and not dialog._fatal and not self._closing)
        if dialog is not None:
            dialog.deleteLater()
        self.start_button.setEnabled(not self._closing)
        self.owner_button.setEnabled(not self._closing)
        if result == QDialog.DialogCode.Accepted:
            self.status_bar.setText("Профиль владельца сохранён локально.")
        if self._closing:
            self._resume_monitor_after_enrollment = False
            QTimer.singleShot(0, self.close)
        elif resume:
            self.start_button.setEnabled(False)
            self.owner_button.setEnabled(False)
            self.status_bar.setText("Возвращаю камеру мониторингу…")
            QTimer.singleShot(0, self._resume_after_enrollment)
        else:
            self._resume_monitor_after_enrollment = False
            if not self._close_idle_camera_session("enrollment_finished"):
                self._camera_available = False
                if self._worker_fatal:
                    self._show_terminal_failure()
                else:
                    self.camera_value.setText("Выключена")
                    self.video.clear_frame()

    def _resume_after_enrollment(self):
        if not self._resume_monitor_after_enrollment:
            return
        if self._closing or self._enrollment_dialog is not None or self._idle_session_closing:
            return
        self._resume_monitor_after_enrollment = False
        if self.worker is None:
            self.start_monitoring()

    def open_settings(self):
        if self._closing:
            return
        self._reset_protection()
        self._protection_paused = True
        dialog = SettingsDialog(self.settings, self.store, self.profile, self.snapshots, self)
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
        finally:
            self._protection_paused = False
        if accepted and not self._closing:
            changed = {key for key, value in dialog.settings.items() if self.settings.get(key) != value}
            self.settings = dict(dialog.settings)
            if changed <= {"close_to_tray"}:
                self.status_bar.setText("Настройки сохранены.")
                return
            self._configure_protection()
            from .protection import protection_label
            self.protection_indicator.setText(protection_label(self.settings))
            if self.worker is not None:
                self._pending_action = self.start_monitoring
                self.stop_monitoring(reason="settings_changed")
            self.status_bar.setText("Настройки сохранены. Обновляю параметры мониторинга.")

    def open_journal(self):
        if not self._closing and self.events is not None:
            JournalDialog(self.events, self).exec()

    def open_diagnostics(self):
        from .diagnostics import DiagnosticsDialog
        self._metrics["startup_profile"] = startup.snapshot()
        DiagnosticsDialog(self.settings, self._metrics, self._worker_failure, self).exec()

    def closeEvent(self, event):
        if not self._closing:
            event.ignore()
            if not self.settings.get("close_to_tray", True) or not self._show_tray():
                self.showMinimized()
                LOGGER.info("Main window minimized to taskbar; monitoring=%s", self.worker is not None)
                return
            self.hide()
            if not self._tray_hint_shown:
                self._tray_hint_shown = True
                message = ("Окно скрыто. Мониторинг продолжается, камера используется."
                           if self._camera_available is True else
                           "Окно скрыто. Откройте Workplace Guard через значок в системном трее.")
                self.tray.showMessage("Workplace Guard", message,
                                      QSystemTrayIcon.MessageIcon.Information, 4000)
            LOGGER.info("GUI hidden to system tray; monitoring=%s camera_ready=%s",
                        self.worker is not None, self._camera_available is True)
            return
        self._monitor_start_epoch += 1
        self._monitor_start_queued = False
        from .permissions import cancel_camera_permission
        cancel_camera_permission(self)
        self._resume_monitor_after_enrollment = False
        if self._camera_session is not None:
            self._camera_session.request_close(reason="app_exit")
        if self._demo is not None:
            self._demo.timer.stop()
        self._pending_action = None
        # Request camera shutdown immediately even if disk work is pending.
        if self.worker is not None:
            event.ignore()
            self.stop_monitoring(reason="app_exit")
            return
        if self._enrollment_dialog is not None:
            event.ignore()
            self._enrollment_dialog.reject()
            return
        if self._close_idle_camera_session("app_exit"):
            event.ignore()
            return
        cached_model = self._model_cache.pop("yolo_runtime", None)
        if cached_model is not None:
            # Stop can leave a prepared model for another Start. Reap that
            # idle process off the Qt thread on an explicit application exit.
            from .tasks import run_task
            run_task(cached_model[1].close, None, self.status_bar.setText)
        for dialog in self.findChildren(QDialog, options=Qt.FindChildOption.FindDirectChildrenOnly):
            if dialog.isVisible():
                dialog.reject()
        if tasks_running():
            event.ignore()
            QTimer.singleShot(100, self.close)
            return
        from ..process_shutdown import pending_processes
        outstanding = pending_processes()
        if outstanding:
            self._shutdown_failed = True
            self.status_bar.setText(f"Ожидается завершение процессов Windows: {outstanding}")
            event.ignore()
            QTimer.singleShot(200, self.close)
            return
        self.tray.hide()
        event.accept()
        if not self._exit_complete:
            self._exit_complete = True
            LOGGER.info("GUI exit ready: worker finished and local tasks drained")
            self.exit_ready.emit()


def run_gui(overrides: dict | None = None, *, demo=False, logging_configured=False) -> int:
    """Start the desktop app; returns a process exit code."""
    if not logging_configured:
        with startup.measure("logging_configuration"):
            configure_logging()
    startup.mark("gui_entry")
    gui_started = time.monotonic()
    startup.mark("qapplication_started")
    app = QApplication.instance() or QApplication(sys.argv)
    startup.mark("qapplication_ready")
    app.setApplicationName("Workplace Guard")
    from .theme import apply_theme
    with startup.measure("gui_theme"):
        apply_theme(app)
        app.setWindowIcon(app_icon())
    app.setProperty("workplace_guard_gui_started", gui_started)
    from .errors import GuiExceptionHandler
    errors = GuiExceptionHandler(app)
    errors.install()
    session = None
    try:
        try:
            with startup.measure("session_lock_and_recovery_marker"):
                session = SessionGuard(user_data_dir())
        except (OSError, RuntimeError) as error:
            QMessageBox.warning(None, "Workplace Guard", str(error) if isinstance(error, RuntimeError)
                                else "Не удалось открыть каталог данных приложения.")
            return 1
        return _run_session(app, session, overrides, demo, errors=errors)
    except Exception:
        errors.report(sys.exc_info(), notify=False)
        errors.present()
        return 1
    finally:
        errors.close()
        if session is not None:
            session.close()
        errors.deleteLater()


def _run_session(app, session, overrides, demo, *, errors=None):
    model_cache = {}
    startup.mark("settings_load_started")
    store = SettingsStore()
    settings = store.load()
    startup.mark("settings_loaded")
    if store.warning:
        QMessageBox.warning(None, "Workplace Guard", store.warning)
    if overrides:
        settings.update(overrides)
    profile = OwnerProfile()
    try:
        with startup.measure("event_store_open"):
            events = EventStore()
    except Exception:
        events = None
        LOGGER.exception("Не удалось открыть журнал")
        QMessageBox.warning(None, "Workplace Guard", "Журнал событий недоступен. Мониторинг доступен; проверьте права записи и свободное место.")
    snapshots = SnapshotStore()
    if session.recovered:
        if events is not None:
            try:
                events.recover_interrupted()
            except Exception:
                LOGGER.exception("Не удалось завершить записи прерванной сессии")
        QMessageBox.information(None, "Восстановление", "Предыдущая сессия завершилась некорректно. Данные сохранены; проверьте камеру перед мониторингом.")
    if not settings.get("setup_complete") and not demo:
        wizard = SetupDialog(settings, store, profile, model_cache=model_cache)
        wizard.exec()
        settings = store.load()
    demo_data = None
    if demo:
        import tempfile
        demo_data = tempfile.TemporaryDirectory(prefix="demo-", dir=user_data_dir())
        events = EventStore(Path(demo_data.name) / "events.sqlite3")
        settings["monitor_on_start"] = False
    window = MainWindow(settings, store, profile, events, snapshots, model_cache=model_cache)
    if errors is not None:
        errors.window = window
    if demo:
        from ..demo import DemoSession
        window.setWindowTitle(f"Workplace Guard {__version__} — ДЕМОНСТРАЦИЯ")
        window.video.clear_frame("ДЕМОНСТРАЦИОННЫЙ РЕЖИМ\nКамера выключена. Сценарий воспроизводится автоматически.")
        window._demo = DemoSession(events, window)
        window._demo.status.connect(window._update_status)
        window._demo.event.connect(window._event_received)
        window.owner_button.setEnabled(False)
        window.settings_button.setEnabled(False)
        window.start_monitoring()
    elif not profile.exists:
        window.owner_value.setText("Не зарегистрирован")
        window.status_bar.setText("Без профиля доступно обнаружение людей. Для различения владельца зарегистрируйте его.")
    # A tray session may have no visible windows. Only completed teardown of
    # the main window ends its event loop, including Exit while hidden.
    automatic_quit = app.quitOnLastWindowClosed()
    app.setQuitOnLastWindowClosed(False)
    window.exit_ready.connect(app.quit, Qt.ConnectionType.QueuedConnection)
    app.commitDataRequest.connect(window._commit_session_shutdown, Qt.ConnectionType.DirectConnection)
    try:
        startup.mark("main_window_show_requested")
        window._prefetch_metadata_after_paint = not demo
        window.show()
        startup.mark("main_window_show_returned")
        window._gui_ready_seconds = time.monotonic() - (app.property("workplace_guard_gui_started") or time.monotonic())
        window._metrics["gui_startup_seconds"] = window._gui_ready_seconds
        window._metrics["startup_profile"] = startup.snapshot()
        LOGGER.info("Startup: main window constructed/shown in %.3fs; awaiting first Qt paint (including first-run dialogs)",
                    window._gui_ready_seconds)
        result = app.exec()
        return result or int(window._shutdown_failed)
    finally:
        app.commitDataRequest.disconnect(window._commit_session_shutdown)
        app.setQuitOnLastWindowClosed(automatic_quit)
        if demo_data is not None:
            demo_data.cleanup()


__all__ = ["MainWindow", "run_gui"]
