"""Настройки, регистрация владельца, журнал и мастер первого запуска."""

from __future__ import annotations

import logging
import time
from datetime import date

from PySide6.QtCore import QDate, QObject, QTimer, Qt, Slot
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDateEdit, QDialog,
    QDialogButtonBox, QDoubleSpinBox, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton, QScrollArea,
    QSpinBox, QStackedWidget, QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget,
    QFileDialog,
)

from .widgets import VideoView
from .tasks import run_task
from .camera_picker import CameraPicker

LOGGER = logging.getLogger(__name__)


class _WorkerSignals(QObject):
    """GUI-thread receiver tied to one worker, including already queued signals.

    ``QObject.sender()`` may be unavailable after the sender was deleted. The
    explicit worker identity also protects a new session from those callbacks.
    """

    def __init__(self, owner, worker, callbacks):
        super().__init__(owner)
        self.owner, self.worker, self.callbacks = owner, worker, callbacks
        for name in callbacks:
            getattr(worker, name).connect(getattr(self, name))

    def _deliver(self, name, *args):
        if self.owner.worker is self.worker:
            self.callbacks[name](*args)

    @Slot(str)
    def status(self, value):
        self._deliver("status", value)

    @Slot(str)
    def error(self, value):
        self._deliver("error", value)

    @Slot(str)
    def fatal_error(self, value):
        self._deliver("fatal_error", value)

    @Slot(object)
    def result_ready(self, value):
        self._deliver("result_ready", value)

    @Slot(object)
    def metrics_ready(self, value):
        self._deliver("metrics_ready", value)

    @Slot(object)
    def event_ready(self, value):
        self._deliver("event_ready", value)

    @Slot(object)
    def sample_ready(self, value):
        self._deliver("sample_ready", value)

    @Slot()
    def enrollment_ready(self):
        self._deliver("enrollment_ready")

    @Slot()
    def profile_saved(self):
        self._deliver("profile_saved")

    @Slot()
    def finished(self):
        self._deliver("finished")


def _terminal_metrics(worker):
    getter = getattr(worker, "metrics", None)
    if callable(getter):
        try:
            result = getter()
            return result if isinstance(result, dict) else {}
        except Exception:
            LOGGER.warning("Не удалось прочитать итоговый статус обработки", exc_info=True)
    return {}


def _error(parent, message, error):
    LOGGER.exception(message)
    QMessageBox.warning(parent, "Workplace Guard", message)


def _confirmed(parent, title, text):
    return QMessageBox.question(parent, title, text,
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes


def _button(text, callback, *, primary=False):
    button = QPushButton(text)
    if primary:
        button.setObjectName("primary")
    button.clicked.connect(callback)
    return button


def _combo(items):
    result = QComboBox()
    for label, value in items:
        result.addItem(label, value)
    return result


def _backend_choices():
    from ..platforms import available_camera_backends
    labels = {"auto": "Автоматически", "dshow": "Совместимый", "msmf": "Альтернативный",
              "avfoundation": "Системная камера macOS"}
    return [(labels[value], value) for value in available_camera_backends()]


class SettingsDialog(QDialog):
    """Редактирование копии настроек; отмена не записывает изменения."""

    def __init__(self, settings, store, profile, snapshots, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Настройки • Workplace Guard")
        self.resize(650, 650)
        self.settings = dict(settings)
        self.store, self.profile, self.snapshots = store, profile, snapshots
        self._busy = False
        self._pending_result = None
        self.controls = {}
        outer = QVBoxLayout(self)
        heading = QLabel("Настройки приложения")
        heading.setObjectName("heading")
        outer.addWidget(heading)
        tabs = QTabWidget()
        outer.addWidget(tabs)
        camera_form = self._tab(tabs, "Камера и детектор")
        self.camera_picker = CameraPicker(settings["camera_index"], settings.get("camera_device_id", ""))
        self.controls["camera_index"] = self.camera_picker
        camera_form.addRow("Камера", self.camera_picker)
        self._choice(camera_form, "Способ подключения", "camera_backend", _backend_choices())
        self._choice(camera_form, "Разрешение", "resolution", [
            ("640 × 480", (640, 480)), ("1280 × 720", (1280, 720)),
            ("1920 × 1080", (1920, 1080))])
        self._choice(camera_form, "Частота камеры", "camera_fps", [
            ("Автоматически", 0), ("30 FPS", 30), ("15 FPS", 15)])
        camera_form.addRow(self._note("Сначала используется последний рабочий режим камеры.\n"
                                      "Другой способ подключения проверяется только после ошибки."))
        self._float(camera_form, "Порог YOLO", "confidence", 0.05, 0.99, 0.05)
        self._spin(camera_form, "Кадры подтверждения человека", "confirm_frames", 1, 30)
        self._float(camera_form, "Удержание пропавшего человека, с", "lost_timeout", 0.1, 10, 0.1)
        self._check(camera_form, "Проверять сомнительные объекты по позе", "pose_enabled")
        camera_form.addRow(self._note("Способ подключения и разрешение применяются при следующем запуске камеры.\n"
            "Проверка позы помогает уменьшить ложные срабатывания на предметах."))
        identity_form = self._tab(tabs, "Владелец")
        self.profile_label = QLabel()
        self.profile_label.setWordWrap(True)
        identity_form.addRow("Профиль владельца", self.profile_label)
        self._check(identity_form, "Использовать персональную калибровку профиля", "identity_use_calibration")
        self._float(identity_form, "Расширенная настройка: ручной порог", "identity_threshold", 0.3, 0.8, 0.01)
        self._spin(identity_form, "Совпадения для подтверждения владельца", "identity_confirm_frames", 4, 20)
        self._float(identity_form, "Интервал проверки лица, с", "identity_interval_seconds", .25, .5, .05)
        self._float(identity_form, "Удержание при временной потере лица, с", "identity_hold_seconds", .5, 2.5, .1)
        self._float(identity_form, "Ожидание подтверждения нового человека, с", "security_unverified_grace_seconds", 3, 15, .5)
        identity_form.addRow(self._note("Более высокий порог требует большего сходства.\n"
            "Изменяйте его после проверки на своём освещении и положении камеры.\n"
            "Профиль и снимки остаются на этом компьютере."))
        delete_owner = _button("Полностью удалить профиль владельца", self._delete_owner)
        delete_owner.setObjectName("danger")
        identity_form.addRow(delete_owner)
        self.sample_index = QSpinBox()
        self.sample_index.setMinimum(1)
        identity_form.addRow("Номер образца для удаления", self.sample_index)
        identity_form.addRow(_button("Удалить выбранный образец", self._delete_sample))
        identity_form.addRow(self._note("При удалении останется не менее трёх образцов. Добавить новые или заменить профиль можно через регистрацию владельца."))
        privacy_form = self._tab(tabs, "Данные и поведение")
        self._check(privacy_form, "Закрывать в трей", "close_to_tray")
        privacy_form.addRow(self._note("Крестик скрывает окно в трее. Если отключить эту настройку, окно свернётся на панель задач.\n"
            "Мониторинг продолжится. Чтобы завершить программу, выберите «Полностью выйти»."))
        self._check(privacy_form, "Сохранять снимок при обнаружении постороннего", "snapshots_enabled")
        self._spin(privacy_form, "Хранить снимки, дней", "snapshot_retention_days", 1, 365)
        clear_snapshots = _button("Удалить все снимки событий", self._delete_snapshots)
        clear_snapshots.setObjectName("danger")
        privacy_form.addRow(clear_snapshots)
        self._check(privacy_form, "Показывать системные уведомления", "notifications_enabled")
        protection_form = self._tab(tabs, "Активная защита")
        self._check(protection_form, "Включить активную защиту", "protection_enabled")
        from ..platforms import get_platform
        modes = [("Только мониторинг", "monitor"), ("Полноэкранное предупреждение", "warning")]
        if get_platform().capabilities().get("system_lock_supported"):
            modes.append(("Штатная блокировка Windows", "windows_lock"))
        elif self.settings.get("protection_mode") == "windows_lock":
            self.settings.update(protection_enabled=False, protection_mode="monitor")
        self._choice(protection_form, "Действие", "protection_mode", modes)
        self._float(protection_form, "Задержка, с", "protection_delay_seconds", 3, 60, 1)
        self._spin(protection_form, "Подтверждений перед блокировкой", "protection_min_confirmations", 3, 20)
        self._check(protection_form, "Предупреждать перед блокировкой", "protection_warning_before_lock")
        self._check(protection_form, "Показывать уведомления о событиях", "protection_notifications_enabled")
        self._check(protection_form, "Записывать действия в журнал", "protection_events_enabled")
        protection_form.addRow(self._note("По умолчанию ограничения выключены. Плохое изображение лица, UNKNOWN и ошибка камеры не блокируют Windows.\n"
            "Неподтверждённый человек вызывает только предупреждение. Блокировка требует повторных качественных подтверждений постороннего.\n"
            "Закрытие предупреждения отменяет действие для текущего события. Для возврата после блокировки используйте средства Windows."))
        from .protection import show_warning_test, test_session_lock
        protection_form.addRow(_button("Проверить предупреждающий экран", lambda: show_warning_test(self)))
        lock_test = _button("Проверить блокировку Windows…", lambda: test_session_lock(self))
        lock_test.setEnabled(get_platform().capabilities().get("system_lock_supported", False))
        protection_form.addRow(lock_test)
        self._check(privacy_form, "Начинать мониторинг при запуске приложения", "monitor_on_start")
        self._check(privacy_form, "Debug-режим: рамки, confidence и причины решений", "debug_detections")
        footer = QHBoxLayout()
        footer.addWidget(_button("Восстановить по умолчанию", self._defaults))
        footer.addStretch()
        footer.addWidget(_button("Отмена", self.reject))
        footer.addWidget(_button("Сохранить", self._save, primary=True))
        outer.addLayout(footer)
        self.status = QLabel()
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        self._populate(self.settings)

    def _tab(self, tabs, name):
        page = QWidget()
        form = QFormLayout(page)
        form.setSpacing(12)
        form.setContentsMargins(17, 20, 17, 20)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        tabs.addTab(scroll, name)
        return form

    def _note(self, text):
        label = QLabel(text)
        label.setWordWrap(True)
        label.setObjectName("subheading")
        return label

    def _spin(self, form, title, key, minimum, maximum):
        control = QSpinBox()
        control.setRange(minimum, maximum)
        self.controls[key] = control
        form.addRow(title, control)

    def _float(self, form, title, key, minimum, maximum, step):
        control = QDoubleSpinBox()
        control.setRange(minimum, maximum)
        control.setSingleStep(step)
        control.setDecimals(2)
        self.controls[key] = control
        form.addRow(title, control)

    def _choice(self, form, title, key, items):
        control = _combo(items)
        self.controls[key] = control
        form.addRow(title, control)

    def _check(self, form, title, key):
        control = QCheckBox(title)
        self.controls[key] = control
        form.addRow(control)

    def _populate(self, settings):
        for key, control in self.controls.items():
            value = settings.get(key)
            if key == "resolution":
                value = (settings["width"], settings["height"])
            if isinstance(control, QCheckBox):
                control.setChecked(bool(value))
            elif isinstance(control, QComboBox):
                index = control.findData(value)
                if index < 0:
                    control.addItem(f"{value[0]} × {value[1]}", value)
                    index = control.count() - 1
                control.setCurrentIndex(index)
            else:
                control.setValue(value)
        self.camera_picker.set_device_id(settings.get("camera_device_id", ""))
        self._profile_status()

    def _profile_status(self):
        self._operation(self.profile.metadata, self._profile_loaded, "Проверяю профиль владельца…")

    def _profile_loaded(self, meta):
        if meta:
            self.profile_label.setText(f"Образцов: {meta['sample_count']}; обновлён: {meta.get('updated_at', 'ранее')}\n"
                                      f"Персональный порог: {meta['threshold']:.2f}")
            self.sample_index.setMaximum(meta["sample_count"])
            self.sample_index.setEnabled(meta["sample_count"] > 3)
            if meta.get("near_duplicate_pairs", 0):
                self.profile_label.setText(self.profile_label.text() + "\nЕсть почти одинаковые образцы; добавьте разные ракурсы.")
            if meta.get("audit", {}).get("below_threshold_count", 0):
                self.profile_label.setText(self.profile_label.text() +
                    "\nНекоторые ракурсы плохо согласуются с калибровкой. "
                    "Рекомендуется новая регистрация при обычном рабочем освещении. "
                    "Существующий профиль сохранён.")
        else:
            self.profile_label.setText("Не зарегистрирован")
            self.sample_index.setEnabled(False)
        self.status.setText("")

    def _operation(self, callback, success, message):
        if self._busy:
            return
        self._busy = True
        self.setEnabled(False)
        self.status.setText(message)
        run_task(callback, success, self.status.setText, self._idle)

    def _idle(self):
        self._busy = False
        self.setEnabled(True)
        if self._pending_result is not None:
            result, self._pending_result = self._pending_result, None
            self.done(result)

    def done(self, result):
        if self._busy:
            self._pending_result = result
            return
        super().done(result)

    def _delete_sample(self):
        if self._busy:
            return
        if not _confirmed(self, "Удаление образца", "Удалить выбранный образец? Калибровка будет пересчитана."):
            return
        index = self.sample_index.value() - 1
        def remove():
            self.profile.remove_sample(index)
            return self.profile.metadata()
        self._operation(remove, self._profile_loaded, "Удаляю образец и обновляю калибровку…")

    def _defaults(self):
        from workplace_guard.settings import defaults
        values = defaults()
        # Completion of onboarding is user state, not a detector preference.
        values["setup_complete"] = self.settings.get("setup_complete", False)
        self.settings = values
        self._populate(values)

    def _save(self):
        values = dict(self.settings)
        for key, control in self.controls.items():
            if isinstance(control, QCheckBox):
                values[key] = control.isChecked()
            elif isinstance(control, QComboBox):
                if key == "resolution":
                    values["width"], values["height"] = control.currentData()
                else:
                    values[key] = control.currentData()
            else:
                values[key] = control.value()
        values["camera_device_id"] = self.camera_picker.device_id()
        opting_in = values.get("protection_enabled") and values.get("protection_mode") != "monitor"
        changed_action = (not self.settings.get("protection_enabled")
                          or self.settings.get("protection_mode") != values.get("protection_mode"))
        if opting_in and changed_action and not _confirmed(
                self, "Включение активной защиты",
                "Вы включаете автоматическое предупреждение или штатную блокировку Windows. "
                "При блокировке потребуется PIN, пароль или Windows Hello. "
                "Рекомендуем сначала проверить распознавание в режиме мониторинга. Включить выбранный режим?"):
            return
        def saved(_):
            self.settings = values
            self.accept()
        self._operation(lambda: self.store.save(values), saved, "Сохраняю настройки…")

    def _delete_owner(self):
        if self._busy:
            return
        if not _confirmed(self, "Удаление владельца", "Удалить все данные профиля владельца? Для распознавания потребуется новая регистрация."):
            return
        self._operation(self.profile.delete, lambda _: self._profile_loaded({}), "Удаляю профиль владельца…")

    def _delete_snapshots(self):
        if self._busy:
            return
        if not _confirmed(self, "Удаление снимков", "Удалить все сохранённые снимки событий? Это действие нельзя отменить."):
            return
        self._operation(self.snapshots.clear, lambda _: self.status.setText("Снимки событий удалены."),
                        "Удаляю снимки событий…")


class EnrollmentDialog(QDialog):
    """Камера и извлечение представления лица всегда находятся в worker."""

    OWNER_VIEWS = (
        "Посмотрите прямо в камеру",
        "Немного поверните голову влево",
        "Немного поверните голову вправо",
        "Слегка поднимите голову, сохраняя лицо видимым",
        "Слегка опустите голову, сохраняя лицо видимым",
    )

    def __init__(self, settings, profile, parent=None, worker_factory=None, *, model_cache=None,
                 camera_session=None, resume_monitoring=False):
        super().__init__(parent)
        self._startup_requested_at = time.monotonic()
        self.setWindowTitle("Регистрация владельца • Workplace Guard")
        self.resize(780, 650)
        self.settings, self.profile = dict(settings), profile
        self.samples = []
        self.negative_samples = []
        self.worker = None
        self.worker_factory = worker_factory
        self.model_cache = model_cache if model_cache is not None else {}
        self.camera_session = camera_session
        self.resume_monitoring = bool(resume_monitoring)
        self._retained_for_monitoring = False
        self._pending_result = None
        self._ready = False
        self._frame_seen = False
        self._sample_pending = False
        self._save_pending = False
        self._closed = False
        self._last_error = None
        self._fatal = False
        self._worker_signals = None
        self._camera_generation = 0
        layout = QVBoxLayout(self)
        title = QLabel("Регистрация владельца")
        title.setObjectName("heading")
        layout.addWidget(title)
        note = QLabel("Желательно сделать 5 качественных снимков: прямо, слегка влево и вправо, немного вверх и вниз.\n"
            "В кадре должно быть одно лицо. Используйте обычное рабочее освещение.\n"
            "Представление лица хранится локально; кадры регистрации не сохраняются.")
        note.setWordWrap(True)
        note.setObjectName("subheading")
        layout.addWidget(note)
        self.video = VideoView()
        self.video.clear_frame("Камера включается…")
        layout.addWidget(self.video, 1)
        self.status = QLabel("Камера используется только для регистрации владельца.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.camera_fps = QLabel("FPS камеры: —")
        self.camera_fps.setObjectName("subheading")
        layout.addWidget(self.camera_fps)
        self.progress = QLabel("Принято снимков: 0 из 5 (минимум 3)")
        layout.addWidget(self.progress)
        self.view_prompt = QLabel()
        self.view_prompt.setWordWrap(True)
        self.view_prompt.setObjectName("subheading")
        self.view_prompt.setToolTip("Это подсказки для разных ракурсов. Снимок принимается только после проверки пригодности лица; поворачивать голову полностью не нужно.")
        layout.addWidget(self.view_prompt)
        self.append_samples = QCheckBox("Добавить образцы к существующему профилю")
        self.append_samples.setEnabled(bool(profile.exists))
        self.append_samples.toggled.connect(self._update_buttons)
        layout.addWidget(self.append_samples)
        self.negative_mode = QCheckBox("Необязательно: сейчас в кадре другой человек (для калибровки)")
        self.negative_mode.setToolTip("Только с согласия участника. Примеры другого человека не сохраняются в профиле.")
        self.negative_mode.toggled.connect(self._update_buttons)
        layout.addWidget(self.negative_mode)
        footer = QHBoxLayout()
        self.capture_button = _button("Сделать снимок", self._capture, primary=True)
        self.capture_button.setEnabled(False)
        footer.addWidget(self.capture_button)
        self.retry_button = _button("Повторить подключение", self._retry)
        self.retry_button.setVisible(False)
        footer.addWidget(self.retry_button)
        footer.addStretch()
        footer.addWidget(_button("Отмена", self.reject))
        self.save_button = _button("Сохранить владельца", self._save)
        self.save_button.setEnabled(False)
        footer.addWidget(self.save_button)
        layout.addLayout(footer)
        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.timeout.connect(self._poll)
        self._update_view_prompt()
        QTimer.singleShot(0, self._start)

    def _update_view_prompt(self):
        if self.negative_mode.isChecked():
            text = "Дополнительная калибровка: другой участник смотрит в камеру. Эти образцы не заменяют владельца."
        elif len(self.samples) >= len(self.OWNER_VIEWS):
            text = "Пять образцов приняты. Можно сохранить профиль владельца."
        else:
            index = len(self.samples)
            text = f"Рекомендуемый ракурс {index + 1}/5: {self.OWNER_VIEWS[index]}."
        self.view_prompt.setText(text)

    def _start(self):
        from .permissions import ensure_camera_permission
        from ..platforms import get_platform
        ensure_camera_permission(self, self._start_permitted,
                                 lambda: self._fatal_error(get_platform().camera_guidance))

    def _start_permitted(self):
        if self._closed or self._pending_result is not None or self.worker is not None:
            return
        if self.worker_factory is None:
            from workplace_guard.worker import VisionWorker
            self.worker_factory = VisionWorker
        try:
            self._fatal = False
            self._last_error = None
            self._ready = False
            self._frame_seen = False
            self._camera_generation = 0
            self.video.clear_frame("Подготовка камеры…")
            self.status.setText("Подготовка камеры и регистрации владельца…")
            self.retry_button.setVisible(False)
            self.worker = self.worker_factory(self.settings, mode="enroll")
            origin = getattr(self.worker, "set_startup_origin", None)
            if callable(origin):
                origin(self._startup_requested_at)
            self.worker.model_cache = self.model_cache
            if self.camera_session is not None and callable(getattr(self.worker, "retain_camera_for_handoff", None)):
                self.worker.camera_session = self.camera_session
            self._worker_signals = _WorkerSignals(self, self.worker, {
                "status": self._status, "error": self._error, "fatal_error": self._fatal_error,
                "enrollment_ready": self._enrollment_ready, "metrics_ready": self._metrics,
                "profile_saved": self._profile_saved, "sample_ready": self._sample,
                "finished": self._finished,
            })
            self.worker.start()
            self.timer.start()
        except Exception:
            LOGGER.exception("Не удалось запустить регистрацию владельца")
            self._fatal_error("Не удалось включить регистрацию владельца. Подробности сохранены в локальном логе.")
            if self.worker is not None and not self.worker.isRunning():
                self._finished()

    def _status(self, message):
        if (self._pending_result is None and not self._save_pending
                and not self._sample_pending and self._last_error is None
                and message != "Камера выключена"):
            self.status.setText(message)

    def _enrollment_ready(self):
        if self._fatal or self._pending_result is not None:
            return
        self._ready = True
        self._update_buttons()

    def _metrics(self, metrics):
        if self._fatal or self._pending_result is not None:
            return
        generation = metrics.get("camera_generation", self._camera_generation)
        if generation < self._camera_generation:
            return
        self._camera_generation = generation
        if metrics.get("camera_available") is False:
            self._frame_seen = False
            initializing = (not metrics.get("last_camera_error") and generation == 0
                            and not metrics.get("captured_frames", 0))
            self.video.clear_frame("Подготовка камеры…" if initializing
                                  else "Камера недоступна. Повторное подключение…")
            self.retry_button.setVisible(not initializing)
            self.retry_button.setEnabled(not initializing)
            self._update_buttons()
        elif metrics.get("camera_available") is True:
            self.retry_button.setVisible(False)
        fps = metrics.get("camera_fps")
        self.camera_fps.setText(f"FPS камеры: {fps:.1f}" if isinstance(fps, (int, float)) else "FPS камеры: —")

    def _update_buttons(self):
        self._update_view_prompt()
        active = (not self._fatal and self._ready and self._frame_seen and self.worker is not None
                  and self.worker.isRunning() and self._pending_result is None
                  and not self._sample_pending and not self._save_pending)
        selected = self.negative_samples if self.negative_mode.isChecked() else self.samples
        self.capture_button.setEnabled(active and len(selected) < 5)
        minimum = 1 if self.append_samples.isChecked() else 3
        self.save_button.setEnabled(active and len(self.samples) >= minimum)
        self.append_samples.setEnabled(not self._save_pending and bool(self.profile.exists))
        self.negative_mode.setEnabled(not self._sample_pending and not self._save_pending)

    def _poll(self):
        if self.worker is not None and not self._fatal and self._pending_result is None:
            frame = self.worker.take_frame()
            if frame is not None:
                self.video.set_frame(frame)
                self._frame_seen = True
                self._update_buttons()

    def _capture(self):
        if not self.capture_button.isEnabled():
            return
        self._sample_pending = True
        self._last_error = None
        self._update_buttons()
        self.status.setText("Выбираю лучший из нескольких свежих кадров…")
        self.worker.request_sample()

    def _sample(self, sample):
        self._sample_pending = False
        if self._fatal or self._pending_result is not None:
            return
        target = self.negative_samples if self.negative_mode.isChecked() else self.samples
        import numpy as np
        from ..identity_calibration import assert_distinct
        if target:
            try:
                assert_distinct(np.stack([*target, sample]))
            except ValueError:
                self._error("Снимок почти повторяет предыдущий. Немного поверните голову или измените расстояние.")
                return
        target.append(sample)
        self.progress.setText(f"Образцов владельца: {len(self.samples)}; другого человека: {len(self.negative_samples)}")
        self.status.setText("Снимок принят. Слегка измените положение головы перед следующим.")
        self._update_buttons()

    def _error(self, message):
        if self._fatal or self._pending_result is not None:
            return
        self._sample_pending = False
        self._save_pending = False
        self._last_error = message
        self.status.setText(message)
        self._update_buttons()

    def _fatal_error(self, message):
        self._fatal = True
        self._ready = False
        self._sample_pending = False
        self._save_pending = False
        self._last_error = message
        self.status.setText(message)
        self._update_buttons()
        self.retry_button.setVisible(True)
        self.retry_button.setEnabled(self.worker is None)

    def _retry(self):
        if self._closed or self._pending_result is not None:
            return
        if self.worker is None:
            self._start()
        elif self.worker.isRunning() and not self._fatal:
            retry = getattr(self.worker, "request_camera_retry", None)
            if callable(retry):
                retry()
                self._frame_seen = False
                self._last_error = None
                self.retry_button.setEnabled(False)
                self.video.clear_frame("Повторное подключение камеры…")
                self.status.setText("Повторное подключение камеры…")
                self._update_buttons()

    def _save(self):
        if not self.save_button.isEnabled():
            return
        self._save_pending = True
        self._last_error = None
        self._update_buttons()
        self.status.setText("Сохраняю профиль владельца на этом компьютере…")
        if not self.append_samples.isChecked() and self.profile.exists:
            if not _confirmed(self, "Замена владельца", "Заменить существующий профиль новыми образцами?"):
                self._save_pending = False
                self._update_buttons()
                return
        # Facade is invoked exclusively by the enrollment worker.
        profile = self.profile
        append = self.append_samples.isChecked()
        negatives = list(self.negative_samples)
        class SaveProfile:
            def enroll(self, samples):
                if append:
                    profile.add_samples(samples, negatives=negatives, quality_policy_version=2)
                else:
                    profile.enroll(samples, negatives=negatives, quality_policy_version=2)
        self.worker.request_save(list(self.samples), SaveProfile())

    def _profile_saved(self):
        if self._fatal:
            return
        self._save_pending = False
        if self._pending_result is None:
            self.accept()

    def done(self, result):
        if self.worker is not None and self.worker.isRunning():
            self._pending_result = result
            self.capture_button.setEnabled(False)
            self.save_button.setEnabled(False)
            parent_closing = bool(self.parent() is not None and getattr(self.parent(), "_closing", False))
            retain = getattr(self.worker, "retain_camera_for_handoff", None)
            self._retained_for_monitoring = bool(self.resume_monitoring and not self._fatal
                and not parent_closing and callable(retain) and retain())
            self.status.setText("Возвращаю камеру мониторингу…" if self._retained_for_monitoring
                                else "Освобождаю камеру…")
            reason = "enrollment_complete" if result == QDialog.DialogCode.Accepted else "enrollment_cancelled"
            self.worker.request_stop(reason=reason)
            return
        from .permissions import cancel_camera_permission
        cancel_camera_permission(self)
        self.timer.stop()
        self._closed = True
        self.samples.clear()
        self.negative_samples.clear()
        super().done(result)

    def _finished(self):
        if self.worker is None or self.worker.isRunning():
            return
        terminal = _terminal_metrics(self.worker)
        unexpected = self._pending_result is None and terminal.get("terminal_reason") != "requested_stop"
        if terminal.get("terminal_reason") in {"fatal_error", "unexpected_exit"} or unexpected:
            self._fatal_error(terminal.get("last_worker_error") or self._last_error
                or "Регистрация неожиданно остановилась. Повторите подключение камеры.")
        self.timer.stop()
        self._ready = False
        self._update_buttons()
        self.camera_fps.setText("FPS камеры: —")
        self.video.clear_frame("Не удалось продолжить регистрацию.\nПовторите подключение камеры."
                               if self._fatal else "Камера выключена")
        self.worker.deleteLater()
        self.worker = None
        if self._worker_signals is not None:
            self._worker_signals.deleteLater()
            self._worker_signals = None
        self.retry_button.setVisible(self._fatal and self._pending_result is None)
        self.retry_button.setEnabled(True)
        if self._pending_result is not None:
            self.done(self._pending_result)


class JournalDialog(QDialog):
    def __init__(self, events, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Журнал событий • Workplace Guard")
        self.resize(1100, 650)
        self.events = events
        self._busy = False
        self._pending_result = None
        self._rows = []
        layout = QVBoxLayout(self)
        title = QLabel("Журнал событий")
        title.setObjectName("heading")
        layout.addWidget(title)
        subtitle = QLabel("Значимые изменения состояния. Видео постоянно не записывается.")
        subtitle.setObjectName("subheading")
        layout.addWidget(subtitle)
        filters = QHBoxLayout()
        self.filter_date = QCheckBox("Период")
        filters.addWidget(self.filter_date)
        self.date_from = QDateEdit(QDate.currentDate().addDays(-7))
        self.date_to = QDateEdit(QDate.currentDate())
        for control in (self.date_from, self.date_to):
            control.setCalendarPopup(True)
            control.setDisplayFormat("dd.MM.yyyy")
            control.setEnabled(False)
            self.filter_date.toggled.connect(control.setEnabled)
            filters.addWidget(control)
        self.event_type = _combo([("Все типы", None), ("Изменение состояния", "security_change"),
            ("Начало мониторинга", "monitor_started"), ("Остановка мониторинга", "monitor_stopped"),
            ("Эпизод присутствия", "incident"), ("Предупреждение защиты", "protection_warning"),
            ("Основание распознавания", "identity_continuity"),
            ("Блокировка Windows", "protection_lock"), ("Демонстрация", "demo"), ("Ошибка", "error")])
        self.severity = _combo([("Любая опасность", None), ("Информация", "INFO"),
            ("Предупреждение", "WARNING"), ("Ошибка / тревога", "ERROR")])
        filters.addWidget(self.event_type)
        filters.addWidget(self.severity)
        filters.addWidget(_button("Применить", self.refresh, primary=True))
        layout.addLayout(filters)
        self.table = QTableWidget(0, 11)
        self.table.setHorizontalHeaderLabels([
            "Дата и время", "Событие", "Состояние", "Уровень", "Людей", "Уверенность", "Владелец", "Причина", "Окончание", "Длительность, с", "Максимум людей"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        footer = QHBoxLayout()
        clear_button = _button("Очистить журнал", self._clear)
        clear_button.setObjectName("danger")
        footer.addWidget(clear_button)
        footer.addWidget(_button("Экспорт в CSV", self._export))
        footer.addStretch()
        footer.addWidget(_button("Закрыть", self.accept))
        layout.addLayout(footer)
        self.refresh()

    def refresh(self):
        if self._busy:
            return
        if self.filter_date.isChecked() and self.date_from.date() > self.date_to.date():
            self.status.setText("Начало периода должно быть не позже окончания.")
            return
        filters = dict(
                date_from=self.date_from.date().toString("yyyy-MM-dd") if self.filter_date.isChecked() else None,
                date_to=self.date_to.date().toString("yyyy-MM-dd") if self.filter_date.isChecked() else None,
                event_type=self.event_type.currentData(), severity=self.severity.currentData())
        self._filters = filters
        self._busy = True
        self.status.setText("Загрузка журнала…")
        run_task(lambda: self.events.query(**filters, limit=500), self._loaded,
                 self.status.setText, self._idle)

    def _idle(self):
        self._busy = False
        if self._pending_result is not None:
            result, self._pending_result = self._pending_result, None
            self.done(result)
            return True
        return False

    def _loaded(self, rows):
        self._rows = rows
        self.table.setRowCount(len(rows))
        for row_index, event in enumerate(rows):
            owner = event.get("owner_present")
            confidence = event.get("confidence")
            event_name = {"protection_warning": "Предупреждение защиты", "protection_lock": "Блокировка Windows",
                          "identity_continuity": "Основание распознавания"}.get(
                event.get("event_type"), event.get("event_type", ""))
            values = [event.get("timestamp", ""), event_name, event.get("state", ""),
                event.get("severity", ""), event.get("people_count", 0),
                f"{confidence:.2f}" if isinstance(confidence, (int, float)) else "—",
                "Да" if owner is True or owner == 1 else "Нет" if owner is False or owner == 0 else "Неизвестно",
                event.get("reason", ""), event.get("ended_at") or "—",
                round(event["duration_seconds"], 1) if event.get("duration_seconds") is not None else "—",
                event.get("max_people") or "—"]
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setToolTip(str(value))
                self.table.setItem(row_index, column, item)
        self.status.setText(f"Событий: {len(rows)}. Показаны не более 500 последних записей." if rows else "Событий пока нет. Значимые изменения появятся здесь во время мониторинга.")

    def _export(self):
        if self._busy:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт событий", "workplace-events.csv", "CSV (*.csv)")
        if path:
            self._busy = True
            filters = dict(self._filters)
            run_task(lambda: self.events.export_csv(path, **filters),
                lambda count: self.status.setText(f"Экспортировано событий: {count} (максимум 10000)."), self.status.setText, self._idle)

    def done(self, result):
        if self._busy:
            self._pending_result = result
            return
        super().done(result)

    def _clear(self):
        if self._busy:
            return
        if not _confirmed(self, "Очистка журнала", "Удалить все записи журнала? Сохранённые снимки удаляются отдельно в настройках."):
            return
        self._busy = True
        def finished():
            if not self._idle():
                self.refresh()
        run_task(self.events.clear, lambda _: None, self.status.setText, finished)


class SetupDialog(QDialog):
    """Первый запуск: выбор камеры, реальная проверка, регистрация, согласие."""

    def __init__(self, settings, store, profile, parent=None, worker_factory=None, *, model_cache=None):
        super().__init__(parent)
        self.setWindowTitle("Добро пожаловать • Workplace Guard")
        self.resize(800, 640)
        self.settings, self.store, self.profile = dict(settings), store, profile
        self.worker_factory = worker_factory
        self.model_cache = model_cache if model_cache is not None else {}
        self.worker = None
        self._pending_action = None
        self._preview_seen = False
        self._closed = False
        self._transitioning = False
        self._saving = False
        self._pending_result = None
        self._preview_failure = None
        self._preview_fatal = False
        self._worker_signals = None
        layout = QVBoxLayout(self)
        self.steps = QLabel()
        self.steps.setObjectName("subheading")
        layout.addWidget(self.steps)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages, 1)
        self._page("Добро пожаловать в Workplace Guard", "Приложение помогает замечать присутствие постороннего человека за рабочим компьютером.\n\n"
            "Камера и распознавание работают на этом компьютере. Видео и биометрические данные не отправляются в интернет.\n\n"
            "Мониторинг включается явно: статус камеры всегда виден в окне и в системном трее.")
        page = self._page("Выберите камеру", "Выберите устройство из списка. Поиск устройств не включает камеру. Если видео не появится, повторите проверку или смените способ подключения.")
        form = QFormLayout()
        self.camera_index = CameraPicker(settings["camera_index"], settings.get("camera_device_id", ""))
        form.addRow("Камера", self.camera_index)
        self.backend = _combo(_backend_choices())
        self.backend.setCurrentIndex(max(0, self.backend.findData(settings["camera_backend"])))
        form.addRow("Способ подключения", self.backend)
        self.resolution = _combo([("640 × 480", (640, 480)), ("1280 × 720", (1280, 720)), ("1920 × 1080", (1920, 1080))])
        value = (settings["width"], settings["height"])
        if self.resolution.findData(value) < 0:
            self.resolution.addItem(f"{value[0]} × {value[1]}", value)
        self.resolution.setCurrentIndex(self.resolution.findData(value))
        form.addRow("Разрешение", self.resolution)
        page.insertLayout(2, form)
        page = self._page("Проверьте видеопоток", "Сейчас камера используется для предпросмотра. Убедитесь, что лицо хорошо видно.")
        self.video = VideoView()
        page.insertWidget(2, self.video, 1)
        self.preview_status = QLabel("Камера выключена")
        self.preview_status.setWordWrap(True)
        page.insertWidget(3, self.preview_status)
        page.insertWidget(4, _button("Повторить проверку камеры", lambda: self._after_stop(self._start_preview, reason="setup_retry")))
        page = self._page("Зарегистрируйте владельца", "Несколько снимков помогут отличать владельца от других людей. Можно сделать это позже из главного окна.\n\n"
            "Без регистрации система показывает присутствие людей, но не может определить владельца.")
        self.owner_status = QLabel("Владелец пока не зарегистрирован")
        page.insertWidget(2, self.owner_status)
        page.insertWidget(3, _button("Регистрация владельца", self._enroll, primary=True))
        page = self._page("Основные настройки", "Выберите удобное поведение приложения. Эти параметры можно изменить позже.")
        self.notifications = QCheckBox("Показывать уведомления о появлении постороннего")
        self.notifications.setChecked(settings.get("notifications_enabled", True))
        self.snapshots = QCheckBox("Сохранять снимок значимого события локально")
        self.snapshots.setChecked(settings.get("snapshots_enabled", False))
        self.auto_start = QCheckBox("Запускать мониторинг при открытии приложения")
        self.auto_start.setChecked(settings.get("monitor_on_start", False))
        for index, control in enumerate((self.notifications, self.snapshots, self.auto_start), start=2):
            page.insertWidget(index, control)
        self._page("Всё готово", "Откроется главное окно Workplace Guard.\n\n"
            "Нажмите «Начать мониторинг», чтобы включить защиту. Состояние, количество людей и информация о владельце появятся рядом с видео.\n\n"
            "Система помогает обратить внимание на ситуацию и может ошибаться. Проверьте её в вашем освещении перед демонстрацией.")
        buttons = QHBoxLayout()
        buttons.addWidget(_button("Настроить позже", self.reject))
        buttons.addStretch()
        self.back_button = _button("Назад", self._back)
        buttons.addWidget(self.back_button)
        self.next_button = _button("Далее", self._next, primary=True)
        buttons.addWidget(self.next_button)
        layout.addLayout(buttons)
        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.timeout.connect(self._poll)
        self._show_page(0)

    def _page(self, title, body):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        heading = QLabel(title)
        heading.setObjectName("heading")
        heading.setWordWrap(True)
        layout.addWidget(heading)
        text = QLabel(body)
        text.setWordWrap(True)
        text.setObjectName("subheading")
        layout.addWidget(text)
        layout.addStretch()
        self.pages.addWidget(widget)
        return layout

    def _show_page(self, index):
        if self._closed:
            return
        self._transitioning = False
        self.pages.setCurrentIndex(index)
        self.steps.setText(f"Первый запуск • шаг {index + 1} из {self.pages.count()}")
        self.back_button.setEnabled(index > 0)
        self.next_button.setEnabled(True)
        self.next_button.setText("Завершить" if index == self.pages.count() - 1 else "Далее")
        if index == 2:
            self._start_preview()

    def _camera_settings(self):
        self.settings["camera_index"] = self.camera_index.value()
        self.settings["camera_device_id"] = self.camera_index.device_id()
        self.settings["camera_backend"] = self.backend.currentData()
        self.settings["width"], self.settings["height"] = self.resolution.currentData()

    def _next(self):
        if self._transitioning or self._saving:
            return
        index = self.pages.currentIndex()
        if index == self.pages.count() - 1:
            self.settings.update(notifications_enabled=self.notifications.isChecked(),
                snapshots_enabled=self.snapshots.isChecked(), monitor_on_start=self.auto_start.isChecked(),
                setup_complete=True)
            self._saving = True
            self.next_button.setEnabled(False)
            self.back_button.setEnabled(False)
            run_task(lambda: self.store.save(self.settings), lambda _: self.accept(),
                     lambda _: self.steps.setText("Не удалось сохранить настройки. Проверьте доступ к данным и повторите."),
                     self._saved)
        else:
            self._camera_settings()
            self._after_stop(lambda: self._show_page(index + 1))

    def _back(self):
        if self._transitioning or self._saving:
            return
        index = self.pages.currentIndex()
        self._after_stop(lambda: self._show_page(max(0, index - 1)))

    def _start_preview(self):
        from .permissions import ensure_camera_permission
        from ..platforms import get_platform
        ensure_camera_permission(self, self._start_preview_permitted,
                                 lambda: self._preview_fatal_error(get_platform().camera_guidance),
                                 still_requested=lambda: self.pages.currentIndex() == 2 and not self._transitioning)

    def _start_preview_permitted(self):
        self._transitioning = False
        if self._closed or self.worker is not None:
            return
        if self.worker_factory is None:
            from workplace_guard.worker import VisionWorker
            self.worker_factory = VisionWorker
        self._preview_seen = False
        self._preview_failure = None
        self._preview_fatal = False
        self.video.clear_frame("Камера включается…")
        self.preview_status.setText("Камера используется для проверки видеопотока.")
        try:
            self.worker = self.worker_factory(self.settings, mode="preview")
            self._worker_signals = _WorkerSignals(self, self.worker, {
                "status": self._preview_status, "error": self._preview_error,
                "fatal_error": self._preview_fatal_error, "finished": self._finished,
            })
            self.worker.start()
            self.timer.start()
        except Exception:
            LOGGER.exception("Не удалось запустить проверку камеры в мастере")
            self._preview_fatal_error("Не удалось включить камеру. Проверьте подключение и повторите проверку.")
            if self.worker is not None and not self.worker.isRunning():
                self._finished()

    def _preview_status(self, message):
        if not self._preview_fatal and not self._transitioning and message != "Камера выключена":
            self.preview_status.setText(message)

    def _preview_error(self, message):
        if not self._preview_fatal and not self._transitioning:
            self._preview_failure = message
            self.preview_status.setText(message)

    def _preview_fatal_error(self, message):
        self._preview_failure = message
        self._preview_fatal = True
        self.preview_status.setText(message)

    def _poll(self):
        if self.worker is not None and not self._preview_fatal and not self._transitioning:
            frame = self.worker.take_frame()
            if frame is not None:
                self.video.set_frame(frame)
                self._preview_seen = True

    def _after_stop(self, callback, *, reason="setup_transition"):
        from .permissions import cancel_camera_permission
        cancel_camera_permission(self)
        if self._transitioning or self._closed:
            return
        if self.worker is not None and self.worker.isRunning():
            self._transitioning = True
            self._pending_action = callback
            self.next_button.setEnabled(False)
            self.back_button.setEnabled(False)
            self.preview_status.setText("Освобождаю камеру…")
            self.worker.request_stop(reason=reason)
        else:
            if self.worker is not None:
                self.worker.deleteLater()
                self.worker = None
            if self._worker_signals is not None:
                self._worker_signals.deleteLater()
                self._worker_signals = None
            self.timer.stop()
            callback()

    def _finished(self):
        if self.worker is None:
            return
        if self.worker is not None and self.worker.isRunning():
            return
        terminal = _terminal_metrics(self.worker)
        unexpected = (not self._transitioning and self._pending_result is None
                      and terminal.get("terminal_reason") != "requested_stop")
        if terminal.get("terminal_reason") in {"fatal_error", "unexpected_exit"} or unexpected:
            self._preview_fatal_error(terminal.get("last_worker_error") or self._preview_failure
                or "Проверка камеры неожиданно остановилась. Повторите подключение.")
        self.timer.stop()
        self.video.clear_frame("Не удалось продолжить проверку камеры.\nНажмите «Повторить проверку камеры»."
                               if self._preview_fatal else "Камера выключена")
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None
        if self._worker_signals is not None:
            self._worker_signals.deleteLater()
            self._worker_signals = None
        action, self._pending_action = self._pending_action, None
        self._transitioning = False
        if self._pending_result is not None:
            self.done(self._pending_result)
        elif action is not None:
            action()

    def _enroll(self):
        self._after_stop(self._open_enrollment, reason="owner_registration")

    def _open_enrollment(self):
        if self._closed or self.worker is not None:
            return
        dialog = EnrollmentDialog(self.settings, self.profile, self, self.worker_factory,
                                  model_cache=self.model_cache)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.owner_status.setText("Владелец зарегистрирован. Профиль сохранён локально.")

    def done(self, result):
        self._pending_result = result
        from .permissions import cancel_camera_permission
        cancel_camera_permission(self)
        if self._saving:
            return
        if self.worker is not None and self.worker.isRunning():
            self._pending_action = None
            self._transitioning = True
            self.worker.request_stop(reason="setup_closed")
            return
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None
        self.timer.stop()
        self._closed = True
        super().done(result)

    def _saved(self):
        self._saving = False
        self.next_button.setEnabled(True)
        self.back_button.setEnabled(True)
        if self._pending_result is not None:
            self.done(self._pending_result)
