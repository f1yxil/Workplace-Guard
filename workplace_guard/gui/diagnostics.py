"""Local diagnostics with a privacy-safe shareable report."""
import json
import shutil
import sqlite3
import platform
import math
import os
from pathlib import Path
import tempfile
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QLabel, QPushButton, QTextEdit, QVBoxLayout
from ..paths import user_data_dir, user_log_dir, resolve_model_path, is_frozen, report_destination
from ..identity import DEFAULT_FACE_MODEL, DEFAULT_FACE_RECOGNITION_MODEL, OwnerProfile, IdentityError
from ..identity_recorder import safe_identity_detail, safe_profile_audit, safe_camera_context
from ..version import __version__
from .tasks import run_task


def _recent_identity_checks(path, *, max_bytes=128 * 1024, max_rows=256):
    """Read a bounded opt-in JSONL tail; sanitize even older recorder formats."""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            start = max(0, handle.tell() - max_bytes)
            handle.seek(start)
            data = handle.read(max_bytes)
        lines = data.splitlines()
        if start:
            lines = lines[1:]  # A partial first JSON object is never trusted.
        result = []
        for line in lines[-max_rows:]:
            try:
                parsed = json.loads(line)
                row = safe_identity_detail(parsed)
                row.update(safe_camera_context(parsed))
                if isinstance(parsed, dict) and parsed.get("record_type") in {"identity_check", "state_transition", "scene_state", "detection_check"}:
                    row["record_type"] = parsed["record_type"]
                    if parsed['record_type'] == 'detection_check':
                        # Counts/confidences only, never copy an arbitrary nested
                        # diagnostic dictionary from an older/external file.
                        for group, names in (('detector', ('confidence_threshold', 'returned_detections', 'accepted_detections')),
                            ('tracking', ('confirmed_tracks', 'visible_confirmed_tracks', 'candidate_tracks', 'lost_tracks'))):
                            values = parsed.get(group)
                            if isinstance(values, dict):
                                row[group] = {key: values[key] for key in names if type(values.get(key)) in (int, float)
                                              and math.isfinite(values[key])}
                metrics = row.get("quality_metrics", {})
                if metrics:
                    row["head_pose"] = {"method": "yunet_five_landmark_geometry_proxy_not_3d_angles",
                        **{name: metrics[key] for name, key in (("roll_degrees", "head_roll_degrees"),
                            ("yaw_proxy", "head_yaw_proxy"), ("pitch_proxy", "head_pitch_proxy")) if key in metrics}}
            except (ValueError, UnicodeError):
                continue
            if row:
                result.append(row)
        return result
    except OSError:
        return []


def export_report_json(text, destination):
    """Atomically save the generated report without overwriting managed data."""
    destination = report_destination(destination, ".json")
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("Некорректный диагностический отчёт.")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=destination.parent, prefix=".workplace-report-",
                                         suffix=".tmp", encoding="utf-8", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return str(destination)


def _safe_metadata(value):
    """Only small JSON metadata; image/vector objects never reach clipboard."""
    if value is None or type(value) is bool:
        return value
    if type(value) in (int, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value[:2000]
    if isinstance(value, dict):
        forbidden = {"embedding", "embeddings", "image", "frame", "photo", "templates", "device_id", "device_path", "moniker"}
        return {str(k): _safe_metadata(v) for k, v in value.items() if str(k).lower() not in forbidden}
    if isinstance(value, (tuple, list)):
        return [_safe_metadata(item) for item in value[:64]]
    return None


def diagnostic_report(settings, metrics, last_error):
    root = user_data_dir()
    models = {"YOLO": settings["model"], "pose": settings["pose_model"],
              "YuNet": DEFAULT_FACE_MODEL, "SFace": DEFAULT_FACE_RECOGNITION_MODEL}
    loaded_states = metrics.get("model_states", {}) if isinstance(metrics, dict) else {}
    from ..camera_devices import enumerate_camera_devices
    devices = enumerate_camera_devices()
    allowed = {"camera_fps", "native_camera_fps", "inference_fps", "average_camera_fps", "average_inference_fps",
               "captured_frames", "processed_frames", "capture_seconds", "camera_available", "camera_connection_state",
               "camera_generation", "camera_mode", "sample_latency_ms", "enrollment_timings",
               "model_states", "timings", "startup_timings", "startup_timing_scope", "model_startup", "adaptive_level", "inference_stride",
               "configured_inference_stride", "owner_basis",
               "selected_camera_index", "selected_camera_device", "last_camera_error",
               "gui_render_fps", "average_gui_render_fps", "rendered_frames", "mean_render_ms",
               "p50_render_ms", "p95_render_ms", "prepared_frames", "total_preview_preparation_ms",
               "delivery_timings", "process_resources", "sample_burst"}
    allowed.update({"gui_startup_seconds", "startup_profile", "configured_cpu_threads", "actual_torch_cpu_threads"})
    allowed.update({"native_camera_fps_window", "native_camera_fps_window_seconds", "camera_delivery_fps",
                    "camera_image_controls", "camera_runtime_diagnostics", "native_capture_timings"})
    safe_metrics = _safe_metadata({key: value for key, value in metrics.items() if key in allowed})
    from ..platforms import get_platform
    result = {"version": __version__, "frozen": is_frozen(), "windows": platform.platform(),
              "platform": get_platform().capabilities(),
              "camera": metrics.get("selected_camera_index", settings["camera_index"]),
              "camera_devices": _safe_metadata(devices),
              "selected_device": _safe_metadata(metrics.get("selected_camera_device", {})),
              "camera_backend": settings.get("camera_backend", "auto"),
              "resolution": [settings.get("width"), settings.get("height")],
              "performance": safe_metrics, "models": {
                  name: loaded_states.get(name) or ("файл доступен" if resolve_model_path(path).is_file()
                                                    else "файл отсутствует")
                  for name, path in models.items()},
              "data_path": "<data>",
              "free_space_mb": round(shutil.disk_usage(root).free / 1024**2) if root.exists() else None,
              "last_error": last_error or "Нет", "sqlite": "Журнал ещё не создан"}
    result["protection"] = {
        "enabled": settings.get("protection_enabled", False),
        "mode": settings.get("protection_mode", "monitor"),
        "delay_seconds": settings.get("protection_delay_seconds", 5.),
        "minimum_additional_checks": settings.get("protection_min_confirmations", 3),
        "unverified_presence_can_lock": False,
    }
    debug = settings.get("debug_detections") is True
    try:
        metadata = OwnerProfile(root / "owner").metadata()
        result["owner_profile"] = {"status": "available" if metadata else "not_registered",
                                   "sample_count": metadata.get("sample_count", 0)}
        if debug:
            result["owner_profile"]["calibration"] = safe_profile_audit(metadata)
    except IdentityError:
        result["owner_profile"] = {"status": "unavailable_or_incompatible", "sample_count": None}
    checks = metrics.get("identity_debug")
    result["identity_diagnostics"] = {
        "enabled": debug,
        "latest_checks": [safe_identity_detail(item) for item in checks[:64]]
        if debug and isinstance(checks, (list, tuple)) else [],
        "recorded_checks": _recent_identity_checks(root / "logs" / "identity-diagnostics.jsonl") if debug else [],
    }
    database = root / "events.sqlite3"
    if database.exists():
        try:
            with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=.25) as connection:
                result["sqlite"] = connection.execute("PRAGMA quick_check").fetchone()[0]
        except sqlite3.Error:
            result["sqlite"] = "Недоступен"
    # Last error comes only from GUI-safe messages; redact paths defensively.
    text = json.dumps(result, ensure_ascii=False, indent=2)
    for value, replacement in ((str(root), "<data>"), (str(Path.home()), "<user>")):
        text = text.replace(value, replacement).replace(value.replace("\\", "/"), replacement)
        text = text.replace(value.replace("\\", "\\\\"), replacement)
    return text


class DiagnosticsDialog(QDialog):
    def __init__(self, settings, metrics, last_error, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Диагностика • Workplace Guard")
        self.resize(720, 560)
        self._busy = 1
        self._pending_result = None
        self._report = None
        layout = QVBoxLayout(self)
        location = QLabel(f"Данные приложения: {user_data_dir()}\nТехнический журнал: {user_log_dir() / 'workplace_guard.log'}")
        location.setWordWrap(True)
        layout.addWidget(location)
        self.text = QTextEdit("Проверяю локальные компоненты…")
        self.text.setReadOnly(True)
        layout.addWidget(self.text)
        self.copy_button = QPushButton("Скопировать диагностический отчёт")
        self.copy_button.setEnabled(False)
        self.copy_button.clicked.connect(lambda: QApplication.clipboard().setText(self.text.toPlainText()))
        layout.addWidget(self.copy_button)
        self.export_button = QPushButton("Сохранить диагностический JSON…")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._export)
        layout.addWidget(self.export_button)
        self.status = QLabel("Отчёт не содержит изображений или биометрических шаблонов.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        settings, metrics = dict(settings), dict(metrics)
        run_task(lambda: diagnostic_report(settings, metrics, last_error), self._loaded,
                 self._load_failed, self._finished)

    def _loaded(self, text):
        self._report = text
        self.text.setPlainText(text)
        self.copy_button.setEnabled(True)
        self.export_button.setEnabled(True)

    def _load_failed(self, message):
        self.text.setPlainText(message)
        self._report = None

    def _export(self):
        if self._busy or self._report is None:
            return
        destination, _ = QFileDialog.getSaveFileName(self, "Сохранить диагностический отчёт",
                                                     "WorkplaceGuard-diagnostics.json", "JSON (*.json)")
        if not destination:
            return
        report = self._report
        self._busy += 1
        self.copy_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.status.setText("Сохраняю отчёт…")
        run_task(lambda: export_report_json(report, destination), self._exported,
                 self._export_failed, self._finished)

    def _exported(self, destination):
        self.status.setText("Диагностический отчёт сохранён. Изображения и биометрические шаблоны не включены.")

    def _export_failed(self, message):
        self.status.setText("Не удалось сохранить отчёт. Выберите отдельный JSON-файл вне папки профиля и настроек.")

    def _finished(self):
        self._busy = max(0, self._busy - 1)
        if not self._busy and self._report is not None:
            self.copy_button.setEnabled(True)
            self.export_button.setEnabled(True)
        if not self._busy and self._pending_result is not None:
            self.done(self._pending_result)

    def done(self, result):
        if self._busy:
            self._pending_result = result
            return
        super().done(result)
