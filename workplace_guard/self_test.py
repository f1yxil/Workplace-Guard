"""Локальная диагностика установленного приложения без камеры и сети."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import tempfile
import time
from contextlib import contextmanager
from uuid import uuid4

import numpy as np

from . import config
from .detection import Detection, DetectorError
from .events import EventStore
from .identity import FaceIdentity, OwnerProfile, load_face_cascade
from .paths import resource_path, resolve_model_path, user_data_dir, report_destination
from .pose_validator import PoseValidator
from .security import SecurityDecision
from .settings import default_settings, validate_settings
from .settings import SettingsStore
from .notifications import check_backend
from .version import __version__
from .yolo_detector import YOLOPersonDetector


@contextmanager
def _temporary_check_directory(root: Path, prefix: str):
    """Clean only the allocated test directory, tolerating brief Windows locks.

    OneDrive/antivirus can keep an empty directory busy just after SQLite
    closes its WAL. Retry known transient errors briefly; permanent failures
    still fail self-test instead of silently leaving temporary resources.
    """
    temporary = tempfile.TemporaryDirectory(dir=root, prefix=prefix)
    try:
        yield temporary.name
    finally:
        for attempt in range(4):
            try:
                temporary.cleanup()
                break
            except OSError as error:
                if getattr(error, "winerror", None) not in {32, 145} or attempt == 3:
                    raise
                time.sleep(.05 * (attempt + 1))


def run_self_test(model: str, pose_model: str, report_path: str | Path | None = None) -> bool:
    """Run checks and return ``True`` only when all required checks pass."""
    lines: list[str] = []
    ok = True

    def check(name: str, callback):
        nonlocal ok
        try:
            message = callback()
            lines.append(f"PASS: {name}" + (f" — {message}" if message else ""))
        except Exception as error:
            lines.append(f"FAIL: {name} — {error}")
            ok = False

    check("config and settings", _check_settings)
    check("isolated settings write/read", _check_settings_roundtrip)
    check("system paths", _check_paths)
    check("local writable data directory", _check_writable_data)
    check("SQLite event journal", _check_sqlite)
    check("core modules", _check_modules)
    check("notification backend", check_backend)
    check("protection safety policy", _check_protection)
    check("owner tracking continuity", _check_continuity)
    check("person model", lambda: _check_yolo(model))
    check("pose model", lambda: _check_pose(pose_model))
    check("owner profile storage", _check_profile)
    check("Haar face detection asset", _check_haar)
    check("YuNet and SFace models", _check_face_models)
    lines.append(f"INFO: Workplace Guard {__version__}; camera was not opened; processing remains local")
    for line in lines:
        print(line)
    if report_path:
        try:
            _write_report(report_path, lines)
        except (OSError, ValueError) as error:
            print(f"FAIL: self-test report — не удалось сохранить отчёт: {error}")
            ok = False
    return ok


def _check_settings():
    # SettingsStore.load() recovers corrupt JSON and writes a backup. Diagnostics
    # must instead report the corruption and leave every existing file untouched.
    values = default_settings()
    cli_path = user_data_dir() / "config.json"
    if cli_path.exists():
        config.load_config(cli_path)
    path = user_data_dir() / "settings.json"
    if path.exists():
        try:
            with path.open(encoding="utf-8-sig") as stream:
                values = validate_settings(json.load(stream))
        except (OSError, ValueError, TypeError) as error:
            raise RuntimeError(f"настройки повреждены или недоступны: {path}: {error}") from error
    return f"{len(values)} validated parameters"


def _check_settings_roundtrip():
    root = user_data_dir()
    root.mkdir(parents=True, exist_ok=True)
    # Keep the check isolated without creating a directory that a cloud-sync
    # provider may briefly keep locked while the test is finishing.  A unique
    # file in the already writable application data directory is enough: the
    # atomic SettingsStore write still exercises the real replace path, and we
    # remove both the target and any interrupted temporary file below.
    path = root / f".self-test-settings-{uuid4().hex}.json"
    store = SettingsStore(path)
    try:
        store.save({"setup_complete": True, "adaptive_performance": True})
        values = store.load()
        if not values["setup_complete"] or not values["adaptive_performance"]:
            raise RuntimeError("изолированные настройки не прочитаны")
    finally:
        path.unlink(missing_ok=True)
        for temporary in path.parent.glob(f".{path.name}.*.tmp"):
            temporary.unlink(missing_ok=True)
    return "isolated atomic settings write/read passed"


def _check_paths():
    defaults = resource_path("config/defaults.json")
    if not defaults.is_file():
        raise RuntimeError(f"встроенный defaults.json не найден: {defaults}")
    models_root = resolve_model_path("models")
    if not models_root.is_dir():
        raise RuntimeError(f"каталог моделей не найден: {models_root}")
    return f"resources={defaults.parent}; models={models_root}"


def _check_writable_data():
    root = user_data_dir()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=root, prefix="self-test-", delete=True):
        pass
    return str(root)


def _check_sqlite():
    root = user_data_dir()
    root.mkdir(parents=True, exist_ok=True)
    # Never open the user's real journal for a write test, even briefly.
    with _temporary_check_directory(root, "self-test-sqlite-") as directory:
        store = EventStore(Path(directory) / "events.sqlite3")
        decision = SecurityDecision("UNKNOWN", "self-test", 0, None, None)
        store.append("self_test", decision)
        rows = store.query(event_type="self_test", limit=5)
        if len(rows) != 1 or rows[0]["reason"] != "self-test":
            raise RuntimeError("тестовая запись не прочитана")
        store.clear()
        if store.query():
            raise RuntimeError("тестовая запись не удалена")
    return "isolated temporary database: schema, write, query and clear passed"


def _check_modules():
    import workplace_guard.camera  # noqa: F401
    import workplace_guard.gui  # noqa: F401
    import workplace_guard.pipeline  # noqa: F401
    import workplace_guard.worker  # noqa: F401
    import workplace_guard.performance  # noqa: F401
    import workplace_guard.session  # noqa: F401
    import workplace_guard.gui.diagnostics  # noqa: F401
    import workplace_guard.gui.tasks  # noqa: F401
    import workplace_guard.gui.protection  # noqa: F401
    import workplace_guard.gui.permissions  # noqa: F401
    if sys.platform == "darwin":
        _check_macos_camera_authorization_bridge()
        _check_torchvision_operators()
    return "camera, pipeline, worker, GUI, diagnostics and task imports passed"


def _check_macos_camera_authorization_bridge():
    """Validate the frozen native bridge without prompting or opening a camera."""
    import AVFoundation
    device = AVFoundation.AVCaptureDevice
    for name in ("authorizationStatusForMediaType_", "requestAccessForMediaType_completionHandler_"):
        if not callable(getattr(device, name, None)):
            raise RuntimeError(f"AVFoundation camera authorization API missing: {name}")
    for name in ("AVMediaTypeVideo", "AVAuthorizationStatusAuthorized", "AVAuthorizationStatusDenied",
                 "AVAuthorizationStatusRestricted", "AVAuthorizationStatusNotDetermined"):
        if getattr(AVFoundation, name, None) is None:
            raise RuntimeError(f"AVFoundation camera authorization constant missing: {name}")
    return "native AVFoundation bridge loaded; no permission request or camera access"


def _check_torchvision_operators():
    """Exercise the native operator bundled on Mac, not just a Python import."""
    import torch
    from torchvision.ops import nms
    boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]])
    if nms(boxes, torch.tensor([.9, .8]), .5).tolist() != [0]:
        raise RuntimeError("torchvision native NMS returned an unexpected result")
    return "torchvision native CPU NMS passed"


def _check_protection():
    """Camera-free dry run; no lookup of a native lock API is performed."""
    from .protection import ProtectionConfig, ProtectionManager
    if default_settings()["protection_enabled"] is not False:
        raise RuntimeError("Активная защита должна быть выключена по умолчанию")
    def forbidden(*args):
        raise RuntimeError("Self-test must never perform a native protection action")
    manager = ProtectionManager(ProtectionConfig(enabled=True, mode="windows_lock"),
                                show_warning=forbidden, lock_session=forbidden, dry_run=True)
    for index in range(30):
        at = index * .3
        result = manager.apply({"at": at, "frame_at": at, "state": "UNKNOWN",
            "kind": "UNCERTAIN", "confirmed": True, "incident_id": "self-test",
            "camera_ready": True, "models_ready": True, "tracks": []})
        if result.action != "none" or result.performed:
            raise RuntimeError("UNKNOWN не должен вызывать защитное действие")
    return "default off; UNKNOWN rejected; dry-run only; no OS action performed"


def _check_yolo(model: str):
    import torch
    torch.set_num_threads(2)
    path = resolve_model_path(model)
    if not path.is_file():
        raise DetectorError(f"локальные веса отсутствуют: {path}")
    detector = YOLOPersonDetector(model_path=model, device="cpu", imgsz=320)
    detector.detect(np.zeros((256, 320, 3), dtype=np.uint8))
    return f"{path.name}, CPU inference"


def _check_pose(pose_model: str):
    path = resolve_model_path(pose_model)
    if not path.is_file():
        raise DetectorError(f"локальные веса отсутствуют: {path}")
    PoseValidator(model_path=pose_model, device="cpu", imgsz=256).validate(
        np.zeros((256, 320, 3), dtype=np.uint8), Detection((0, 0, 320, 256), 0.5))
    return f"{path.name}, CPU inference"


def _check_profile():
    profile = OwnerProfile(user_data_dir() / "owner")
    present = profile.exists
    if present:
        profile.load()  # Read-only integrity check; no reset or enrollment.
    root = user_data_dir()
    root.mkdir(parents=True, exist_ok=True)
    with _temporary_check_directory(root, "self-test-profile-") as directory:
        temporary_profile = OwnerProfile(Path(directory))
        samples = []
        for index in range(3):
            sample = np.ones(128, dtype=np.float32)
            sample[index] += 3  # Distinct synthetic samples, not near duplicates.
            samples.append(sample)
        temporary_profile.enroll(samples)
        restored = temporary_profile.load()
        if restored is None or restored.shape != (3, 128):
            raise RuntimeError("не удалось прочитать тестовый профиль")
        temporary_profile.delete()
        if temporary_profile.exists:
            raise RuntimeError("не удалось удалить тестовый профиль")
    state = "existing profile validated" if present else "profile not registered (normal on first run)"
    return f"{state}; isolated storage roundtrip passed"


def _check_haar():
    cascade = load_face_cascade()
    cascade.detectMultiScale(np.zeros((128, 128), dtype=np.uint8))
    return "bundled XML loaded; CPU inference passed"


def _check_face_models():
    identity = FaceIdentity(OwnerProfile(user_data_dir() / "owner"))
    return identity.self_test_models()


def _check_continuity():
    from .identity_continuity import TrackContinuity, ContinuityConfig
    frame = np.full((180, 160, 3), 100, dtype=np.uint8)
    state = TrackContinuity(1, 1, config=ContinuityConfig())
    state.observe(frame, (0, 0, 160, 180), now=1., frame_at=1., track_id=1, identity_epoch=1,
                  face_confirmed=True, face_checked_at=1., face_outcome="owner_match")
    continued = state.observe(frame, (0, 0, 160, 180), now=1.2, frame_at=1.2,
                             track_id=1, identity_epoch=1)
    replacement = state.observe(frame, (0, 0, 160, 180), now=1.3, frame_at=1.3,
                               track_id=2, identity_epoch=1)
    if not continued.owner_authorized or replacement.owner_authorized:
        raise RuntimeError("Continuity safety contract failed")
    return "bounded face-anchored continuity; replacement not authorized; no camera or OS action"


def _write_report(report_path: str | Path, lines: list[str]) -> None:
    destination = report_destination(report_path, ".txt")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("Workplace Guard self-test\n" + "\n".join(lines) + "\n", encoding="utf-8")
