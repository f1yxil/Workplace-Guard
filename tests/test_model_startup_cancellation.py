"""Stop during model preparation must not start or announce later stages."""
import multiprocessing
import os
from pathlib import Path
import threading
import time
from unittest.mock import Mock

import pytest

from workplace_guard.detection import DetectorError
from workplace_guard.identity import FaceIdentity
from workplace_guard.pipeline import MonitoringPipeline
from workplace_guard.settings import defaults
from workplace_guard.worker import VisionWorker
from workplace_guard.yolo_detector import YOLOPersonDetector


def test_worker_already_stopped_skips_camera_and_model_construction():
    camera, pipeline = Mock(), Mock()
    worker = VisionWorker(defaults(), camera_factory=camera, pipeline_factory=pipeline)
    worker.request_stop(reason="app_exit")
    worker.run()
    camera.assert_not_called()
    pipeline.assert_not_called()
    assert worker.metrics()["processed_frames"] == 0


def test_stop_while_yolo_warms_skips_owner_preparation_and_ready_signal():
    stopped = threading.Event()
    detector = Mock(spec=YOLOPersonDetector)
    detector._warmed = False
    detector.warmup.side_effect = stopped.set
    identity = Mock(spec=FaceIdentity)
    identity.profile = Mock(exists=True)
    pipeline = MonitoringPipeline(defaults(), detector=detector, tracker=Mock(),
                                  identity=identity, events=Mock(), snapshots=Mock())
    stages = []
    pipeline.prepare_analysis(cancelled=stopped.is_set, progress=stages.append)
    detector.warmup.assert_called_once()
    identity.validate_models.assert_not_called()
    identity.warmup.assert_not_called()
    assert stages == ["yolo_preparing"]


def test_stop_during_owner_validation_skips_owner_warmup():
    stopped = threading.Event()
    identity = Mock(spec=FaceIdentity)
    identity.profile = Mock(exists=True)
    identity.validate_models.side_effect = stopped.set
    pipeline = MonitoringPipeline(defaults(), detector=Mock(), tracker=Mock(),
                                  identity=identity, events=Mock(), snapshots=Mock())
    stages = []
    pipeline.prepare_analysis(cancelled=stopped.is_set, progress=stages.append)
    identity.validate_models.assert_called_once()
    identity.warmup.assert_not_called()
    assert stages == ["identity_preparing"]


def _simulated_model_process(connection, stop, settings):
    """Real spawned child; stand in for a native operation that ignores Stop."""
    directory = Path(os.environ["WG_TEST_MODEL_STARTUP_DIR"])
    connection.send(("stage", "yolo_loading"))
    try:
        if connection.recv() != ("continue", None):
            return
        (directory / "entered").write_text(str(os.getpid()), encoding="ascii")
        if (directory / "fail").exists():
            connection.send(("error", "damaged test weights"))
            return
        if not (directory / "restart").exists():
            time.sleep(6)
            connection.send(("error", "native call was allowed to finish"))
            return
        connection.send(("ready", 2))
        while not stop.wait(.1):
            if connection.poll() and connection.recv()[0] == "close":
                break
    except (EOFError, OSError):
        pass
    finally:
        connection.close()


def test_blocked_native_loading_can_be_cancelled_reaped_and_restarted(tmp_path, monkeypatch):
    from workplace_guard import yolo_runtime

    monkeypatch.setenv("WG_TEST_MODEL_STARTUP_DIR", str(tmp_path))
    monkeypatch.setattr(yolo_runtime, "_model_process", _simulated_model_process)
    marker = tmp_path / "entered"
    stop_seen = []
    def cancelled():
        if not marker.exists():
            return False
        if not stop_seen:
            stop_seen.append(time.monotonic())
        return True
    stages = []
    process_record = {}
    with pytest.raises(yolo_runtime.ModelStartupCancelled):
        yolo_runtime.ModelRuntime(defaults(), cancelled, stages.append, process_record=process_record)
    assert stages == ["yolo_loading"]
    assert time.monotonic() - stop_seen[0] < 3
    first_pid = int(marker.read_text(encoding="ascii"))
    assert process_record["pid"] == first_pid
    assert process_record["exit_confirmed"] and process_record["forced"]
    assert process_record["exit_code"] != 0
    assert first_pid not in {p.pid for p in multiprocessing.active_children()}

    (tmp_path / "restart").touch()
    runtime = yolo_runtime.ModelRuntime(defaults(), lambda: False, stages.append)
    second_pid = int(marker.read_text(encoding="ascii"))
    try:
        assert second_pid in {p.pid for p in multiprocessing.active_children()}
    finally:
        runtime.close()
    assert runtime.process_status() == {"pid": second_pid, "state": "exited", "forced": False,
                                        "exit_confirmed": True, "exit_code": 0}
    assert second_pid not in {p.pid for p in multiprocessing.active_children()}


def test_native_model_load_failure_still_reaches_caller(tmp_path, monkeypatch):
    from workplace_guard import yolo_runtime

    (tmp_path / "fail").touch()
    monkeypatch.setenv("WG_TEST_MODEL_STARTUP_DIR", str(tmp_path))
    monkeypatch.setattr(yolo_runtime, "_model_process", _simulated_model_process)
    with pytest.raises(DetectorError, match="damaged test weights"):
        yolo_runtime.ModelRuntime(defaults(), lambda: False, lambda stage: None)
    pid = int((tmp_path / "entered").read_text(encoding="ascii"))
    assert pid not in {p.pid for p in multiprocessing.active_children()}


def test_exit_before_stage_is_authorized_never_enters_native_load(tmp_path, monkeypatch):
    from workplace_guard import yolo_runtime

    monkeypatch.setenv("WG_TEST_MODEL_STARTUP_DIR", str(tmp_path))
    monkeypatch.setattr(yolo_runtime, "_model_process", _simulated_model_process)
    stopped = threading.Event()
    def on_stage(stage):
        assert stage == "yolo_loading"
        stopped.set()
    with pytest.raises(yolo_runtime.ModelStartupCancelled):
        yolo_runtime.ModelRuntime(defaults(), stopped.is_set, on_stage)
    assert stopped.is_set()
    assert not (tmp_path / "entered").exists()
