"""Separate physical capture, parent delivery and diagnostic report metadata."""
import json
import time
import pytest
from workplace_guard.settings import defaults
from workplace_guard.worker import VisionWorker
from workplace_guard.gui.diagnostics import _recent_identity_checks


@pytest.mark.parametrize("native", [30., None, float("nan")])
def test_card_uses_physical_window_when_available_without_hiding_delivery(native):
    worker = VisionWorker(defaults())
    worker._camera_available = True
    worker._camera_info["native_fps_window"] = native
    now = time.monotonic()
    worker._capture_times.extend([now-1., now-.5])
    metrics = worker.metrics()
    if native == 30.:
        assert metrics["camera_fps"] == 30.
        assert metrics["camera_delivery_fps"] < 2
    else:
        assert metrics["camera_fps"] == metrics["camera_delivery_fps"]
    worker._camera_available = False
    assert worker.metrics()["camera_fps"] == worker.metrics()["camera_delivery_fps"] == 0


def test_copied_gui_report_keeps_timeline_camera_context_but_no_private_payload(tmp_path):
    path = tmp_path / "timeline.jsonl"
    path.write_text(json.dumps({"timestamp": "2026-10-25T00:00:00+03:00",
        "record_type": "state_transition", "track_id": 2, "owner_basis": "OWNER_TRACK_CONTINUITY",
        "camera_native_fps": 30., "camera_delivery_fps": 27.,
        "camera_mode": {"backend": "DSHOW", "width": 1920, "height": 1080, "fps": 30, "fourcc": "MJPG"},
        "camera_controls": {"image_controls": {"exposure": -5., "gain": 43., "embedding": "PRIVATE"}, "read_only": True},
        "quality_metrics": {"head_roll_degrees": 4., "head_yaw_proxy": .1, "image": "PRIVATE"},
        "embedding": "PRIVATE", "frame": "PRIVATE"}) + "\n", encoding="utf-8")
    row, = _recent_identity_checks(path)
    assert row["camera_native_fps"] == 30. and row["camera_delivery_fps"] == 27.
    assert row["camera_controls"]["image_controls"]["exposure"] == -5.
    assert row["record_type"] == "state_transition"
    assert row["head_pose"]["roll_degrees"] == 4.
    assert "PRIVATE" not in json.dumps(row)
