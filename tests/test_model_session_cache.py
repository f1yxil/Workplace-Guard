from unittest.mock import Mock

from workplace_guard.pipeline import MonitoringPipeline
from workplace_guard.settings import defaults


def test_pose_model_reused_but_person_and_security_histories_start_fresh(monkeypatch, tmp_path):
    import workplace_guard.pipeline as module
    path = tmp_path / "pose.pt"
    path.write_bytes(b"model")
    monkeypatch.setattr(module, "resolve_model_path", lambda _: path)
    factory = Mock(side_effect=lambda *args: Mock())
    monkeypatch.setattr(module, "PoseValidator", factory)
    cache = {}
    def pipeline():
        return MonitoringPipeline(defaults(), model_cache=cache, detector=Mock(),
                                  identity=Mock(), events=Mock(), snapshots=Mock())
    first, second = pipeline(), pipeline()
    assert first.tracker is not second.tracker
    assert first.security is not second.security
    assert first.tracker.pose_validator is second.tracker.pose_validator
    factory.assert_called_once()
