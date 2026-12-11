"""Diagnostic scanning checks with simulated camera sessions."""

from unittest.mock import MagicMock, Mock

import cv2
import numpy as np
import pytest

import workplace_guard.diagnostics as diagnostics
from workplace_guard.camera import CameraError


def test_diagnostics_scan_every_pair_and_require_a_nonempty_frame(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    frame = np.zeros((16, 24, 3), dtype=np.uint8)
    outcomes = iter(
        [
            CameraError("failed to open"),
            frame,
            np.empty((0, 24, 3), dtype=np.uint8),
            cv2.error("failed to read"),
            frame,
            CameraError("timeout"),
        ]
    )
    sessions = []

    def make_camera(**options):
        outcome = next(outcomes)
        if isinstance(outcome, CameraError):
            raise outcome
        session = MagicMock()
        session.__enter__.return_value = session
        if isinstance(outcome, Exception):
            session.read.side_effect = outcome
        else:
            session.read.return_value = outcome
        sessions.append(session)
        return session

    factory = Mock(side_effect=make_camera)
    monkeypatch.setattr(diagnostics, "Camera", factory)
    monkeypatch.setattr(
        diagnostics, "get_camera_backends", Mock(return_value=("dshow", "msmf"))
    )

    results = diagnostics.diagnose_cameras(
        max_index=2, width=640, height=480, open_timeout=4, read_timeout=2
    )

    expected_pairs = [(index, backend) for index in range(3) for backend in ("dshow", "msmf")]
    assert [(result.index, result.backend) for result in results] == expected_pairs
    assert [result.opened for result in results] == [False, True, False, False, True, False]
    assert [(call.kwargs["index"], call.kwargs["backend"]) for call in factory.call_args_list] == expected_pairs
    for call in factory.call_args_list:
        assert call.kwargs["open_timeout"] == 4
        assert call.kwargs["read_timeout"] == 2
    for session in sessions:
        session.read.assert_called_once()
        session.__exit__.assert_called_once()
    output = capsys.readouterr().out
    assert "DSHOW" in output and "MSMF" in output
    assert "failed to open" in output and "failed to read" in output
    assert "24" in results[1].details and "16" in results[1].details
    assert "--camera-index 0 --camera-backend msmf" in output


def test_diagnostics_reject_a_negative_scan_limit() -> None:
    with pytest.raises(ValueError):
        diagnostics.diagnose_cameras(max_index=-1, width=640, height=480)


def test_diagnostics_release_current_camera_on_ctrl_c(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = MagicMock()
    session.__enter__.return_value = session
    session.read.side_effect = KeyboardInterrupt
    factory = Mock(return_value=session)
    monkeypatch.setattr(diagnostics, "Camera", factory)
    monkeypatch.setattr(
        diagnostics, "get_camera_backends", Mock(return_value=("dshow", "msmf"))
    )

    with pytest.raises(KeyboardInterrupt):
        diagnostics.diagnose_cameras(max_index=2, width=640, height=480)

    factory.assert_called_once()
    session.__exit__.assert_called_once()
