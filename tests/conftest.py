"""Explicit native-API substitutes for GUI unit tests, never for self-tests."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def authorized_camera_api(monkeypatch):
    """Keep GUI worker tests camera-free on Mac while exercising the broker.

    Opt-in only: permission tests install their own pending/denied native API.
    The source and frozen self-tests run outside pytest and use the real bridge.
    """
    monkeypatch.setitem(sys.modules, "AVFoundation", SimpleNamespace(
        AVCaptureDevice=SimpleNamespace(
            authorizationStatusForMediaType_=Mock(return_value=3),
            requestAccessForMediaType_completionHandler_=Mock(
                side_effect=AssertionError("A GUI unit test must not show a native permission prompt"))),
        AVMediaTypeVideo="video", AVAuthorizationStatusAuthorized=3,
        AVAuthorizationStatusDenied=2, AVAuthorizationStatusRestricted=1,
        AVAuthorizationStatusNotDetermined=0))
    yield
    from PySide6.QtWidgets import QApplication
    from shiboken6 import delete, isValid
    app = QApplication.instance()
    broker = getattr(app, "_camera_permission_broker", None)
    if broker is not None:
        if isValid(broker):
            broker._shutdown()
            delete(broker)
        del app._camera_permission_broker
