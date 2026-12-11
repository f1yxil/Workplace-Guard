"""Native macOS contracts with AVFoundation substitutes and a real Qt loop.

These checks cover cancellation and thread delivery, not TCC on a physical Mac.
"""
import logging
import os
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest
from PySide6.QtCore import QObject, QThread
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from shiboken6 import delete

from workplace_guard.gui import permissions
from workplace_guard.platforms import get_platform


APP = None


@pytest.fixture
def permission_request(monkeypatch):
    global APP
    APP = QApplication.instance() or QApplication([])
    existing = getattr(APP, "_camera_permission_broker", None)
    if existing is not None:
        existing._shutdown()
        delete(existing)
        del APP._camera_permission_broker
    native = SimpleNamespace(
        authorizationStatusForMediaType_=Mock(return_value=0),
        requestAccessForMediaType_completionHandler_=Mock(),
    )
    monkeypatch.setitem(sys.modules, "AVFoundation", SimpleNamespace(
        AVCaptureDevice=native, AVMediaTypeVideo="video",
        AVAuthorizationStatusNotDetermined=0, AVAuthorizationStatusRestricted=1,
        AVAuthorizationStatusDenied=2, AVAuthorizationStatusAuthorized=3,
    ))
    monkeypatch.setattr(sys, "platform", "darwin")
    context, allow, deny = QObject(), Mock(), Mock()
    yield native, context, allow, deny
    broker = getattr(APP, "_camera_permission_broker", None)
    if broker is not None:
        broker._shutdown()
        delete(broker)
        del APP._camera_permission_broker
    APP.processEvents()


def wait_for(predicate):
    deadline = time.monotonic() + 1.5
    while not predicate() and time.monotonic() < deadline:
        APP.processEvents()
        QTest.qWait(2)
    assert predicate()


def finish(native, granted=True):
    native.requestAccessForMediaType_completionHandler_.call_args.args[1](granted)
    broker = APP._camera_permission_broker
    wait_for(lambda: not broker._timer.isActive())


def test_late_permission_grant_cannot_start_camera_after_stop(permission_request):
    native, context, allow, deny = permission_request
    permissions.ensure_camera_permission(context, allow, deny)
    permissions.cancel_camera_permission(context)
    finish(native)
    allow.assert_not_called()
    deny.assert_not_called()
    assert not context._camera_permission_pending
    assert not APP._camera_permission_broker._requests


def test_new_start_reuses_pending_prompt_but_never_cancelled_callbacks(permission_request):
    native, context, old_allow, old_deny = permission_request
    permissions.ensure_camera_permission(context, old_allow, old_deny)
    permissions.cancel_camera_permission(context)
    allow, deny = Mock(), Mock()
    permissions.ensure_camera_permission(context, allow, deny)
    assert native.requestAccessForMediaType_completionHandler_.call_count == 1
    finish(native)
    allow.assert_called_once()
    old_allow.assert_not_called()
    old_deny.assert_not_called()
    deny.assert_not_called()


def test_two_windows_share_one_native_prompt_and_cancel_independently(permission_request):
    native, first, first_allow, first_deny = permission_request
    second, second_allow, second_deny = QObject(), Mock(), Mock()
    permissions.ensure_camera_permission(first, first_allow, first_deny)
    permissions.ensure_camera_permission(second, second_allow, second_deny)
    permissions.cancel_camera_permission(first)
    finish(native)
    assert native.requestAccessForMediaType_completionHandler_.call_count == 1
    assert native.authorizationStatusForMediaType_.call_count == 1
    first_allow.assert_not_called()
    first_deny.assert_not_called()
    second_allow.assert_called_once()
    second_deny.assert_not_called()


@pytest.mark.parametrize("flag", ["_closed", "_closing"])
@pytest.mark.parametrize("granted", [True, False])
def test_closed_context_ignores_both_permission_outcomes(permission_request, flag, granted):
    native, context, allow, deny = permission_request
    permissions.ensure_camera_permission(context, allow, deny)
    setattr(context, flag, True)
    finish(native, granted)
    allow.assert_not_called()
    deny.assert_not_called()
    assert not context._camera_permission_pending


def test_wizard_leaving_preview_page_invalidates_request(permission_request):
    native, context, allow, deny = permission_request
    page = [2]
    permissions.ensure_camera_permission(context, allow, deny, still_requested=lambda: page[0] == 2)
    page[0] = 1
    finish(native)
    allow.assert_not_called()
    deny.assert_not_called()


def test_destroyed_qobject_cannot_receive_late_native_callback(permission_request):
    native, context, allow, deny = permission_request
    permissions.ensure_camera_permission(context, allow, deny)
    delete(context)
    finish(native)
    allow.assert_not_called()
    deny.assert_not_called()
    assert not APP._camera_permission_broker._requests


@pytest.mark.parametrize("method", ["authorizationStatusForMediaType_", "requestAccessForMediaType_completionHandler_"])
def test_native_permission_error_is_reported_and_does_not_start_camera(permission_request, method, caplog):
    native, context, allow, deny = permission_request
    getattr(native, method).side_effect = RuntimeError("native authorization unavailable")
    with caplog.at_level(logging.ERROR, logger=permissions.__name__):
        permissions.ensure_camera_permission(context, allow, deny)
    allow.assert_not_called()
    deny.assert_called_once()
    assert "native authorization unavailable" in caplog.text
    assert not context._camera_permission_pending
    assert not APP._camera_permission_broker._timer.isActive()


def test_missing_native_bridge_denies_without_opening_camera(permission_request, monkeypatch):
    native, context, allow, deny = permission_request
    monkeypatch.setitem(sys.modules, "AVFoundation", None)
    permissions.ensure_camera_permission(context, allow, deny)
    allow.assert_not_called()
    deny.assert_called_once()
    native.requestAccessForMediaType_completionHandler_.assert_not_called()


@pytest.mark.parametrize("status,allowed", [(3, True), (2, False), (1, False), (999, False)])
def test_native_known_status_never_requests_another_prompt(permission_request, status, allowed):
    native, context, allow, deny = permission_request
    native.authorizationStatusForMediaType_.return_value = status
    permissions.ensure_camera_permission(context, allow, deny)
    assert allow.call_count == int(allowed)
    assert deny.call_count == int(not allowed)
    native.requestAccessForMediaType_completionHandler_.assert_not_called()
    assert not context._camera_permission_pending


def test_background_completion_delivers_only_on_gui_thread(permission_request):
    native, context, _, deny = permission_request
    deliveries = []
    permissions.ensure_camera_permission(context, lambda: deliveries.append(QThread.currentThread()), deny)
    callback = native.requestAccessForMediaType_completionHandler_.call_args.args[1]
    worker = threading.Thread(target=callback, args=(True,))
    worker.start()
    worker.join(timeout=1)
    assert not worker.is_alive()
    assert deliveries == []
    wait_for(lambda: bool(deliveries))
    assert deliveries == [APP.thread()]
    deny.assert_not_called()


def test_duplicate_native_completion_first_result_wins(permission_request):
    native, context, allow, deny = permission_request
    permissions.ensure_camera_permission(context, allow, deny)
    callback = native.requestAccessForMediaType_completionHandler_.call_args.args[1]
    callback(True)
    callback(False)
    wait_for(lambda: allow.called)
    callback(True)
    APP.processEvents()
    allow.assert_called_once()
    deny.assert_not_called()


def test_old_callback_cannot_complete_a_new_request(permission_request):
    native, context, allow, deny = permission_request
    permissions.ensure_camera_permission(context, allow, deny)
    old_callback = native.requestAccessForMediaType_completionHandler_.call_args.args[1]
    finish(native, False)
    deny.assert_called_once()
    permissions.ensure_camera_permission(context, allow, deny)
    old_callback(True)
    APP.processEvents()
    allow.assert_not_called()
    assert context._camera_permission_pending
    finish(native, True)
    allow.assert_called_once()


def test_native_request_error_discards_late_callback(permission_request):
    native, context, allow, deny = permission_request
    captured = []
    def raises(media_type, callback):
        captured.append(callback)
        raise RuntimeError("native failed after retaining completion")
    native.requestAccessForMediaType_completionHandler_.side_effect = raises
    permissions.ensure_camera_permission(context, allow, deny)
    captured[0](True)
    APP.processEvents()
    allow.assert_not_called()
    deny.assert_called_once()
    assert not context._camera_permission_pending


def test_quit_discards_pending_intents_and_native_callback_has_no_qt_reference(permission_request):
    native, context, allow, deny = permission_request
    permissions.ensure_camera_permission(context, allow, deny)
    callback = native.requestAccessForMediaType_completionHandler_.call_args.args[1]
    broker = APP._camera_permission_broker
    broker._shutdown()
    delete(broker)
    del APP._camera_permission_broker
    worker = threading.Thread(target=callback, args=(True,))
    worker.start()
    worker.join(timeout=1)
    assert not worker.is_alive()
    allow.assert_not_called()
    deny.assert_not_called()
    assert not context._camera_permission_pending


def test_requests_from_background_thread_are_rejected_before_native_api(permission_request):
    native, context, allow, deny = permission_request
    errors = []
    def request():
        try:
            permissions.ensure_camera_permission(context, allow, deny)
        except RuntimeError as error:
            errors.append(str(error))
    worker = threading.Thread(target=request)
    worker.start()
    worker.join(timeout=1)
    assert errors == ["Camera permission must be requested on the Qt GUI thread"]
    native.authorizationStatusForMediaType_.assert_not_called()
    allow.assert_not_called()
    deny.assert_not_called()


def test_windows_does_not_import_native_macos_bridge(permission_request, monkeypatch):
    native, context, allow, deny = permission_request
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "AVFoundation", None)
    permissions.ensure_camera_permission(context, allow, deny)
    allow.assert_called_once()
    deny.assert_not_called()
    assert not hasattr(APP, "_camera_permission_broker")


def test_permission_delivery_clears_all_pending_intents_before_callback(permission_request):
    native, first, _, first_deny = permission_request
    second, second_allow, second_deny = QObject(), Mock(), Mock()
    observed = []
    def first_allow():
        observed.append((first._camera_permission_pending, second._camera_permission_pending,
                         second._camera_permission_request))
    permissions.ensure_camera_permission(first, first_allow, first_deny)
    permissions.ensure_camera_permission(second, second_allow, second_deny)
    finish(native)
    assert observed == [(False, False, None)]
    second_allow.assert_called_once()


def test_permission_callback_can_cancel_another_queued_window(permission_request):
    native, first, _, first_deny = permission_request
    second, second_allow, second_deny = QObject(), Mock(), Mock()
    permissions.ensure_camera_permission(first, lambda: permissions.cancel_camera_permission(second), first_deny)
    permissions.ensure_camera_permission(second, second_allow, second_deny)
    finish(native)
    second_allow.assert_not_called()
    second_deny.assert_not_called()
    assert not second._camera_permission_pending
    assert second._camera_permission_delivery_token is None


def test_permission_callback_new_start_replaces_another_queued_intent(permission_request):
    native, first, _, first_deny = permission_request
    second, old_allow, old_deny, new_allow, new_deny = QObject(), Mock(), Mock(), Mock(), Mock()
    permissions.ensure_camera_permission(first,
        lambda: permissions.ensure_camera_permission(second, new_allow, new_deny), first_deny)
    permissions.ensure_camera_permission(second, old_allow, old_deny)
    native.requestAccessForMediaType_completionHandler_.call_args.args[1](True)
    # The first delivery intentionally starts a fresh native request. Poll just
    # once here, because waiting for its result would wait for the second reply.
    APP._camera_permission_broker._poll()
    old_allow.assert_not_called()
    old_deny.assert_not_called()
    new_allow.assert_not_called()
    assert second._camera_permission_pending
    assert native.requestAccessForMediaType_completionHandler_.call_count == 2
    finish(native, True)
    new_allow.assert_called_once()
    new_deny.assert_not_called()


def test_permission_callback_quit_suppresses_remaining_deliveries(permission_request):
    native, first, _, first_deny = permission_request
    second, second_allow, second_deny = QObject(), Mock(), Mock()
    permissions.ensure_camera_permission(first, lambda: APP._camera_permission_broker._shutdown(), first_deny)
    permissions.ensure_camera_permission(second, second_allow, second_deny)
    finish(native)
    second_allow.assert_not_called()
    second_deny.assert_not_called()
    assert not second._camera_permission_pending
    assert second._camera_permission_request is None
    assert second._camera_permission_delivery_token is None


def test_permission_callback_destroyed_broker_suppresses_remaining_deliveries(permission_request):
    native, first, _, first_deny = permission_request
    second, second_allow, second_deny = QObject(), Mock(), Mock()
    def destroy_broker():
        broker = APP._camera_permission_broker
        del APP._camera_permission_broker
        delete(broker)
    permissions.ensure_camera_permission(first, destroy_broker, first_deny)
    permissions.ensure_camera_permission(second, second_allow, second_deny)
    native.requestAccessForMediaType_completionHandler_.call_args.args[1](True)
    broker = APP._camera_permission_broker
    broker._poll()
    second_allow.assert_not_called()
    second_deny.assert_not_called()
    assert not second._camera_permission_pending


def test_permission_receiver_exception_cannot_strand_other_windows(permission_request, monkeypatch, caplog):
    native, first, _, first_deny = permission_request
    second, second_allow, second_deny = QObject(), Mock(), Mock()
    hook = Mock()
    monkeypatch.setattr(permissions.sys, "excepthook", hook)
    failure = RuntimeError("receiver failed")
    permissions.ensure_camera_permission(first, Mock(side_effect=failure), first_deny)
    permissions.ensure_camera_permission(second, second_allow, second_deny)
    with caplog.at_level(logging.ERROR, logger=permissions.__name__):
        finish(native)
    second_allow.assert_called_once()
    second_deny.assert_not_called()
    assert not first._camera_permission_pending and not second._camera_permission_pending
    assert not APP._camera_permission_broker._requests
    assert hook.call_args.args[:2] == (RuntimeError, failure)
    assert "Camera permission receiver failed" in caplog.text


def test_metadata_dedup_does_not_reindex_native_devices(monkeypatch):
    first = SimpleNamespace(localizedName=lambda: "Built-in", uniqueID=lambda: "first")
    second = SimpleNamespace(localizedName=lambda: "USB", uniqueID=lambda: "second")
    api = SimpleNamespace(devicesWithMediaType_=Mock(side_effect=[[first], [first, second]]))
    monkeypatch.setitem(sys.modules, "AVFoundation", SimpleNamespace(
        AVCaptureDevice=api, AVMediaTypeVideo="video", AVMediaTypeMuxed="muxed"))
    devices = get_platform("darwin").camera_devices()
    assert [row["index"] for row in devices] == [0, 2]
    assert devices[1]["backend_indices"]["avfoundation"] == 2
    assert len({row["device_id"] for row in devices}) == 2


def test_missing_native_ids_do_not_merge_distinct_cameras(monkeypatch):
    camera = SimpleNamespace(localizedName=lambda: None, uniqueID=lambda: None)
    api = SimpleNamespace(devicesWithMediaType_=Mock(side_effect=[[camera, camera], []]))
    monkeypatch.setitem(sys.modules, "AVFoundation", SimpleNamespace(
        AVCaptureDevice=api, AVMediaTypeVideo="video", AVMediaTypeMuxed="muxed"))
    devices = get_platform("darwin").camera_devices()
    assert [row["index"] for row in devices] == [0, 1]
    assert all(row["device_id"] == "" for row in devices)
    assert devices[1]["name"] == "Камера 1"


def test_empty_native_metadata_can_be_nil_without_crashing_camera_selection(monkeypatch):
    api = SimpleNamespace(devicesWithMediaType_=Mock(return_value=None))
    monkeypatch.setitem(sys.modules, "AVFoundation", SimpleNamespace(
        AVCaptureDevice=api, AVMediaTypeVideo="video", AVMediaTypeMuxed="muxed"))
    assert get_platform("darwin").camera_devices() == []


def test_unplugged_device_metadata_cannot_hide_other_cameras_or_shift_indices(monkeypatch, caplog):
    disconnected = SimpleNamespace(uniqueID=Mock(side_effect=RuntimeError("PRIVATE_NATIVE_DEVICE_NAME")))
    camera = SimpleNamespace(localizedName=lambda: "USB", uniqueID=lambda: "camera-id")
    api = SimpleNamespace(devicesWithMediaType_=Mock(side_effect=[[disconnected, camera], []]))
    monkeypatch.setitem(sys.modules, "AVFoundation", SimpleNamespace(
        AVCaptureDevice=api, AVMediaTypeVideo="video", AVMediaTypeMuxed="muxed"))
    devices = get_platform("darwin").camera_devices()
    assert len(devices) == 1 and devices[0]["backend_indices"] == {"avfoundation": 1}
    assert "metadata skipped" in caplog.text and "PRIVATE_NATIVE_DEVICE_NAME" not in caplog.text




def test_ordinary_start_after_quit_cannot_revive_permission_broker(permission_request):
    native, context, allow, deny = permission_request
    permissions.ensure_camera_permission(context, allow, deny)
    broker = APP._camera_permission_broker
    broker._shutdown()
    permissions.ensure_camera_permission(context, allow, deny)
    native.requestAccessForMediaType_completionHandler_.call_args.args[1](True)
    APP.processEvents()
    allow.assert_not_called()
    deny.assert_not_called()
    assert broker._closed and not broker._timer.isActive()
    assert not context._camera_permission_pending
    assert native.requestAccessForMediaType_completionHandler_.call_count == 1


def test_explicit_permission_session_cannot_restart_broker_within_quitting_loop(permission_request):
    from PySide6.QtCore import QTimer
    native, context, allow, deny = permission_request
    permissions.ensure_camera_permission(context, allow, deny)
    original = APP._camera_permission_broker
    original._shutdown()
    errors = []
    def nested_prepare():
        try:
            permissions.prepare_camera_permission_session(APP)
        except RuntimeError as error:
            errors.append(str(error))
        finally:
            APP.quit()
    QTimer.singleShot(0, nested_prepare)
    APP.exec()
    assert errors == ["Camera permission session must start between Qt event loops"]
    assert APP._camera_permission_broker is original
    assert original._closed
    allow.assert_not_called()
    deny.assert_not_called()


def test_explicit_permission_session_rejects_worker_thread(permission_request):
    native, context, allow, deny = permission_request
    errors = []
    def prepare():
        try:
            permissions.prepare_camera_permission_session(APP)
        except RuntimeError as error:
            errors.append(str(error))
    thread = threading.Thread(target=prepare)
    thread.start()
    thread.join(timeout=1)
    assert errors == ["Camera permission session must start on the Qt GUI thread"]
    native.authorizationStatusForMediaType_.assert_not_called()
