"""Native macOS camera authorization with cancellable Qt GUI intent.

AVFoundation completes on an arbitrary thread. Its callback writes only to a
small synchronized cell; an application-owned Qt timer delivers the result.
One native prompt is shared by all windows. Cancelling a window cancels its
intent, not the macOS dialog, and a late reply cannot reopen its camera.
"""
from __future__ import annotations

import logging
import sys
from threading import Lock
import weakref

from PySide6.QtCore import QObject, QThread, QTimer
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid


LOGGER = logging.getLogger(__name__)


def _requested(context, predicate=None):
    if isinstance(context, QObject) and not isValid(context):
        return False
    if getattr(context, "_closed", False) or getattr(context, "_closing", False):
        return False
    try:
        return predicate is None or bool(predicate())
    except (RuntimeError, AttributeError):
        # Qt objects referenced by a predicate may already have been deleted.
        return False


class _NativeResult:
    """The native block retains only this cell, never a Qt object or a window."""
    def __init__(self):
        self._lock = Lock()
        self._completed = False
        self._allowed = False

    def complete(self, allowed):
        with self._lock:
            if not self._completed:
                self._allowed = bool(allowed)
                self._completed = True

    def result(self):
        with self._lock:
            return self._completed, self._allowed


def _clear_intent(context):
    context._camera_permission_request = None
    context._camera_permission_pending = False
    context._camera_permission_native_token = None
    context._camera_permission_delivery_token = None


class _CameraPermissionBroker(QObject):
    """GUI-thread coordinator, parented to QApplication rather than a window."""
    def __init__(self, app):
        super().__init__(app)
        self._requests = {}
        self._result = None
        self._pending_native_result = None
        self._closed = False
        self._timer = QTimer(self)
        self._timer.setInterval(75)
        self._timer.timeout.connect(self._poll)
        app.aboutToQuit.connect(self._shutdown)

    def request(self, context, granted, denied, predicate):
        token = object()
        context._camera_permission_delivery_token = None
        context._camera_permission_request = (granted, denied, predicate)
        context._camera_permission_pending = True
        context._camera_permission_native_token = token
        try:
            reference = weakref.ref(context)
        except TypeError:
            # Plain Python contexts are supported by diagnostic callers/tests.
            reference = lambda: context
        self._requests[id(context)] = (reference, token)
        if self._closed:
            self._finish(False)
            return
        if self._result is not None:
            # A cancelled Start may be replaced while the same OS prompt is up.
            self._timer.start()
            return
        try:
            from AVFoundation import (
                AVCaptureDevice, AVMediaTypeVideo,
                AVAuthorizationStatusAuthorized, AVAuthorizationStatusDenied,
                AVAuthorizationStatusRestricted, AVAuthorizationStatusNotDetermined,
            )
            status = AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeVideo)
        except Exception:
            LOGGER.exception("Could not check native macOS camera authorization")
            self._finish(False)
            return
        if status == AVAuthorizationStatusAuthorized:
            self._finish(True)
        elif status in (AVAuthorizationStatusDenied, AVAuthorizationStatusRestricted):
            self._finish(False)
        elif status == AVAuthorizationStatusNotDetermined:
            result = _NativeResult()
            self._result = result
            self._timer.start()
            try:
                AVCaptureDevice.requestAccessForMediaType_completionHandler_(
                    AVMediaTypeVideo, result.complete)
            except Exception:
                LOGGER.exception("Could not request native macOS camera authorization")
                self._finish(False)
        else:
            LOGGER.warning("Unexpected macOS camera authorization status: %s", status)
            self._finish(False)

    def cancel(self, context):
        self._requests.pop(id(context), None)
        _clear_intent(context)
        if not self._requests:
            # Keep the outstanding native request, but do not poll an idle GUI.
            self._timer.stop()

    def _poll(self):
        for key, (reference, token) in list(self._requests.items()):
            context = reference()
            if context is None or not _requested(context):
                self._requests.pop(key, None)
                if context is not None and getattr(context, "_camera_permission_native_token", None) is token:
                    _clear_intent(context)
        if not self._requests:
            self._timer.stop()
            return
        if self._result is not None:
            completed, allowed = self._result.result()
            if completed:
                self._finish(allowed)

    def _finish(self, allowed):
        self._timer.stop()
        self._result = None
        requests, self._requests = self._requests, {}
        deliveries = []
        # Detach every pending intent before calling user code. A callback may
        # close the app, raise, cancel another window or start a new request.
        for reference, token in requests.values():
            context = reference()
            if context is None or getattr(context, "_camera_permission_native_token", None) is not token:
                continue
            callbacks = getattr(context, "_camera_permission_request", None)
            _clear_intent(context)
            context._camera_permission_delivery_token = token
            deliveries.append((reference, token, callbacks))
        for reference, token, callbacks in deliveries:
            context = reference()
            if context is None or getattr(context, "_camera_permission_delivery_token", None) is not token:
                continue
            context._camera_permission_delivery_token = None
            if (not isValid(self) or self._closed or callbacks is None
                    or not _requested(context, callbacks[2])):
                continue
            try:
                (callbacks[0] if allowed else callbacks[1])()
            except Exception:
                # Do not strand other windows or lose the GUI's global error
                # handling when one receiver fails. The handler may itself quit.
                error = sys.exc_info()
                LOGGER.exception("Camera permission receiver failed")
                try:
                    sys.excepthook(*error)
                except Exception:
                    LOGGER.exception("Camera permission exception handler failed")

    def _shutdown(self):
        if self._closed:
            return
        self._closed = True
        self._timer.stop()
        # A system prompt outlives the Qt loop. Retain only its non-Qt cell so
        # an explicit later diagnostic session cannot create a second prompt.
        if self._result is not None and not self._result.result()[0]:
            self._pending_native_result = self._result
        self._result = None
        requests, self._requests = self._requests, {}
        for reference, token in requests.values():
            context = reference()
            if context is not None and getattr(context, "_camera_permission_native_token", None) is token:
                _clear_intent(context)


def prepare_camera_permission_session(app):
    """Prepare an explicitly new diagnostic loop, never revive a closed broker.

    A normal GUI session uses one event loop. Sequential startup/handoff tools
    reuse QApplication across exec() calls; only they call this between loops.
    Pending system requests transfer a boolean result cell, never old intents.
    """
    if sys.platform != "darwin":
        return
    if QThread.currentThread() != app.thread():
        raise RuntimeError("Camera permission session must start on the Qt GUI thread")
    previous = getattr(app, "_camera_permission_broker", None)
    if previous is None or not isValid(previous) or not previous._closed:
        return
    if QThread.currentThread().loopLevel() != 0:
        raise RuntimeError("Camera permission session must start between Qt event loops")
    result = previous._pending_native_result
    previous._pending_native_result = None
    # A completed old prompt is no longer in flight. Recheck current system
    # authorization on the next request instead of reusing an old decision.
    if result is not None and result.result()[0]:
        result = None
    broker = _CameraPermissionBroker(app)
    broker._result = result
    app._camera_permission_broker = broker
    previous.deleteLater()


def cancel_camera_permission(context):
    """Cancel this GUI action; do not cancel/repeat the system privacy prompt."""
    app = QApplication.instance()
    broker = getattr(app, "_camera_permission_broker", None)
    if broker is not None and isValid(broker):
        if QThread.currentThread() != broker.thread():
            raise RuntimeError("Camera permission must be cancelled on the Qt GUI thread")
        broker.cancel(context)
    else:
        _clear_intent(context)


def ensure_camera_permission(context, granted, denied, *, still_requested=None):
    if sys.platform != "darwin":
        if _requested(context, still_requested):
            granted()
        return
    app = QApplication.instance()
    if app is None:
        LOGGER.error("Camera permission requested without QApplication")
        if _requested(context, still_requested):
            denied()
        return
    if QThread.currentThread() != app.thread():
        raise RuntimeError("Camera permission must be requested on the Qt GUI thread")
    if not _requested(context, still_requested):
        return
    broker = getattr(app, "_camera_permission_broker", None)
    if broker is None or not isValid(broker):
        broker = _CameraPermissionBroker(app)
        app._camera_permission_broker = broker
    broker.request(context, granted, denied, still_requested)
