"""Serialized reuse of one physical capture during an explicit GUI handoff.

This object never reads frames or calls a model on the GUI thread. A worker
holds an exclusive consumer lease; only after it exits may the next mode read.
The camera child's existing latest-frame slot keeps capture fresh in between.
"""
from __future__ import annotations
import logging
import threading

from .camera import CameraError
from .camera_lifecycle import CAMERA_MANAGER, CameraOwnershipError

LOGGER = logging.getLogger(__name__)
_MODE_KEYS = ("index", "width", "height", "backend", "fps", "auto_mode", "device_id")


class CameraSession:
    def __init__(self):
        self._lock = threading.RLock()
        self._cancelled = threading.Event()
        self._camera = None
        self._consumer = None
        self._retain = False
        self._key = None
        self._close_thread = None
        self.close_error = None

    @property
    def is_active(self):
        with self._lock:
            return self._camera is not None and not self._cancelled.is_set()

    def is_closed(self):
        with self._lock:
            return (self._camera is None and self._consumer is None
                    and (self._close_thread is None or not self._close_thread.is_alive()))

    def retain_for_handoff(self):
        with self._lock:
            if self._camera is None or self._consumer is None or self._cancelled.is_set():
                return False
            self._retain = True
            return True

    def request_close(self, reason="explicit_stop"):
        """Non-blocking; the active worker releases, or an idle closer does."""
        with self._lock:
            self._retain = False
            self._cancelled.set()
            if self._consumer is not None or self._camera is None:
                return
            camera, self._camera = self._camera, None
            self._close_thread = threading.Thread(target=self._close_camera,
                args=(camera, reason), name="camera-session-close", daemon=True)
            self._close_thread.start()

    def _close_camera(self, camera, reason):
        try:
            camera.release()
            LOGGER.info("Camera session released: reason=%s", reason)
        except Exception as error:
            # A pending driver lease remains owned by CameraManager even when
            # Python cleanup finishes. Never claim an unsafe retry succeeded.
            self.close_error = str(error)
            LOGGER.exception("Camera session release failed: reason=%s", reason)

    def camera(self, *, factory, **values):
        return _Consumer(self, factory, values)


class _Consumer:
    def __init__(self, session, factory, values):
        self.session, self.factory, self.values = session, factory, values
        self._camera = None
        self._reused = False

    def __enter__(self):
        session = self.session
        key = (id(self.factory),) + tuple(self.values.get(name) for name in _MODE_KEYS)
        with session._lock:
            cancelled = self.values.get("cancelled")
            if cancelled is not None and cancelled():
                raise CameraError("Открытие камеры отменено", code="cancelled")
            if session._consumer is not None:
                raise CameraError("Камера ещё используется другим режимом приложения") from CameraOwnershipError("consumer still active")
            if session._close_thread is not None and session._close_thread.is_alive():
                raise CameraError("Дождитесь завершения отключения камеры") from CameraOwnershipError("release still active")
            if session._camera is not None and session._key != key:
                raise CameraError("Для изменения камеры сначала остановите мониторинг") from CameraOwnershipError("camera settings differ")
            session._consumer = self
            session._retain = False
            if session._camera is None:
                session._cancelled.clear()
                session.close_error = None
        try:
            if session._camera is None:
                values = dict(self.values, cancelled=session._cancelled.is_set)
                camera = self.factory(**values)
                # The normal Camera enters without opening again. Test doubles
                # can also implement the same context-manager contract.
                try:
                    camera.__enter__()
                except BaseException:
                    camera.release()
                    raise
                with session._lock:
                    session._camera, session._key = camera, key
            else:
                camera = session._camera
                self._reused = True
                index = getattr(camera, "index", self.values.get("index", 0))
                # Fake captures have no global native lease. A real camera must
                # transfer requester metadata without creating another owner.
                if CAMERA_MANAGER.snapshot(index)["state"] in {"READY", "STREAMING"}:
                    CAMERA_MANAGER.handoff(index, self.values.get("requester", "vision"))
                LOGGER.info("Camera session reused: requester=%s reason=mode_handoff",
                            self.values.get("requester"))
            self._camera = camera
            return self
        except BaseException:
            with session._lock:
                session._consumer = None
            raise

    @property
    def info(self):
        return dict(getattr(self._camera, "info", {}), session_reused=self._reused)

    def read(self):
        return self._camera.read()

    def enable_diagnostics(self, enabled=True, interval=3.0):
        method = getattr(type(self._camera), "enable_diagnostics", None)
        return bool(method(self._camera, enabled, interval)) if callable(method) else False

    def __exit__(self, exc_type, exc, traceback):
        session = self.session
        with session._lock:
            retained = session._retain and exc_type is None and not session._cancelled.is_set()
            if not retained:
                camera, session._camera = session._camera, None
                session._key = None
            else:
                camera = None
                LOGGER.info("Camera session retained: reason=explicit_mode_handoff")
        try:
            if camera is not None:
                # Keep the consumer occupied until bounded native release ends;
                # a new GUI mode cannot enter during this shutdown boundary.
                camera.__exit__(exc_type, exc, traceback)
        except Exception as error:
            session.close_error = str(error)
            raise
        finally:
            with session._lock:
                session._consumer = None
                session._retain = False
        return False
