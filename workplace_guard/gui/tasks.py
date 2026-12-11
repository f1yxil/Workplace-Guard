"""Short local I/O jobs, owned until finished even when a dialog is closed."""
import logging
from PySide6.QtCore import QObject, QThread, Signal, Slot, Qt
from shiboken6 import isValid

_running = set()


class LocalTask(QThread):
    success = Signal(object)
    failure = Signal(str)

    def __init__(self, callback):
        super().__init__()
        self.callback = callback

    def run(self):
        try:
            self.success.emit(self.callback())
        except Exception:
            logging.getLogger(__name__).exception("Local background operation failed")
            self.failure.emit("Не удалось выполнить действие. Проверьте доступ к данным и свободное место.")


class _Delivery(QObject):
    """Explicit GUI-thread receiver; Python closures have no Qt affinity."""

    def __init__(self, task, success, failure, finished):
        super().__init__()
        self.task = task
        self.callbacks = success, failure, finished

    @staticmethod
    def _call(callback, *args):
        if callback is None:
            return
        receiver = getattr(callback, "__self__", None)
        if isinstance(receiver, QObject) and not isValid(receiver):
            return
        try:
            callback(*args)
        except Exception:
            logging.getLogger(__name__).exception("Local operation result delivery failed")

    @Slot(object)
    def success(self, result):
        self._call(self.callbacks[0], result)

    @Slot(str)
    def failure(self, message):
        self._call(self.callbacks[1], message)

    @Slot()
    def complete(self):
        _running.discard(self.task)
        self._call(self.callbacks[2])
        self.task.callback = None
        self.callbacks = (None, None, None)
        self.task.deleteLater()
        self.deleteLater()


def run_task(callback, success, failure, finished=None):
    task = LocalTask(callback)
    delivery = _Delivery(task, success, failure, finished)
    # Retain both objects until all queued GUI callbacks have been delivered.
    task.delivery = delivery
    _running.add(task)
    task.success.connect(delivery.success, Qt.ConnectionType.QueuedConnection)
    task.failure.connect(delivery.failure, Qt.ConnectionType.QueuedConnection)
    task.finished.connect(delivery.complete, Qt.ConnectionType.QueuedConnection)
    task.start()
    return task


def tasks_running():
    return bool(_running)
