"""Route unhandled Python/Qt callbacks to a safe GUI message and local log."""

from __future__ import annotations

import logging
import sys
import threading

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtWidgets import QMessageBox


LOGGER = logging.getLogger(__name__)


class GuiExceptionHandler(QObject):
    """Keep traceback details in logging; never access widgets from a worker."""

    requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.window = None
        self._lock = threading.Lock()
        self._pending = False
        self._installed = False
        self._active = True
        self.requested.connect(self.present, Qt.ConnectionType.QueuedConnection)

    def install(self):
        if self._installed:
            return
        self._previous_sys = sys.excepthook
        self._previous_thread = threading.excepthook
        sys.excepthook = self._python_exception
        threading.excepthook = self._thread_exception
        self._installed = True

    def close(self):
        self._active = False
        if self._installed:
            if sys.excepthook == self._python_exception:
                sys.excepthook = self._previous_sys
            if threading.excepthook == self._thread_exception:
                threading.excepthook = self._previous_thread
            self._installed = False

    def _python_exception(self, exc_type, value, traceback):
        if issubclass(exc_type, (SystemExit, KeyboardInterrupt)):
            self._previous_sys(exc_type, value, traceback)
            return
        self.report((exc_type, value, traceback))

    def _thread_exception(self, args):
        if issubclass(args.exc_type, SystemExit):
            return
        self.report((args.exc_type, args.exc_value, args.exc_traceback))

    def report(self, exc_info, *, notify=True):
        # Do not retain exception/traceback objects: they can own entire frames.
        LOGGER.error("Unhandled application exception", exc_info=exc_info)
        if notify and self._active:
            with self._lock:
                if self._pending:
                    return
                self._pending = True
            self.requested.emit()

    @Slot()
    def present(self):
        if not self._active:
            return
        try:
            window = self.window
            if window is not None:
                window.stop_monitoring()
            message = QMessageBox(window)
            message.setWindowTitle("Workplace Guard")
            message.setIcon(QMessageBox.Icon.Critical)
            message.setText("Возникла ошибка приложения.")
            message.setInformativeText(
                "Подробности записаны в технический журнал. "
                "Откройте диагностику, чтобы проверить состояние системы.\n"
                "Файл workplace_guard.log находится в каталоге технических журналов, указанном на странице диагностики."
            )
            diagnostic_button = None
            if window is not None:
                diagnostic_button = message.addButton("Открыть диагностику", QMessageBox.ButtonRole.ActionRole)
            message.addButton("Закрыть сообщение", QMessageBox.ButtonRole.RejectRole)
            message.exec()
            if diagnostic_button is not None and message.clickedButton() is diagnostic_button:
                window.open_diagnostics()
        finally:
            with self._lock:
                self._pending = False


__all__ = ["GuiExceptionHandler"]
