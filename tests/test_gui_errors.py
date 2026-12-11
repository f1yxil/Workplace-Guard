"""Unhandled exceptions remain diagnosable in the windowed frozen executable."""

import logging
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

from PySide6.QtWidgets import QApplication

from workplace_guard.gui.errors import GuiExceptionHandler
from workplace_guard.logging_setup import configure_logging


def test_hooks_are_restored_after_gui_session():
    app = QApplication.instance() or QApplication([])
    original = (sys.excepthook, threading.excepthook)
    handler = GuiExceptionHandler(app)
    handler.install()
    assert sys.excepthook == handler._python_exception
    assert threading.excepthook == handler._thread_exception
    handler.close()
    assert (sys.excepthook, threading.excepthook) == original


def test_thread_exception_message_is_queued_and_deduplicated(monkeypatch):
    app = QApplication.instance() or QApplication([])
    gui_thread = threading.get_ident()
    presentations = []
    monkeypatch.setattr(GuiExceptionHandler, "present", lambda self: presentations.append(threading.get_ident()))
    handler = GuiExceptionHandler(app)
    handler.install()
    try:
        def fail():
            args = SimpleNamespace(exc_type=ValueError, exc_value=ValueError("private detail"), exc_traceback=None)
            handler._thread_exception(args)
            handler._thread_exception(args)
        worker = threading.Thread(target=fail)
        worker.start()
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert presentations == []
        app.processEvents()
        assert presentations == [gui_thread]
    finally:
        handler.close()


def test_error_message_contains_no_traceback_or_exception_text(monkeypatch):
    app = QApplication.instance() or QApplication([])
    messages = []
    from workplace_guard.gui import errors
    real_message = errors.QMessageBox

    class Message:
        Icon = real_message.Icon
        ButtonRole = real_message.ButtonRole

        def __init__(self, parent):
            self.buttons = []

        def setWindowTitle(self, text): messages.append(text)
        def setIcon(self, icon): pass
        def setText(self, text): messages.append(text)
        def setInformativeText(self, text): messages.append(text)
        def addButton(self, text, role):
            button = object()
            self.buttons.append(button)
            return button
        def exec(self): pass
        def clickedButton(self): return self.buttons[0]

    monkeypatch.setattr(errors, "QMessageBox", Message)
    handler = GuiExceptionHandler(app)
    handler.window = SimpleNamespace(stop_monitoring=Mock(), open_diagnostics=Mock())
    handler.report((RuntimeError, RuntimeError("SECRET_INTERNAL_PATH"), None))
    app.processEvents()
    handler.window.stop_monitoring.assert_called_once()
    handler.window.open_diagnostics.assert_called_once()
    assert "SECRET_INTERNAL_PATH" not in " ".join(messages)
    assert "Traceback" not in " ".join(messages)
    handler.close()


def test_logging_captures_unhandled_traceback_without_console(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    path = configure_logging()
    handler = GuiExceptionHandler(app)
    try:
        try:
            raise RuntimeError("controlled diagnostic failure")
        except RuntimeError:
            handler.report(sys.exc_info(), notify=False)
        text = path.read_text(encoding="utf-8")
        assert "Traceback" in text
        assert "controlled diagnostic failure" in text
        assert "session=" in text
    finally:
        handler.close()
        root = logging.getLogger()
        for owned in list(root.handlers):
            if getattr(owned, "_workplace_guard", False):
                root.removeHandler(owned)
                owned.close()
