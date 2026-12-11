"""Explicit scripted demonstration: no camera, real detections or owner data."""
from PySide6.QtCore import QObject, QTimer, Signal
from uuid import uuid4


class DemoSession(QObject):
    status = Signal(object)
    event = Signal(object)

    def __init__(self, events, parent=None):
        super().__init__(parent)
        self.events = events
        self.timer = QTimer(self)
        self.timer.setInterval(3000)
        self.timer.timeout.connect(self.advance)
        self.index = 0

    def advance(self):
        from .security import SecurityDecision
        states = [("SAFE", 1, True), ("WARNING", 2, True), ("ALERT", 1, False), ("NO_PERSON", 0, False)]
        state, people, owner = states[self.index % len(states)]
        self.index += 1
        reason = "ДЕМОНСТРАЦИЯ: сценарий, камера выключена"
        self.status.emit({"state": state, "people_count": people, "reason": reason,
                          "owner_status": "Демонстрационные данные", "camera_status": "Выключена (демо)"})
        if self.events:
            from .gui.tasks import run_task
            run_task(lambda: self.events.append("demo", SecurityDecision(state, reason, people, owner, None)),
                     lambda _: None, lambda _: None)
        self.event.emit({"id": uuid4().hex, "state": state, "demo": True})
