"""Small bounded notification policy; no OS toast is sent by diagnostics."""
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import logging
import time

LOGGER = logging.getLogger(__name__)
MAX_NOTIFICATION_FRAME_AGE = 1.5


@dataclass(frozen=True, slots=True)
class NotificationObservation:
    session: str
    generation: int
    sequence: int
    captured_at: float
    episode: str
    state: str
    kind: str
    tracks: tuple
    reason: str
    observed_at: datetime

    @property
    def key(self):
        return self.session, self.generation, self.episode, self.state, self.kind, self.tracks


class NotificationPolicy:
    def __init__(self, cooldown=10.0, clock=time.monotonic, confirmation_seconds=.8):
        self.seen = deque(maxlen=256)
        self.cooldown, self.clock = cooldown, clock
        self.confirmation_seconds = confirmation_seconds
        self._last_sent = float("-inf")
        self._last_state = None
        self._pending = None

    def observe(self, observation, *, enabled, is_current):
        """Confirm a current episode over multiple distinct captured frames."""
        if (not isinstance(observation, NotificationObservation) or not enabled
                or not 0 <= self.clock() - observation.captured_at <= MAX_NOTIFICATION_FRAME_AGE
                or not is_current(observation)):
            if self._pending is not None:
                LOGGER.info("Notification suppressed: episode=%s reason=inactive_or_stale",
                            self._pending[0].episode)
            self._pending = None
            return False
        token = f"{observation.episode}:{observation.state}"
        if token in self.seen:
            return False
        if self._pending is not None:
            first, previous = self._pending
            if observation.key == previous.key:
                if observation.sequence <= previous.sequence or observation.captured_at <= previous.captured_at:
                    return False
                if observation.captured_at - previous.captured_at <= MAX_NOTIFICATION_FRAME_AGE:
                    self._pending = first, observation
                    if observation.captured_at - first.captured_at < self.confirmation_seconds:
                        return False
                    self._pending = None
                    return True
            LOGGER.info("Notification suppressed: episode=%s reason=evidence_changed", previous.episode)
        self._pending = observation, observation
        LOGGER.info("Notification pending: episode=%s generation=%d tracks=%s state=%s",
                    observation.episode, observation.generation, observation.tracks, observation.state)
        return False

    def accept(self, event, enabled=True):
        token = event.get("id")
        state = event.get("state")
        if not enabled or not token or state not in {"WARNING", "ALERT"} or event.get("confirmed") is False:
            return False
        if token and token in self.seen:
            return False
        if token:
            self.seen.append(token)
        now = self.clock()
        # A fresh confirmed ALERT may escalate a recent WARNING. Repeated
        # episodes of the same/lower severity are rate limited as well as deduped.
        if now - self._last_sent < self.cooldown and not (state == "ALERT" and self._last_state == "WARNING"):
            return False
        self._last_sent, self._last_state = now, state
        return True


def check_backend():
    from PySide6.QtWidgets import QSystemTrayIcon
    if not callable(getattr(QSystemTrayIcon, "showMessage", None)):
        raise RuntimeError("Qt notification backend is unavailable")
    policy = NotificationPolicy()
    event = {"id": "self-test", "state": "ALERT"}
    if not policy.accept(event) or policy.accept(event) or policy.accept({"id": "off", "state": "ALERT"}, False):
        raise RuntimeError("Notification deduplication failed")
    return "Qt system-tray backend imported; deduplication/disable passed; no notification sent"
