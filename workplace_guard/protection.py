"""Opt-in protection using fresh, independent evidence, never a raw ALERT alone.

The policy contains no OS calls, Qt imports or biometrics. A caller must supply
the current camera/analysis health and one evidence snapshot per person track.
Repainting the same result cannot create another identity confirmation. Native
actions are injected into the manager; it defaults to dry-run as a second guard.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import logging
import math
from numbers import Real
from typing import Callable, Mapping


log = logging.getLogger(__name__)
_MODES = frozenset({"monitor", "warning", "windows_lock"})


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True, slots=True)
class ProtectionConfig:
    enabled: bool = False
    mode: str = "monitor"
    delay_seconds: float = 5.0
    min_confirmations: int = 3
    warning_before_lock: bool = True
    cooldown_seconds: float = 30.0

    def __post_init__(self):
        if type(self.enabled) is not bool or type(self.warning_before_lock) is not bool:
            raise ValueError("Protection flags must be boolean")
        if self.mode not in _MODES:
            raise ValueError("Unknown protection mode")
        if not _number(self.delay_seconds) or not 3 <= self.delay_seconds <= 60:
            raise ValueError("Protection delay must be between 3 and 60 seconds")
        if type(self.min_confirmations) is not int or not 3 <= self.min_confirmations <= 20:
            raise ValueError("Protection requires 3 to 20 independent confirmations")
        if not _number(self.cooldown_seconds) or not 10 <= self.cooldown_seconds <= 300:
            raise ValueError("Protection cooldown must be between 10 and 300 seconds")

    @classmethod
    def from_settings(cls, settings):
        read = settings.get if isinstance(settings, Mapping) else lambda key, default: getattr(settings, key, default)
        return cls(**{name: read("protection_" + name, default)
                      for name, default in (("enabled", False), ("mode", "monitor"),
                          ("delay_seconds", 5.0), ("min_confirmations", 3),
                          ("warning_before_lock", True), ("cooldown_seconds", 30.0))})


@dataclass(frozen=True, slots=True)
class ProtectionTrack:
    track_id: int
    identity_epoch: int = 0
    identity_state: str = "IDENTITY_UNCERTAIN"
    checked_at: float | None = None
    face_quality: str = "UNCERTAIN"
    non_owner_votes: int = 0
    consecutive_non_owner: int = 0
    owner_previously_confirmed: bool = False
    visible: bool = False
    person_confirmed: bool = False
    outcome: str = ""
    negative_evidence_allowed: bool = False
    similarity: float | None = None
    non_owner_threshold: float | None = None
    valid_samples: int = 0
    face_confidence: float | None = None
    owner_basis: str = ""

    @classmethod
    def from_mapping(cls, values):
        if not isinstance(values, Mapping):
            raise ValueError("Protection track must be an object")
        evidence = values.get("evidence", values)
        if not isinstance(evidence, Mapping):
            raise ValueError("Protection evidence must be an object")
        return cls(
            track_id=values.get("track_id"),
            identity_epoch=evidence.get("identity_epoch", values.get("identity_epoch", 0)),
            identity_state=evidence.get("identity_state", values.get("identity_state", "IDENTITY_UNCERTAIN")),
            checked_at=evidence.get("checked_at"),
            face_quality=evidence.get("face_quality", "UNCERTAIN"),
            non_owner_votes=evidence.get("non_owner_votes", 0),
            consecutive_non_owner=evidence.get("consecutive_mismatches", evidence.get("consecutive_non_owner", 0)),
            owner_previously_confirmed=values.get("ever_owner_confirmed", values.get("owner_previously_confirmed", False)),
            visible=values.get("visible", False),
            person_confirmed=values.get("person_confirmed", values.get("state") == "confirmed"),
            outcome=evidence.get("outcome", ""),
            negative_evidence_allowed=evidence.get("negative_evidence_allowed", False),
            similarity=evidence.get("similarity"),
            non_owner_threshold=evidence.get("non_owner_threshold"),
            valid_samples=evidence.get("valid_samples", 0),
            face_confidence=evidence.get("face_confidence"),
            owner_basis=evidence.get("owner_basis", values.get("owner_basis", "")),
        )

    def qualified_negative(self, now):
        """A held classification or a missing quality field is insufficient."""
        return (
            type(self.track_id) is int and self.track_id >= 0
            and type(self.identity_epoch) is int and self.identity_epoch >= 0
            and self.visible is True and self.person_confirmed is True
            and self.owner_previously_confirmed is False
            and self.owner_basis in {"", "CONFIRMED_NON_OWNER"}
            and self.identity_state in {"NON_OWNER_CONFIRMED", "CONFIRMED_NON_OWNER"}
            and self.face_quality == "VALID"
            and _number(self.face_confidence) and .95 <= self.face_confidence <= 1
            and self.outcome == "strong_non_owner_match"
            and self.negative_evidence_allowed is True
            and type(self.non_owner_votes) is int and self.non_owner_votes >= 3
            and type(self.consecutive_non_owner) is int and self.consecutive_non_owner >= 3
            and type(self.valid_samples) is int and self.valid_samples >= 3
            and _number(self.checked_at) and 0 <= now - self.checked_at <= 1.0
            and _number(self.similarity) and -1 <= self.similarity <= 1
            and _number(self.non_owner_threshold) and -1 <= self.non_owner_threshold <= 1
            and self.similarity <= self.non_owner_threshold
        )


@dataclass(frozen=True, slots=True)
class ProtectionObservation:
    at: float
    state: str
    kind: str
    incident_id: str
    tracks: tuple[ProtectionTrack, ...] = ()
    camera_ready: bool = False
    models_ready: bool = False
    frame_at: float | None = None
    confirmed: bool = False

    @classmethod
    def from_mapping(cls, values):
        if not isinstance(values, Mapping):
            raise ValueError("Protection observation must be an object")
        raw_tracks = values.get("tracks", ())
        if not isinstance(raw_tracks, (list, tuple)) or len(raw_tracks) > 100:
            raise ValueError("Invalid protection tracks")
        return cls(at=values.get("at"), state=values.get("state", "UNKNOWN"),
                   kind=values.get("kind", "UNCERTAIN"), incident_id=values.get("incident_id", ""),
                   tracks=tuple(item if isinstance(item, ProtectionTrack) else ProtectionTrack.from_mapping(item)
                                for item in raw_tracks),
                   camera_ready=values.get("camera_ready", False), models_ready=values.get("models_ready", False),
                   frame_at=values.get("frame_at"), confirmed=values.get("confirmed", False))


@dataclass(frozen=True, slots=True)
class ProtectionDecision:
    action: str = "none"
    reason: str = "monitoring_only"
    incident_id: str = ""
    ready_at: float | None = None
    performed: bool = False
    error: str | None = None


@dataclass(slots=True)
class _Proof:
    started_at: float
    last_checked_at: float | None = None
    count: int = 0


class ProtectionPolicy:
    """Fail-closed action policy evaluated only when a new result is received.

    NON_OWNER requires at least three *additional*, spaced, fresh identity
    checks in this incident and a minimum three-second continuous delay. The
    biometric pipeline has already required its own quality/temporal gate.
    UNVERIFIED_PERSON can produce a dismissible warning, never an OS lock.
    """
    def __init__(self, config: ProtectionConfig | None = None):
        self.config = config or ProtectionConfig()
        self._consumed: deque[str] = deque(maxlen=256)
        self._last_action_at: float | None = None
        self._last_time: float | None = None
        self.reset()

    def reset(self):
        """Cancel pending evidence without rearming a consumed incident."""
        self._episode = None
        self._started_at = None
        self._proofs: dict[tuple[int, int], _Proof] = {}
        self._warned = False
        self._warning_ready_at: float | None = None

    def dismiss(self, incident_id: str | None = None):
        """Esc/close means no later lock for the dismissed incident."""
        key = incident_id or self._episode
        if key and key not in self._consumed:
            self._consumed.append(key)
        self.reset()

    def _clear_lock_evidence(self):
        self._proofs.clear()
        self._warned = False
        self._warning_ready_at = None

    def _none(self, reason, observation=None, ready_at=None):
        return ProtectionDecision(reason=reason,
            incident_id=observation.incident_id if observation else "", ready_at=ready_at)

    def _emit(self, action, reason, observation, ready_at=None, *, consume=True):
        if consume:
            self._consumed.append(observation.incident_id)
            self._last_action_at = observation.at
        return ProtectionDecision(action, reason, observation.incident_id, ready_at)

    def evaluate(self, observation: ProtectionObservation | Mapping):
        try:
            obs = (ProtectionObservation.from_mapping(observation)
                   if isinstance(observation, Mapping) else observation)
            if not isinstance(obs, ProtectionObservation):
                raise ValueError("Invalid observation")
            return self._evaluate(obs)
        except (TypeError, ValueError, AttributeError):
            self.reset()
            return self._none("invalid_protection_observation")

    def _evaluate(self, obs):
        if not self.config.enabled or self.config.mode == "monitor":
            self.reset()
            return self._none("monitoring_only", obs)
        if not _number(obs.at) or (self._last_time is not None and obs.at < self._last_time):
            self.reset()
            self._last_time = obs.at if _number(obs.at) else None
            return self._none("invalid_or_reversed_clock", obs)
        if self._last_time is not None and obs.at - self._last_time > 1.5:
            # An analysis/GUI stall is not continuous evidence, even if the
            # newest frame after recovery is valid. Start the delay afresh.
            self.reset()
        self._last_time = obs.at
        if (obs.camera_ready is not True or obs.models_ready is not True or obs.confirmed is not True
                or not _number(obs.frame_at) or not 0 <= obs.at - obs.frame_at <= 1.5):
            self.reset()
            return self._none("camera_analysis_or_security_not_fresh", obs)
        if (obs.state not in {"ALERT", "WARNING"} or not isinstance(obs.incident_id, str)
                or not obs.incident_id or len(obs.incident_id) > 256):
            self.reset()
            return self._none("no_confirmed_security_incident", obs)
        if obs.incident_id in self._consumed:
            return self._none("incident_already_handled", obs)
        if self._last_action_at is not None and obs.at - self._last_action_at < self.config.cooldown_seconds:
            self.reset()
            return self._none("protection_cooldown", obs)
        if self._episode != obs.incident_id:
            self.reset()
            self._episode, self._started_at = obs.incident_id, obs.at

        warning_ready = self._started_at + self.config.delay_seconds
        qualified = [track for track in obs.tracks if track.qualified_negative(obs.at)]
        if obs.kind == "NON_OWNER" and obs.state == "ALERT" and not qualified:
            self._clear_lock_evidence()
            return self._none("current_quality_does_not_prove_non_owner", obs)
        former_owner_present = any(
            track.visible is True and track.owner_previously_confirmed is True
            and track.identity_state not in {"NON_OWNER_CONFIRMED", "CONFIRMED_NON_OWNER"}
            for track in obs.tracks)
        # A warning is deliberately not an authentication replacement. Owner+
        # another person and unverified presence must never request OS locking.
        warning_only = (self.config.mode == "warning" or obs.state == "WARNING"
                        or obs.kind == "UNVERIFIED_PERSON" or former_owner_present)
        if warning_only:
            self._clear_lock_evidence()
            if obs.at < warning_ready:
                return self._none("awaiting_sustained_warning", obs, warning_ready)
            return self._emit("warning", "former_owner_temporarily_unverified" if former_owner_present
                              else "sustained_security_warning", obs)

        if obs.kind != "NON_OWNER" or not obs.tracks:
            self._clear_lock_evidence()
            return self._none("biometric_non_owner_not_proven", obs)
        if any(track.visible and track.person_confirmed
               and track.identity_state in {"OWNER_CONFIRMED", "CONFIRMED_OWNER"} for track in obs.tracks):
            self._clear_lock_evidence()
            return self._none("owner_is_present", obs)

        keys = {(track.track_id, track.identity_epoch) for track in qualified}
        self._proofs = {key: proof for key, proof in self._proofs.items() if key in keys}
        for track in qualified:
            key = (track.track_id, track.identity_epoch)
            proof = self._proofs.setdefault(key, _Proof(obs.at))
            # Only newly observed checks count, and at most ten per second.
            # A sparse/interrupted stream must earn a new continuous delay.
            previous = proof.last_checked_at if proof.last_checked_at is not None else proof.started_at
            if track.checked_at - previous > 1.0:
                proof = self._proofs[key] = _Proof(obs.at)
            if track.checked_at <= proof.started_at:
                continue
            if proof.last_checked_at is None or track.checked_at - proof.last_checked_at >= .099999:
                proof.last_checked_at = track.checked_at
                proof.count += 1
        proven = [proof for proof in self._proofs.values()
                  if proof.count >= self.config.min_confirmations]
        if not proven:
            # If the warning was hidden while quality/track continuity was
            # lost, a new proof must show a new cancellable warning. An old
            # window's deadline cannot authorize the replacement proof.
            self._warned = False
            self._warning_ready_at = None
            return self._none("awaiting_independent_qualified_non_owner_checks", obs)
        ready_at = min(proof.started_at + self.config.delay_seconds for proof in proven)
        if self.config.warning_before_lock:
            if not self._warned:
                # Evidence may become sufficient *after* the configured delay
                # (for example 20 checks at 3 Hz). Never skip the promised
                # warning, and give the user at least two seconds to cancel.
                self._warned = True
                self._warning_ready_at = max(ready_at, obs.at + 2.0)
                return self._emit("warning", "warning_before_windows_lock", obs,
                                  self._warning_ready_at, consume=False)
            ready_at = max(ready_at, self._warning_ready_at)
        if obs.at < ready_at:
            return self._none("awaiting_sustained_non_owner", obs, ready_at)
        return self._emit("lock", "sustained_qualified_non_owner", obs)


class ProtectionManager:
    """Action boundary. No implicit platform lookup or native call is possible."""
    def __init__(self, config=None, *, show_warning: Callable | None = None,
                 lock_session: Callable | None = None, dry_run: bool = True):
        self.policy = ProtectionPolicy(config)
        self.show_warning = show_warning
        self.lock_session = lock_session
        self.dry_run = dry_run

    def reset(self):
        self.policy.reset()

    def dismiss(self, incident_id=None):
        self.policy.dismiss(incident_id)

    def apply(self, observation):
        decision = self.policy.evaluate(observation)
        if decision.action == "none":
            return decision
        log.info("Protection decision action=%s incident=%s reason=%s dry_run=%s",
                 decision.action, decision.incident_id, decision.reason, self.dry_run)
        if self.dry_run:
            return decision
        callback = self.show_warning if decision.action == "warning" else self.lock_session
        if callback is None:
            if decision.action == "warning":
                self.dismiss(decision.incident_id)
            return replace(decision, error="Действие защиты недоступно на этой системе.")
        try:
            outcome = callback(decision) if decision.action == "warning" else callback()
            if outcome is False:
                if decision.action == "warning":
                    self.dismiss(decision.incident_id)
                return replace(decision, error="Системе не удалось выполнить действие защиты.")
        except Exception:
            log.exception("Protection action failed: action=%s incident=%s", decision.action, decision.incident_id)
            if decision.action == "warning":
                self.dismiss(decision.incident_id)
            return replace(decision, error="Не удалось выполнить защитное действие. Проверьте диагностику.")
        return replace(decision, performed=True)
