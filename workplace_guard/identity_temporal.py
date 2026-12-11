"""Bounded identity evidence for one person track; no images or embeddings.

The caller owns the association to a tracker ID and submits each *new* face
check exactly once. Reading a snapshot can expire evidence but never creates
another vote. Missing/poor faces are uncertainty, not proof of an intruder.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from statistics import median
import time


_VALID_OUTCOMES = frozenset({
    "owner_match", "uncertain_match", "strong_non_owner_match",
    "face_not_found", "low_quality_face", "face_occluded", "association_uncertain",
})
_SCORED_OUTCOMES = frozenset({
    "owner_match", "uncertain_match", "strong_non_owner_match",
})


@dataclass(frozen=True, slots=True)
class _Observation:
    outcome: str
    similarity: float | None
    at: float


class TemporalIdentity:
    """Track-local owner confirmation with different entry/exit requirements.

    Four owner votes in six checks and a passing median confirm the owner.
    The last five valid similarities form the median; quality failures never
    enter it. Once confirmed, fresh positive evidence can extend a two-second
    hold. Three consecutive strong mismatches revoke it earlier. Expiration
    clears evidence, so one good score cannot resurrect an expired identity.
    A confirmed non-owner also requires a fresh owner window to change identity;
    one accidental positive cannot cancel that bounded confirmation.
    """

    def __init__(
        self, threshold: float = .45, margin: float = .08,
        required_matches: int = 4, window_size: int = 6,
        hold_seconds: float = 2.0, mismatch_limit: int = 3,
        max_history_age: float = 3.0,
    ) -> None:
        for name, value in (("threshold", threshold), ("margin", margin),
                            ("hold_seconds", hold_seconds),
                            ("max_history_age", max_history_age)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not -1 <= threshold <= 1 or not 0 <= margin <= 2:
            raise ValueError("Invalid cosine threshold or hysteresis margin")
        if hold_seconds <= 0 or max_history_age <= 0:
            raise ValueError("Identity deadlines must be positive")
        for name, value in (("required_matches", required_matches),
                            ("window_size", window_size),
                            ("mismatch_limit", mismatch_limit)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if required_matches > window_size:
            raise ValueError("required_matches exceeds window_size")
        self.threshold = float(threshold)
        self.margin = float(margin)
        self.required_matches = required_matches
        self.window_size = window_size
        self.hold_seconds = float(hold_seconds)
        self.mismatch_limit = mismatch_limit
        self.max_history_age = float(max_history_age)
        self._history: deque[_Observation] = deque(maxlen=window_size)
        self._similarities: deque[tuple[float, float]] = deque(maxlen=5)
        self.reset()

    def reset(self, *, preserve_owner_provenance: bool = False) -> None:
        """Discard active votes; a brief body miss may preserve prior ownership.

        Provenance is not current authorization: the reset always removes SAFE
        evidence and the returning track must earn a fresh owner window.
        """
        former_owner = getattr(self, "_ever_owner", False) if preserve_owner_provenance else False
        former_confirmed = getattr(self, "_last_confirmed", None) if preserve_owner_provenance else None
        self._history.clear()
        self._similarities.clear()
        self._state = "UNKNOWN"
        self._reason = "no identity evidence"
        self._last_positive: float | None = None
        self._last_non_owner: float | None = None
        self._last_check: float | None = None
        self._last_valid: float | None = None
        self._last_confirmed: str | None = former_confirmed
        self._ever_owner = former_owner
        self._checks = 0
        self._last_outcome: str | None = None
        self._last_time: float | None = None
        self._mismatch_run = 0
        self._holding = False

    def _time(self, now: float | None) -> float | None:
        value = time.monotonic() if now is None else now
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            self.reset()
            self._reason = "invalid identity timestamp"
            return None
        value = float(value)
        if self._last_time is not None and value < self._last_time:
            self.reset()
            self._reason = "identity clock moved backwards"
            self._last_time = value
            return None
        self._last_time = value
        return value

    def _advance(self, now: float) -> None:
        cutoff = now - self.max_history_age
        while self._history and self._history[0].at < cutoff:
            self._history.popleft()
        while self._similarities and self._similarities[0][1] < cutoff:
            self._similarities.popleft()
        # A run is evidence in the current window, not an independent lifetime
        # counter. Sparse checks must not combine already expired negatives.
        self._mismatch_run = self._fresh_mismatch_run()
        expires = (
            self._state == "CONFIRMED_OWNER" and self._last_positive is not None
            and now - self._last_positive >= self.hold_seconds
        )
        stranger_expires = (
            self._state == "CONFIRMED_NON_OWNER" and self._last_non_owner is not None
            and now - self._last_non_owner >= self.hold_seconds
        )
        if expires or stranger_expires:
            # Old votes must not combine with a replacement person's first score.
            self._history.clear()
            self._similarities.clear()
            self._mismatch_run = 0
            self._last_positive = self._last_non_owner = None
            self._state = "UNKNOWN"
            self._reason = "owner hold expired" if expires else "non-owner evidence expired"
            self._holding = False
        elif self._state in {"CANDIDATE_OWNER", "CANDIDATE_NON_OWNER"} and not self._history:
            self._state = "UNKNOWN"
            self._reason = "identity evidence expired"

    def _median(self) -> float | None:
        return float(median(value for value, _ in self._similarities)) if self._similarities else None

    def _fresh_mismatch_run(self) -> int:
        count = 0
        for observation in reversed(self._history):
            if observation.outcome != "strong_non_owner_match":
                break
            count += 1
        return count

    def observe(
        self, outcome: str, similarity: float | None = None, *, now: float | None = None,
    ) -> dict:
        """Consume one new quality-classified face check and return diagnostics.

        Contradictory labels cannot bypass thresholds. Invalid scores become
        low-quality uncertainty, never an owner vote or a stranger accusation.
        """
        at = self._time(now)
        if at is None:
            return self._snapshot(None)
        self._advance(at)
        if outcome not in _VALID_OUTCOMES:
            raise ValueError(f"Unknown identity outcome: {outcome}")
        if outcome in _SCORED_OUTCOMES:
            if (isinstance(similarity, bool) or not isinstance(similarity, (int, float))
                    or not math.isfinite(similarity) or not -1 <= similarity <= 1):
                outcome, similarity = "low_quality_face", None
            else:
                similarity = float(similarity)
                if outcome == "owner_match" and similarity < self.threshold:
                    outcome = "uncertain_match"
                elif outcome == "strong_non_owner_match" and similarity > self.threshold - self.margin:
                    outcome = "uncertain_match"
        else:
            similarity = None
        self._history.append(_Observation(outcome, similarity, at))
        self._checks += 1
        self._last_outcome = outcome
        if similarity is not None:
            self._similarities.append((similarity, at))
            self._last_valid = at
        self._last_check = at
        self._mismatch_run = self._fresh_mismatch_run()
        aggregate = self._median()
        positive = outcome == "owner_match" and aggregate is not None and aggregate >= self.threshold

        if self._mismatch_run >= self.mismatch_limit:
            # Erase owner votes, preserving the actual mismatch diagnostics.
            self._history = deque(
                (item for item in self._history if item.outcome != "owner_match"),
                maxlen=self.window_size,
            )
            self._similarities.clear()
            for item in self._history:
                if item.similarity is not None:
                    self._similarities.append((item.similarity, item.at))
            self._state = "CONFIRMED_NON_OWNER"
            # Qualified contradictory evidence ends the prior owner epoch.
            # A subsequently uncertain replacement must not keep its exemption.
            self._ever_owner = False
            self._last_confirmed = self._state
            self._last_non_owner = at
            self._last_positive = None
            self._holding = False
            self._reason = "consecutive strong non-owner matches"
        elif self._state == "CONFIRMED_OWNER":
            if positive:
                self._last_positive = at
                self._holding = False
                self._reason = "owner revalidated"
            else:
                self._holding = True
                self._reason = {
                    "face_not_found": "face temporarily unavailable",
                    "low_quality_face": "face quality temporarily insufficient",
                    "face_occluded": "face temporarily occluded",
                    "association_uncertain": "ambiguous face association; awaiting fresh evidence",
                    "strong_non_owner_match": "strong non-owner evidence awaiting confirmation",
                }.get(outcome, "similarity uncertain; awaiting fresh owner evidence")
        elif (positive and sum(item.outcome == "owner_match" for item in self._history)
              >= self.required_matches):
            self._state = "CONFIRMED_OWNER"
            self._last_confirmed = self._state
            self._ever_owner = True
            self._last_positive = at
            self._last_non_owner = None
            self._holding = False
            self._reason = "owner confirmed by temporal window and median"
        elif self._state == "CONFIRMED_NON_OWNER":
            # Keep the same bounded exit policy as for an existing owner. The
            # owner-confirmation branch above still wins after sufficient fresh
            # positive votes; a single owner outlier does not erase an incident.
            # Positive/poor observations never extend the non-owner deadline.
            if outcome == "strong_non_owner_match":
                self._last_non_owner = at
            self._reason = "non-owner remains confirmed"
        else:
            self._holding = False
            if outcome == "strong_non_owner_match":
                self._state = "CANDIDATE_NON_OWNER"
                self._reason = "non-owner evidence awaiting confirmation"
            elif any(item.outcome == "owner_match" for item in self._history):
                self._state = "CANDIDATE_OWNER"
                self._reason = "insufficient fresh owner matches"
            else:
                self._state = "UNKNOWN"
                self._reason = {
                    "face_not_found": "face not found",
                    "low_quality_face": "face quality insufficient",
                    "face_occluded": "face occluded",
                    "association_uncertain": "ambiguous face association",
                }.get(outcome, "similarity uncertain")
        return self._snapshot(at)

    def _snapshot(self, now: float | None) -> dict:
        owner = self._state == "CONFIRMED_OWNER"
        first_owner_vote = next((item.at for item in self._history if item.outcome == "owner_match"), None)
        # These public semantics describe identity only. Security may separately
        # flag prolonged unverified presence without claiming a biometric match.
        identity_state = (
            "OWNER_CONFIRMED" if owner else
            "NON_OWNER_CONFIRMED" if self._state == "CONFIRMED_NON_OWNER" else
            {"face_not_found": "FACE_NOT_FOUND", "low_quality_face": "LOW_QUALITY",
             "face_occluded": "OCCLUDED"}.get(self._last_outcome,
                "IDENTITY_PENDING" if self._state == "CANDIDATE_OWNER" or not self._checks
                else "IDENTITY_UNCERTAIN")
        )
        return {
            "status": "owner" if owner else "stranger" if self._state == "CONFIRMED_NON_OWNER" else "unknown",
            "state": self._state,
            "identity_state": identity_state,
            "identity_checks": self._checks,
            "ever_owner_confirmed": self._ever_owner,
            "last_check_at": self._last_check,
            "holding": owner and self._holding,
            "reason": self._reason,
            "owner_matches": sum(item.outcome == "owner_match" for item in self._history),
            "owner_window_started_at": first_owner_vote,
            "candidate_until": first_owner_vote + self.max_history_age if first_owner_vote is not None else None,
            "unknown_count": sum(item.outcome in {"face_not_found", "low_quality_face", "uncertain_match",
                                                  "face_occluded", "association_uncertain"}
                                 for item in self._history),
            "mismatch_count": sum(item.outcome == "strong_non_owner_match" for item in self._history),
            "consecutive_mismatches": self._mismatch_run,
            "history_size": len(self._history),
            "window_size": self.window_size,
            "similarity_median": self._median(),
            "valid_samples": len(self._similarities),
            "quality_history": [item.outcome for item in self._history],
            "last_valid_identity_age": max(0., now-self._last_valid)
            if now is not None and self._last_valid is not None else None,
            "last_confirmed_identity": self._last_confirmed,
            "hold_remaining": max(0.0, self.hold_seconds - (now - self._last_positive))
            if owner and now is not None and self._last_positive is not None else 0.0,
        }

    def snapshot(self, now: float | None = None) -> dict:
        """Read the current state, applying deadlines even with no new frame."""
        at = self._time(now)
        if at is not None:
            self._advance(at)
        return self._snapshot(at)
