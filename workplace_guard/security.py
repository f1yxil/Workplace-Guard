"""Состояния безопасности из подтверждённых людей и временно проверенной личности."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .tracking import TrackedDetection


@dataclass(frozen=True, slots=True)
class SecurityDecision:
    state: str
    reason: str
    people_count: int
    owner_present: bool | None
    confidence: float | None
    changed: bool = False
    kind: str = "UNCERTAIN"
    # UI may temporarily retain WARNING/ALERT during debounce. This is not a
    # fresh authorization to perform a disruptive action.
    settled: bool = True


class SecurityStateMachine:
    """Смена устойчивого состояния требует последовательных одинаковых наблюдений.

    При ожидании нового состояния прежнее SAFE нельзя показывать как гарантию:
    UI получает UNKNOWN без changed; журнал фиксирует только подтверждённую смену.
    """

    def __init__(self, confirm_frames: int = 3, *, cooldown: float = 0, clock=time.monotonic,
                 unverified_grace_seconds: float = 5.0, unverified_checks: int = 3) -> None:
        if type(confirm_frames) is not int or confirm_frames < 1:
            raise ValueError("Количество кадров подтверждения должно быть положительным целым числом.")
        if isinstance(cooldown, bool) or not isinstance(cooldown, (int, float)) or not math.isfinite(cooldown) or cooldown < 0:
            raise ValueError("Время удержания состояния должно быть конечным неотрицательным числом.")
        if (type(unverified_grace_seconds) not in (int, float)
                or not math.isfinite(unverified_grace_seconds) or unverified_grace_seconds < 1):
            raise ValueError("Время проверки неподтверждённого человека должно быть не меньше секунды.")
        if type(unverified_checks) is not int or unverified_checks < 3:
            raise ValueError("Необходимы как минимум три проверки личности.")
        self.confirm_frames = confirm_frames
        self.cooldown, self.clock = cooldown, clock
        self.unverified_grace_seconds, self.unverified_checks = unverified_grace_seconds, unverified_checks
        self.reset()

    def reset(self) -> None:
        self._stable = "UNKNOWN"
        self._pending: tuple | None = None
        self._hits = 0
        self._switched_at = float("-inf")
        self._visible_since: dict[int, float] = {}
        self._owner_seen: set[int] = set()
        self._identity_epochs: dict[int, int] = {}
        self._candidate_deadlines: dict[int, float] = {}
        self._last_time: float | None = None
        self._solo_subject = None
        self._solo_since = None

    def update(self, tracks: list[TrackedDetection], identities: list[Any]) -> SecurityDecision:
        now = self.clock()
        if not math.isfinite(now) or (self._last_time is not None and now < self._last_time):
            self.reset()
            return SecurityDecision("UNKNOWN", "Ожидание свежих данных", 0, None, None, settled=False)
        self._last_time = now
        active = {track.track_id for track in tracks if track.state == "confirmed" and track.visible}
        self._visible_since = {key: self._visible_since.get(key, now) for key in active}
        self._owner_seen.intersection_update(active)
        self._candidate_deadlines = {key: deadline for key, deadline in self._candidate_deadlines.items()
                                     if key in active}
        self._identity_epochs = {key: value for key, value in self._identity_epochs.items()
                                 if any(track.track_id == key and track.state != "lost" for track in tracks)}
        for identity in identities:
            epoch = getattr(identity, "identity_epoch", None)
            if type(epoch) is int:
                previous = self._identity_epochs.get(identity.track_id)
                if previous is not None and previous != epoch:
                    self._owner_seen.discard(identity.track_id)
                    self._candidate_deadlines.pop(identity.track_id, None)
                    self._visible_since.pop(identity.track_id, None)
                self._identity_epochs[identity.track_id] = epoch
        raw = self._classify(tracks, identities, now)
        subject = None
        if len(tracks) == len(identities) == 1 and tracks[0].track_id in active:
            identity = identities[0]
            epoch = getattr(identity, "identity_epoch", None)
            if identity.track_id == tracks[0].track_id and type(epoch) is int:
                subject = (identity.track_id, epoch)
        if subject != self._solo_subject:
            self._solo_subject = subject
            self._solo_since = now if subject is not None else None
            if subject is not None:
                # Body admission and a first valid face vote may occur in the
                # very same frame. Account for the measured inference time
                # only when the recognizer explicitly attests to that vote.
                proof = getattr(identities[0], "evidence", {})
                vote = proof.get("first_solo_vote_at")
                if (type(vote) in (float, int) and vote == proof.get("checked_at")
                        and vote == proof.get("owner_window_started_at") and proof.get("owner_votes") == 1
                        and 0 <= now-vote < .5):
                    self._solo_since = vote
        if (self._stable == "WARNING" and raw.state in {"SAFE", "OWNER_TRACKED"}
                and any(track.state == "confirmed" and not track.visible for track in tracks)):
            # Hold a previously established incident during a brief occlusion,
            # without turning retained geometry into a new observation.
            self._pending, self._hits = None, 0
            return replace(raw, state="WARNING", kind="ADDITIONAL_PERSON", settled=False,
                           reason="Проверяю, остался ли в кадре дополнительный человек")
        if raw.state == self._stable:
            self._pending, self._hits = None, 0
            return raw
        # An escalation needs repeated evidence about the same visible people.
        # A retained, invisible track or a replacement ID cannot add a vote.
        subjects = (tuple(sorted((key, self._identity_epochs.get(key)) for key in active))
                    if raw.state in {"WARNING", "ALERT"} else ())
        pending = (raw.state, subjects)
        if pending == self._pending:
            self._hits += 1
        else:
            self._pending, self._hits = pending, 1
        if (subject is not None and raw.state == "SAFE" and self._stable in {"UNKNOWN", "NO_PERSON"}):
            proof = getattr(identities[0], "evidence", {})
            first_vote = proof.get("owner_window_started_at")
            votes = proof.get("owner_votes")
            checked = proof.get("checked_at")
            # The same sole, admitted body was observed throughout a full
            # biometric voting window. Count this measured evidence once,
            # instead of waiting for more frames repeating its cached result.
            if (proof.get("biometric_new") is True and proof.get("outcome") == "owner_match"
                    and proof.get("face_quality") == "VALID" and proof.get("non_owner_votes") == 0
                    and type(checked) in (float, int) and checked == proof.get("biometric_at")
                    and 0 <= now-checked < .5
                    and type(first_vote) in (float, int) and self._solo_since <= first_vote <= checked
                    and type(votes) is int and votes >= max(4, self.confirm_frames)):
                self._hits = self.confirm_frames
        # Escalations still require evidence, but are not delayed by cooldown.
        severity = {"UNKNOWN": 0, "OWNER_TRACKED": 0, "NO_PERSON": 0, "SAFE": 0, "WARNING": 1, "ALERT": 2}
        urgent = severity[raw.state] > severity[self._stable]
        if self._hits >= self.confirm_frames and (urgent or now - self._switched_at >= self.cooldown):
            self._stable = raw.state
            self._switched_at = now
            self._pending, self._hits = None, 0
            return replace(raw, changed=True)
        # Один ошибочный кадр не создаёт событие и уведомление. Прежний ALERT /
        # WARNING держится до подтверждения более спокойного состояния.
        provisional = "UNKNOWN" if self._stable in {"SAFE", "OWNER_TRACKED", "NO_PERSON", "UNKNOWN"} else self._stable
        if (raw.state == "OWNER_TRACKED" and self._stable in {"SAFE", "OWNER_TRACKED"}
                or raw.state == "SAFE" and self._stable == "OWNER_TRACKED"):
            provisional = "OWNER_TRACKED"
        # A confirmed second person is already a reason for caution. Showing a
        # provisional WARNING avoids an artificial UNKNOWN between SAFE and
        # WARNING; changed stays False until the event itself is debounced.
        if raw.state == "WARNING" and self._stable in {"SAFE", "OWNER_TRACKED"}:
            provisional = "WARNING"
        return replace(raw, state=provisional, settled=False,
                       reason=f"Проверка изменения состояния ({self._hits}/{self.confirm_frames}): {raw.reason}")

    def _classify(self, tracks: list[TrackedDetection], identities: list[Any], now: float) -> SecurityDecision:
        confirmed = [track for track in tracks if track.state == "confirmed" and track.visible]
        count = len(confirmed)
        confidences = [track.detection.score for track in confirmed
                       if math.isfinite(track.detection.score)]
        confidence = min(confidences) if confidences else None

        def decision(state: str, reason: str, owner: bool | None, kind="UNCERTAIN") -> SecurityDecision:
            return SecurityDecision(state, reason, count, owner, confidence, kind=kind)

        if not confirmed:
            if any(track.state in {"candidate", "confirmed"} for track in tracks):
                return decision("UNKNOWN", "Обнаружение человека ещё подтверждается", None)
            return decision("NO_PERSON", "Людей в кадре нет", False, "NO_PERSON")
        by_id = {identity.track_id: identity for identity in identities}
        statuses = []
        for track in confirmed:
            identity = by_id.get(track.track_id)
            value = getattr(identity, "status", "unknown")
            statuses.append(str(getattr(value, "value", value)).lower())
            if track.visible and statuses[-1] == "owner":
                self._owner_seen.add(track.track_id)
        if "owner" in statuses:
            if count == 1:
                continuity = any(getattr(item, "owner_basis", None) == "OWNER_TRACK_CONTINUITY"
                                 for item in identities if getattr(item, "status", None) == "owner")
                return (decision("OWNER_TRACKED", "Владелец сопровождается; лицо сейчас не подтверждено", None, "OWNER_TRACKED")
                        if continuity else decision("SAFE", "Обнаружен только владелец", True, "OWNER_ONLY"))
            if "stranger" in statuses:
                return decision("WARNING", "Владелец и посторонний находятся у рабочего места", True, "ADDITIONAL_PERSON")
            return decision("WARNING", "Присутствует дополнительный человек, личность которого не подтверждена", True, "ADDITIONAL_PERSON")
        if "owner_tracked" in statuses:
            if count == 1:
                return decision("OWNER_TRACKED", "Владелец сопровождается; требуется повторная проверка лица",
                                None, "OWNER_TRACKED")
            return decision("WARNING", "Обнаружен дополнительный человек; требуется повторная проверка владельца",
                            None, "ADDITIONAL_PERSON")
        if "stranger" in statuses:
            return decision("ALERT", "Подтверждён посторонний человек без владельца", False, "NON_OWNER")
        solo = sum(track.visible for track in tracks if track.state in {"candidate", "confirmed"}) == 1
        for track in confirmed:
            if self._unverified_ready(track.track_id, by_id.get(track.track_id), now, solo):
                return decision("ALERT", "Присутствует неподтверждённый человек: не удалось подтвердить владельца",
                                None, "UNVERIFIED_PERSON")
        if any(getattr(by_id.get(track.track_id), "verification_available", True) is False
               for track in confirmed if track.visible):
            return decision("UNKNOWN", "Идентификация недоступна: проверьте профиль владельца и модели лица", None)
        reason = "Личность не удалось уверенно определить"
        if count == 1:
            identity = by_id.get(confirmed[0].track_id)
            proof = getattr(identity, "evidence", {})
            quality = proof.get("quality_reason")
            outcome = proof.get("outcome")
            cause = proof.get("uncertainty_reason")
            reason = {
                "face_too_small": "Подойдите ближе: лицо слишком маленькое для проверки",
                "face_blurred": "Лицо недостаточно резкое. Посмотрите в камеру без движения",
                "face_too_dark": "Недостаточно света на лице",
                "face_too_bright": "Лицо пересвечено. Измените освещение",
                "extreme_head_pose": "Для повторной проверки посмотрите прямо в камеру",
                "low_detection_confidence": "Лицо видно недостаточно чётко для проверки",
                "eye_region_not_visible": "Лицо частично закрыто. Уберите руку от лица",
            }.get(quality) or {
                "face_not_found": "Лицо сейчас не видно. Для проверки посмотрите в камеру",
                "face_occluded": "Лицо частично закрыто; требуется повторная проверка",
                "owner_match": "Подтверждаю владельца по нескольким свежим изображениям лица",
                "uncertain_match": "Недостаточно сходства с образцами владельца",
                "ambiguous_face_association": "Не удалось сопоставить лицо с человеком. Посмотрите в камеру",
            }.get(outcome, reason)
            if cause == "biometric_reverification_deadline":
                reason = "Срок сопровождения истёк. Посмотрите в камеру для повторной проверки"
        return decision("UNKNOWN", reason, None)

    def _unverified_ready(self, track_id: int, identity: Any, now: float, solo: bool) -> bool:
        """A security timeout is not biometric proof of a different person.

        Only real checks with a working profile/model count. A previously
        confirmed owner on the same continuous track is exempt: covering their
        face can expire SAFE, but cannot itself produce an intruder event.
        """
        if identity is None or not getattr(identity, "verification_available", True):
            return False
        if getattr(identity, "ever_owner_confirmed", track_id in self._owner_seen):
            return False
        attempts = getattr(identity, "identity_checks", 0)
        if type(attempts) is not int or attempts < self.unverified_checks:
            return False
        appeared = getattr(identity, "track_appeared_at", None)
        checked = getattr(identity, "checked_at", None)
        if any(type(value) not in (float, int) or not math.isfinite(value) for value in (appeared, checked)):
            return False
        # An old result cannot escalate while inference is stalled/unavailable.
        if not 0 <= now - checked <= 2.0:
            return False
        since = max(appeared, self._visible_since.get(track_id, now))
        if now - since < self.unverified_grace_seconds:
            return False
        proof = getattr(identity, "evidence", {})
        last_owner_age = proof.get("last_owner_confirmation_age")
        # The body can briefly lose pose/face association while its ID
        # survives. Trust and owner votes have already been revoked. For a
        # single unresolved body, allow one further ordinary verification
        # period, measured from the LAST biometric confirmation. A new epoch
        # has no such timestamp. A verified mismatch bypasses this branch.
        if (solo and type(last_owner_age) in (int, float)
                and 0 <= last_owner_age < 2 * self.unverified_grace_seconds
                and not proof.get("non_owner_votes")):
            return False
        candidate_until = proof.get("candidate_until")
        if (solo and self._stable != "ALERT" and proof.get("owner_votes", 0) > 0
                and not proof.get("non_owner_votes") and type(candidate_until) in (float, int)
                and math.isfinite(candidate_until) and now < candidate_until):
            # Allow the first live owner vote to finish its existing temporal
            # window. Subsequent tentative matches cannot restart that window.
            deadline = self._candidate_deadlines.setdefault(track_id, candidate_until)
            if now < deadline:
                return False
        return True
