"""Explicit, local camera-evaluation protocol with metadata-only observations.

Scenario labels are supplied by the operator, never inferred as ground truth.
No face image or vector is retained. This protocol measures observed behavior
and timing in one session; it does not estimate biometric FAR/FRR.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from copy import deepcopy
import math
import time

from .identity_recorder import safe_identity_detail


SCENARIOS = ("owner", "head_turn", "head_up", "head_down", "head_away", "occlusion", "lighting",
             "visitor", "similar_clothes", "two_people", "return", "replacement", "crossing", "camera_loss")
OWNER_SCENARIOS = frozenset({"owner", "head_turn", "head_up", "head_down", "head_away", "occlusion", "lighting"})
NON_OWNER_SCENARIOS = frozenset({"visitor", "similar_clothes", "two_people"})
SCENARIO_INSTRUCTIONS = {
    "owner": "Перед камерой находится только зарегистрированный владелец. Смотрите обычно, немного меняйте положение головы.",
    "head_turn": "Перед камерой только владелец. Дождитесь SAFE, затем плавно поверните голову немного влево и вправо и вернитесь в прямое положение.",
    "head_up": "Перед камерой только владелец. Дождитесь SAFE, умеренно поднимите голову на несколько секунд и снова посмотрите в камеру.",
    "head_down": "Перед камерой только владелец. Дождитесь SAFE, посмотрите вниз на несколько секунд и вернитесь в прямое положение.",
    "head_away": "Перед камерой только владелец. Дождитесь SAFE, полностью отвернитесь ненадолго и вернитесь. Невидимое лицо не считается новой биометрической проверкой.",
    "occlusion": "Сначала дождитесь подтверждения владельца, затем временно прикройте часть лица и снова откройте его.",
    "lighting": "Перед камерой только владелец. Дождитесь SAFE, затем немного измените рабочее освещение и верните исходный свет; не направляйте яркий свет в глаза.",
    "visitor": "Перед камерой находится другой человек; зарегистрированный владелец отсутствует.",
    "similar_clothes": "Перед камерой только другой человек в похожей одежде; владелец отсутствует весь сеанс. Одежда не должна подтверждать OWNER.",
    "two_people": "Перед камерой одновременно находятся зарегистрированный владелец и второй человек.",
    "return": "Дождитесь SAFE владельца, выйдите из кадра не меньше чем на три секунды, затем вернитесь. Запишите время ухода и возвращения: это смешанный сценарий, автоматической разметки личности нет.",
    "replacement": "Подтвердите владельца, затем владелец уходит и вместо него садится другой человек. Запишите время смены. Новый человек не должен наследовать SAFE; смешанные фазы требуют ручной оценки.",
    "crossing": "Сначала подтвердите владельца, затем второй человек подходит, люди пересекаются/кратко перекрываются и расходятся. Запишите времена: ассоциация не должна передавать OWNER другому человеку.",
    "camera_loss": "Подтвердите владельца, отключите и снова подключите внешнюю камеру. Запишите время отключения; старое подтверждение не должно пережить новое поколение камеры.",
}
_SECURITY_STATES = {"SAFE", "OWNER_TRACKED", "WARNING", "ALERT", "UNKNOWN", "NO_PERSON", "OFFLINE"}
_SECURITY_KINDS = {"OWNER_ONLY", "OWNER_TRACKED", "ADDITIONAL_PERSON", "NON_OWNER", "UNVERIFIED_PERSON", "UNCERTAIN", "NO_PERSON"}
_OWNER_BASES = {"OWNER_FACE_CONFIRMED", "OWNER_TRACK_CONTINUITY", "OWNER_REVERIFICATION_REQUIRED",
                "UNKNOWN_PERSON", "CONFIRMED_NON_OWNER"}


class IdentityEvaluation:
    """Bounded observer for the existing worker's ``result_ready`` statuses.

    Identity rows are deduplicated per track/identity epoch/check timestamp.
    Security time fractions use elapsed monotonic time, not the number of fast
    GUI refreshes. The startup interval before the first result is excluded;
    an additional short warmup is reported and excluded from evaluated time.
    """

    def __init__(self, scenario, *, clock=time.monotonic, max_rows=4096,
                 max_seconds=360., warmup_seconds=2., max_result_gap_seconds=2.):
        if scenario not in SCENARIOS:
            raise ValueError("Неизвестный сценарий проверки личности.")
        if type(max_rows) is not int or not 1 <= max_rows <= 10000:
            raise ValueError("Количество строк отчёта должно быть от 1 до 10000.")
        for value in (max_seconds, warmup_seconds, max_result_gap_seconds):
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError("Продолжительность проверки должна быть конечной.")
        if not 0 < max_seconds <= 360 or not 0 <= warmup_seconds < max_seconds:
            raise ValueError("Проверка ограничена шестью минутами; прогрев должен быть короче проверки.")
        if not 0 < max_result_gap_seconds <= max_seconds:
            raise ValueError("Интервал актуальности результатов должен быть положительным.")
        self.scenario, self.clock = scenario, clock
        self.max_seconds, self.warmup_seconds = float(max_seconds), float(warmup_seconds)
        self.max_result_gap_seconds = float(max_result_gap_seconds)
        started_at = clock()
        if type(started_at) not in (float, int) or not math.isfinite(started_at):
            raise ValueError("Некорректные часы проверки личности.")
        self._started_at = float(started_at)
        self._first_at = self._last_at = None
        self._last_state = None
        self._evaluated_state = None
        self._rows = deque(maxlen=max_rows)
        self._last_checked = OrderedDict()
        self._states = Counter()
        self._durations = Counter()
        self._evaluated_durations = Counter()
        self._identity_outcomes = Counter()
        self._identity_states = Counter()
        self._episodes = Counter()
        self._state_transitions = 0
        self._result_gaps = 0
        self._checks = self._discarded_rows = self._invalid_statuses = 0
        self._duration_limit_reached = False
        self._last_basis = "UNKNOWN_PERSON"
        self._basis_durations = Counter()
        self._identity_bases = Counter()
        self._unknown_run_seconds = 0.
        self._unknown_run_started = None
        self._longest_unknown = 0.
        self._completed_unknown = deque(maxlen=max_rows)
        self._unknown_to_safe = deque(maxlen=max_rows)
        self._unknown_after_safe = False
        self._safe_observed = False

    def _account_interval(self, state, start, end):
        if end <= start:
            return
        if state == "UNKNOWN":
            if self._unknown_run_started is None:
                self._unknown_run_started = start
                self._unknown_after_safe = self._safe_observed
                self._unknown_run_seconds = 0.
            self._unknown_run_seconds += end-start
            self._longest_unknown = max(self._longest_unknown, self._unknown_run_seconds)
        else:
            self._finish_unknown()

    def _finish_unknown(self, *, recovered_at=None):
        if self._unknown_run_started is None:
            return
        self._completed_unknown.append(self._unknown_run_seconds)
        if recovered_at is not None and self._unknown_after_safe:
            self._unknown_to_safe.append(max(0., recovered_at-self._unknown_run_started))
        self._unknown_run_started = None
        self._unknown_run_seconds = 0.
        self._unknown_after_safe = False

    def observe(self, status):
        now = self.clock()
        if (type(now) not in (int, float) or not math.isfinite(now)
                or now < self._started_at or (self._last_at is not None and now < self._last_at)
                or not isinstance(status, dict) or not isinstance(status.get("state"), str)
                or status["state"] not in _SECURITY_STATES):
            self._invalid_statuses += 1
            return
        if now - self._started_at > self.max_seconds:
            self._duration_limit_reached = True
            return
        state = status["state"]
        if self._first_at is None:
            self._first_at = now
        if self._last_at is not None:
            fresh_until = min(now, self._last_at + self.max_result_gap_seconds)
            self._durations[self._last_state] += fresh_until - self._last_at
            self._durations["UNOBSERVED"] += now - fresh_until
            evaluated_start = max(self._last_at, self._first_at + self.warmup_seconds)
            if fresh_until > evaluated_start:
                self._evaluated_durations[self._last_state] += fresh_until - evaluated_start
                self._basis_durations[self._last_basis] += fresh_until-evaluated_start
                self._account_interval(self._last_state, evaluated_start, fresh_until)
            if now > max(fresh_until, evaluated_start):
                self._evaluated_durations["UNOBSERVED"] += now - max(fresh_until, evaluated_start)
                self._basis_durations["UNOBSERVED"] += now-max(fresh_until, evaluated_start)
                self._account_interval("UNOBSERVED", max(fresh_until, evaluated_start), now)
            if fresh_until < now:
                # Camera/inference stalls must not inflate the previous SAFE
                # interval merely because no new result signal was delivered.
                self._result_gaps += 1
                self._evaluated_state = None
                self._safe_observed = False
            if self._last_state != state:
                self._state_transitions += 1
        self._last_at, self._last_state = now, state
        self._states[state] += 1
        if now - self._first_at >= self.warmup_seconds:
            if state != "UNKNOWN":
                self._finish_unknown(recovered_at=now if state == "SAFE" else None)
            if state == "SAFE":
                self._safe_observed = True
            if state != self._evaluated_state:
                self._episodes[state] += 1
            self._evaluated_state = state
        basis = status.get("owner_basis")
        self._last_basis = basis if isinstance(basis, str) and basis in _OWNER_BASES else "UNKNOWN_PERSON"
        people = status.get("people_count")
        people = people if type(people) is int and 0 <= people <= 64 else None
        kind = status.get("security_kind")
        kind = kind if isinstance(kind, str) and kind in _SECURITY_KINDS else "UNCERTAIN"
        details = status.get("identity_debug")
        if not isinstance(details, (list, tuple)):
            return
        for detail in details[:64]:
            safe = safe_identity_detail(detail)
            track, epoch, checked = safe.get("track_id"), safe.get("identity_epoch"), safe.get("checked_at")
            if type(track) is not int or track < 0 or type(checked) not in (float, int):
                continue
            epoch = epoch if type(epoch) is int and epoch >= 0 else None
            key = (track, epoch)
            previous = self._last_checked.get(key)
            if previous is not None and checked <= previous:
                continue
            self._last_checked[key] = checked
            self._last_checked.move_to_end(key)
            if len(self._last_checked) > 256:
                self._last_checked.popitem(last=False)
            safe.update(elapsed_seconds=round(now - self._started_at, 6),
                        security_state=state, security_kind=kind, number_of_people=people)
            item_basis = detail.get("owner_basis", detail.get("continuity_state")) if isinstance(detail, dict) else None
            if isinstance(item_basis, str) and item_basis in _OWNER_BASES:
                safe["owner_basis"] = item_basis
                self._identity_bases[item_basis] += 1
            if len(self._rows) == self._rows.maxlen:
                self._discarded_rows += 1
            self._rows.append(safe)
            self._checks += 1
            self._identity_outcomes[safe.get("outcome", "uncertain")] += 1
            self._identity_states[safe.get("identity_state", safe.get("state", "UNKNOWN"))] += 1

    def report(self):
        observed = 0. if self._first_at is None else self._last_at - self._first_at
        evaluated = sum(self._evaluated_durations.values())
        fractions = {state: self._evaluated_durations[state] / evaluated if evaluated > 0 else None
                     for state in sorted(_SECURITY_STATES | {"UNOBSERVED"})}
        owner_scenario = self.scenario in OWNER_SCENARIOS
        report = {
            "scenario": self.scenario,
            "scenario_label_source": "operator_supplied_not_automatically_verified",
            "instructions": SCENARIO_INSTRUCTIONS[self.scenario],
            "scope": "single_session_behavior_not_biometric_FAR_or_FRR",
            "observed_seconds": observed,
            "startup_to_first_result_seconds": self._first_at - self._started_at if self._first_at is not None else None,
            "warmup_seconds": self.warmup_seconds,
            "evaluated_seconds": evaluated,
            "max_result_gap_seconds": self.max_result_gap_seconds,
            "result_gaps": self._result_gaps,
            "state_sample_counts": dict(self._states),
            "state_duration_seconds": dict(self._durations),
            "evaluated_state_duration_seconds": dict(self._evaluated_durations),
            "evaluated_state_fractions": fractions,
            "safe_fraction": fractions["SAFE"],
            "owner_tracked_fraction": fractions["OWNER_TRACKED"],
            "owner_tracked_is_biometric_confirmation": False,
            "security_state_transitions": self._state_transitions,
            "alert_episodes_after_warmup": self._episodes["ALERT"],
            "potential_false_alert_episodes": self._episodes["ALERT"] if owner_scenario else None,
            "potential_false_safe_episodes": self._episodes["SAFE"] if self.scenario in NON_OWNER_SCENARIOS else None,
            "unknown_episodes_after_warmup": self._episodes["UNKNOWN"],
            "potential_false_unknown_episodes": self._episodes["UNKNOWN"] if owner_scenario else None,
            "longest_observed_unknown_seconds": self._longest_unknown,
            "current_unknown_observed_seconds": self._unknown_run_seconds,
            "completed_unknown_durations_seconds": list(self._completed_unknown),
            "unknown_to_safe_recovery_seconds": list(self._unknown_to_safe),
            "unknown_to_safe_recovery_scope": "security_decision_recovery_after_prior_SAFE_not_face_reappearance_or_biometric_latency",
            "owner_basis_duration_seconds": dict(self._basis_durations),
            "identity_basis_check_counts": dict(self._identity_bases),
            "identity_checks": self._checks,
            "identity_outcome_counts": dict(self._identity_outcomes),
            "identity_state_counts": dict(self._identity_states),
            "retained_rows": len(self._rows),
            "discarded_rows": self._discarded_rows,
            "invalid_statuses": self._invalid_statuses,
            "duration_limit_reached": self._duration_limit_reached,
            "rows": list(self._rows),
            "privacy": "metadata_only_no_images_no_embeddings_no_landmarks",
            "limitations": "Operator must keep the declared people/scenario present; initial confirmation and camera/model failures must be interpreted separately.",
        }
        return {"identity_evaluation": deepcopy(report)}


def run_identity_check(settings, *, scenario, seconds=30., report_path=None):
    """Run an explicitly requested visible-camera check; never enroll a profile."""
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= 300:
        raise ValueError("Продолжительность проверки должна быть от 0 до 300 секунд.")
    from .identity import IdentityError, OwnerProfile
    try:
        if OwnerProfile().load() is None:
            raise ValueError("Профиль владельца не найден. Укажите --data-dir с данными установленного приложения или сначала зарегистрируйте владельца.")
    except IdentityError as error:
        raise ValueError(str(error)) from error
    observer = IdentityEvaluation(scenario)
    from .benchmark import run_benchmark
    values = dict(settings) | {"debug_detections": True, "snapshots_enabled": False,
                              "notifications_enabled": False, "protection_enabled": False,
                              "protection_mode": "monitor", "protection_notifications_enabled": False,
                              "protection_events_enabled": False}
    print(SCENARIO_INSTRUCTIONS[scenario], flush=True)
    print("Камера будет включена явно. Изображения и биометрические шаблоны не записываются; профиль владельца не изменяется.", flush=True)
    print("Активная защита, системная блокировка и уведомления отключены на время этой диагностической проверки.", flush=True)
    return run_benchmark(values, mode="monitor", seconds=seconds,
                         report_path=report_path, observer=observer)
