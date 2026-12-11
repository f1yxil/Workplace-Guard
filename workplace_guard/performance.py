"""Bounded timing summaries and conservative CPU load adaptation."""
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
import time
import math
import threading


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * fraction
    low = int(position)
    return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (position - low)


class Timings:
    def __init__(self):
        self.samples = defaultdict(lambda: deque(maxlen=120))
        self._totals = {}
        self._lock = threading.RLock()

    def record(self, name, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            return
        with self._lock:
            self.samples[name].append(seconds)
            count, total = self._totals.get(name, (0, 0.))
            self._totals[name] = (count + 1, total + seconds)

    def checkpoint(self):
        with self._lock:
            return dict(self._totals)

    def elapsed_since(self, checkpoint):
        """Lifetime counters make a skipped stage stay zero after deque rollover."""
        with self._lock:
            return {name: max(0., total - checkpoint.get(name, (0, 0.))[1])
                    for name, (count, total) in self._totals.items()
                    if count > checkpoint.get(name, (0, 0.))[0]}

    @contextmanager
    def measure(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, time.perf_counter() - start)

    def report(self):
        with self._lock:
            snapshot = {name: tuple(values) for name, values in self.samples.items() if values}
            totals = dict(self._totals)
        return {name: {"samples": len(values), "mean_ms": sum(values) / len(values) * 1000,
                       "max_ms": max(values) * 1000,
                       "p50_ms": percentile(values, .5) * 1000,
                       "p95_ms": percentile(values, .95) * 1000,
                       "total_calls": totals[name][0], "total_ms": totals[name][1] * 1000,
                       "service_fps": len(values) / max(sum(values), 1e-9)}
                for name, values in snapshot.items()}


class ResourceSampler:
    """Bounded, cached process measurements; camera child excluded explicitly."""

    def __init__(self, clock=time.monotonic, cpu_clock=time.process_time):
        self._clock, self._cpu_clock = clock, cpu_clock
        self._last_at, self._last_cpu = clock(), cpu_clock()
        self._cached = {}
        self._lock = threading.Lock()

    def sample(self):
        with self._lock:
            now = self._clock()
            if self._cached and now - self._last_at < .5:
                return dict(self._cached)
            cpu = self._cpu_clock()
            result = {"scope": "application process; native camera child excluded",
                      "cpu_core_equivalents": max(0., cpu-self._last_cpu) / max(now-self._last_at, 1e-9)}
            try:
                import psutil
            except ImportError:
                psutil = None
            telemetry_errors = (OSError, RuntimeError) + ((psutil.Error,) if psutil is not None else ())
            try:
                if psutil is None:
                    raise RuntimeError("Optional process telemetry unavailable")
                process = psutil.Process()
                result.update(rss_mb=process.memory_info().rss / 1024**2,
                              threads=process.num_threads())
            except telemetry_errors:
                result.update(rss_mb=None, threads=None)
            self._last_at, self._last_cpu = now, cpu
            self._cached = result
            return dict(result)


@dataclass
class AdaptivePolicy:
    base_stride: int = 3
    max_fps: float = 10
    level: int = 0
    _slow: int = 0
    _fast: int = 0
    _recovery_window: deque = field(default_factory=lambda: deque(maxlen=30),
                                    init=False, repr=False, compare=False)

    def observe(self, seconds):
        """Shed load quickly, recover from representative mixed CV work.

        Face recognition is deliberately intermittent. Requiring thirty cheap
        *consecutive* YOLO-only calls made recovery impossible even when the
        complete YOLO/face workload fitted the requested throughput budget.
        A fresh thirty-check window reserves 15% average headroom at the next
        faster level and rejects
        any stall longer than two budgets. Thus a regular face/ROI burst may
        exceed one budget, but a long stall cannot be hidden by cheap calls.
        All limits scale with max_fps, not a particular machine.
        """
        try:
            # A coarse monotonic clock can quantize a genuinely short call to
            # zero; retain it, but never accept booleans or nonfinite samples.
            valid = type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0
        except OverflowError:
            valid = False
        if not valid:
            # Missing/broken measurements cannot supply recovery credit or
            # join two slow streaks. Require fresh observations afterwards.
            self._slow = self._fast = 0
            self._recovery_window.clear()
            return
        base_budget = 1.0 / self.max_fps
        # Judge overload against the rate currently requested from the worker.
        # Comparing every level with the original 100ms target made a steady
        # 110ms service ratchet to level3 even when level1's 135ms was enough.
        budget = self.interval
        self._recovery_window.append(seconds)
        # Preserve the existing five-consecutive-slow upward rule.
        if seconds > budget:
            self._slow += 1
            self._fast = 0
        elif seconds < .65 * budget:
            self._fast = min(30, self._fast + 1)
            self._slow = 0
        else:
            self._slow = self._fast = 0
        if self._slow >= 5:
            self.level = min(3, self.level + 1)
            self._slow = self._fast = 0
            self._recovery_window.clear()
            return
        if self.level > 0 and len(self._recovery_window) == 30:
            window = self._recovery_window
            candidate_budget = (1 + .35 * (self.level - 1)) / self.max_fps
            if (sum(window)/len(window) <= .85 * candidate_budget
                    and max(window) <= 2. * base_budget):
                self.level -= 1
                self._slow = self._fast = 0
                # Every further downstep needs thirty NEW checks. Old cheap
                # measurements cannot immediately cascade through all levels.
                self._recovery_window.clear()

    @property
    def stride(self):
        return self.base_stride + self.level

    def stride_for_capture(self, camera_fps):
        """Do not divide a slow 15 FPS stream by the 30 FPS default stride.

        The wall-clock inference cap and load shedding still apply. This only
        avoids unnecessary under-sampling when exposure/driver slows capture.
        """
        if type(camera_fps) not in (int, float) or not math.isfinite(camera_fps) or camera_fps < 1:
            return self.stride
        nominal = min(self.base_stride, max(1, round(camera_fps/self.max_fps)))
        return nominal + self.level

    @property
    def interval(self):
        return (1 + .35 * self.level) / self.max_fps
