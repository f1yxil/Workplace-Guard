"""Bounded diagnostics and honest timings during long-running monitoring."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from workplace_guard.performance import ResourceSampler, Timings


def test_skipped_sface_after_window_rollover_has_no_fabricated_latency():
    timings = Timings()
    for _ in range(160):
        timings.record("sface", .04)
        timings.record("quality_checks", .002)
    checkpoint = timings.checkpoint()
    timings.record("quality_checks", .003)
    assert timings.elapsed_since(checkpoint) == pytest.approx({"quality_checks": .003})
    timings.record("sface", .035)
    assert timings.elapsed_since(checkpoint)["sface"] == pytest.approx(.035)
    row = timings.report()["sface"]
    assert row["samples"] == 120
    assert row["total_calls"] == 161
    assert row["total_ms"] == pytest.approx(6435.)


def test_timing_percentiles_are_actual_measurements_not_delivery_fps():
    timings = Timings()
    for value in (.01, .02, .03, .04, .1):
        timings.record("inference", value)
    row = timings.report()["inference"]
    assert row["p50_ms"] == pytest.approx(30)
    assert row["p95_ms"] == pytest.approx(88)
    assert row["service_fps"] == pytest.approx(25)


def test_parallel_record_and_gui_report_stay_bounded_and_consistent():
    timings = Timings()
    def record():
        for index in range(1200):
            timings.record(f"stage{index % 4}", .001)
    def inspect():
        for _ in range(200):
            assert all(0 < row["samples"] <= 120 for row in timings.report().values())
            checkpoint = timings.checkpoint()
            assert all(value >= 0 for value in timings.elapsed_since(checkpoint).values())
    with ThreadPoolExecutor(3) as executor:
        futures = [executor.submit(record), executor.submit(inspect), executor.submit(inspect)]
        for future in futures:
            future.result()
    assert len(timings.report()) == 4


def test_resource_sampling_is_cached_and_excludes_native_camera_child(monkeypatch):
    import psutil
    process = Mock()
    process.memory_info.return_value = SimpleNamespace(rss=64 * 1024**2)
    process.num_threads.return_value = 5
    factory = Mock(return_value=process)
    monkeypatch.setattr(psutil, "Process", factory)
    at, cpu = [0.], [0.]
    sampler = ResourceSampler(clock=lambda: at[0], cpu_clock=lambda: cpu[0])
    at[0], cpu[0] = 1., .25
    first = sampler.sample()
    assert first["rss_mb"] == 64
    assert first["cpu_core_equivalents"] == .25
    assert "excluded" in first["scope"]
    at[0] = 1.2
    assert sampler.sample() == first
    assert factory.call_count == 1
    at[0], cpu[0] = 2., .75
    assert sampler.sample()["cpu_core_equivalents"] == .5
    assert factory.call_count == 2


def test_optional_telemetry_access_denied_cannot_stop_camera_analysis(monkeypatch):
    import psutil
    monkeypatch.setattr(psutil, "Process", Mock(side_effect=psutil.AccessDenied()))
    result = ResourceSampler().sample()
    assert result["rss_mb"] is None and result["threads"] is None
    assert result["cpu_core_equivalents"] >= 0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1])
def test_invalid_latency_does_not_corrupt_reports(value):
    timings = Timings()
    timings.record("invalid", value)
    assert timings.report() == {}


@pytest.mark.parametrize("visible,minimized", [(False, False), (True, True)])
def test_hidden_preview_does_not_copy_or_draw_frames(visible, minimized):
    from workplace_guard.gui.app import MainWindow
    worker = SimpleNamespace(take_frame=Mock())
    context = SimpleNamespace(worker=worker, _worker_fatal=False, _stopping=False,
                              isVisible=lambda: visible, isMinimized=lambda: minimized)
    MainWindow._poll_worker(context)
    worker.take_frame.assert_not_called()


def test_restored_preview_requests_latest_mailbox_frame_without_inference():
    from workplace_guard.gui.app import MainWindow
    fresh = object()
    worker = SimpleNamespace(take_frame=Mock(return_value=fresh))
    video = SimpleNamespace(set_frame=Mock(), metrics=lambda: {"rendered_frames": 1})
    context = SimpleNamespace(worker=worker, video=video, _metrics={}, _worker_fatal=False,
                              _stopping=False, isVisible=lambda: True, isMinimized=lambda: False)
    MainWindow._poll_worker(context)
    video.set_frame.assert_called_once_with(fresh)
    assert context._metrics["rendered_frames"] == 1
