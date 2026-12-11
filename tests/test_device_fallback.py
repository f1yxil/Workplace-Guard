"""Execution-device regressions with mocks; no native Apple GPU is exercised."""
from types import SimpleNamespace
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection, DetectorError
from workplace_guard.pose_validator import PoseValidator
from workplace_guard.yolo_detector import YOLOPersonDetector


FRAME = np.zeros((64, 64, 3), dtype=np.uint8)


def model_user(monkeypatch, kind, device="mps", **options):
    model = Mock(task=kind, names={0: "person"})
    model.predictor = SimpleNamespace(device="mps")
    loader = Mock(return_value=model)
    monkeypatch.setattr("workplace_guard.yolo_detector._load_model", loader)
    if kind == "detect":
        owner = YOLOPersonDetector(device=device, **options)
        invoke = lambda: owner.detect(FRAME)
    else:
        owner = PoseValidator(device=device, **options)
        invoke = lambda: owner.validate(FRAME, Detection((0, 0, 64, 64), .5))
    return model, loader, owner, invoke


@pytest.mark.parametrize("kind", ["detect", "pose"])
def test_unsupported_mps_operator_falls_back_once_reuses_model_and_discards_cached_backend(monkeypatch, kind):
    model, loader, owner, invoke = model_user(monkeypatch, kind)
    calls = []

    def predict(**arguments):
        calls.append(arguments["device"])
        if arguments["device"] == "mps":
            raise NotImplementedError("aten::example is not implemented for the MPS device")
        if len(calls) == 2:
            assert model.predictor is None
        model.predictor = SimpleNamespace(device="cpu")
        return []

    model.predict.side_effect = predict
    invoke()
    invoke()
    assert calls == ["mps", "cpu", "cpu"]
    assert owner.device == "cpu" and owner.requested_device == "mps"
    model.to.assert_called_once_with("cpu")
    loader.assert_called_once()
    # Exactly the same source arguments are retried, without camera or download.
    assert model.predict.call_args.kwargs["source"].shape[-1] == 3


@pytest.mark.parametrize("kind", ["detect", "pose"])
def test_cpu_failure_after_mps_failure_is_reported_not_converted_to_a_result(monkeypatch, kind):
    model, loader, owner, invoke = model_user(monkeypatch, kind)
    model.predict.side_effect = [RuntimeError("MPS backend is not available"), RuntimeError("CPU failed")]
    with pytest.raises(DetectorError, match="CPU failed"):
        invoke()
    assert owner.device == "cpu"
    assert model.predict.call_count == 2
    model.to.assert_called_once_with("cpu")
    loader.assert_called_once()


@pytest.mark.parametrize("kind", ["detect", "pose"])
def test_explicit_mps_benchmark_can_disable_fallback(monkeypatch, kind):
    model, _, owner, invoke = model_user(monkeypatch, kind, allow_mps_fallback=False)
    model.predict.side_effect = RuntimeError("MPS backend is not available")
    with pytest.raises(DetectorError, match="MPS"):
        invoke()
    assert owner.device == "mps"
    model.predict.assert_called_once()
    model.to.assert_not_called()


@pytest.mark.parametrize("kind", ["detect", "pose"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_other_devices_never_gain_implicit_retry(monkeypatch, kind, device):
    model, _, owner, invoke = model_user(monkeypatch, kind, device=device)
    model.predict.side_effect = RuntimeError("MPS is not available")
    with pytest.raises(DetectorError):
        invoke()
    assert owner.device == device
    model.predict.assert_called_once()
    model.to.assert_not_called()


@pytest.mark.parametrize("kind", ["detect", "pose"])
@pytest.mark.parametrize("error", [RuntimeError("invalid input shape"), TypeError("MPS unsupported argument")])
def test_unrelated_model_bug_is_not_hidden_by_device_switch(monkeypatch, kind, error):
    model, _, owner, invoke = model_user(monkeypatch, kind)
    model.predict.side_effect = error
    with pytest.raises(DetectorError):
        invoke()
    assert owner.device == "mps"
    model.predict.assert_called_once()
    model.to.assert_not_called()


def test_fallback_log_does_not_copy_arbitrary_backend_error_text(monkeypatch, caplog):
    model, _, _, invoke = model_user(monkeypatch, "detect")
    model.predict.side_effect = [RuntimeError("MPS unavailable PRIVATE_BACKEND_PATH"), []]
    invoke()
    assert "reusing model on CPU" in caplog.text
    assert "PRIVATE_BACKEND_PATH" not in caplog.text


@pytest.mark.parametrize("kind", ["detect", "pose"])
def test_failed_cpu_transfer_does_not_claim_cpu_success_or_retry_mps_forever(monkeypatch, kind):
    model, _, owner, invoke = model_user(monkeypatch, kind)
    model.predict.side_effect = RuntimeError("MPS backend is not available")
    model.to.side_effect = RuntimeError("transfer failed")
    with pytest.raises(DetectorError, match="transfer failed"):
        invoke()
    assert owner.device == "mps"
    with pytest.raises(DetectorError, match="could not be moved"):
        invoke()
    model.predict.assert_called_once()
    model.to.assert_called_once_with("cpu")


def thread_runtime(monkeypatch, *, restoration_error=False):
    state = [2]

    def set_threads(value):
        if restoration_error:
            raise RuntimeError("thread runtime unavailable")
        state[0] = value

    runtime = SimpleNamespace(get_num_threads=lambda: state[0], set_num_threads=Mock(side_effect=set_threads))
    monkeypatch.setitem(sys.modules, "torch", runtime)
    return state, runtime


@pytest.mark.parametrize("kind", ["detect", "pose"])
def test_lazy_ultralytics_cpu_setup_cannot_overwrite_configured_thread_budget(monkeypatch, kind):
    threads, runtime = thread_runtime(monkeypatch)
    model, _, _, invoke = model_user(monkeypatch, kind, device="cpu")
    def predict(**arguments):
        threads[0] = 8
        return []
    model.predict.side_effect = predict
    invoke()
    assert threads[0] == 2
    runtime.set_num_threads.assert_called_once_with(2)


def test_threads_are_restored_after_failed_mps_and_cpu_retry(monkeypatch):
    threads, runtime = thread_runtime(monkeypatch)
    model, _, owner, invoke = model_user(monkeypatch, "detect")
    def predict(**arguments):
        threads[0] = 8
        if arguments["device"] == "mps":
            raise RuntimeError("MPS unavailable")
        return []
    model.predict.side_effect = predict
    invoke()
    assert owner.device == "cpu" and threads[0] == 2
    runtime.set_num_threads.assert_called_once_with(2)


def test_failed_inference_still_restores_threads(monkeypatch):
    threads, runtime = thread_runtime(monkeypatch)
    model, _, _, invoke = model_user(monkeypatch, "detect", device="cpu")
    def predict(**arguments):
        threads[0] = 8
        raise RuntimeError("prediction failed")
    model.predict.side_effect = predict
    with pytest.raises(DetectorError, match="prediction failed"):
        invoke()
    assert threads[0] == 2
    runtime.set_num_threads.assert_called_once_with(2)


def test_unchanged_thread_budget_does_not_reset_thread_pool(monkeypatch):
    _, runtime = thread_runtime(monkeypatch)
    model, _, _, invoke = model_user(monkeypatch, "detect", device="cpu")
    model.predict.return_value = []
    invoke()
    runtime.set_num_threads.assert_not_called()


@pytest.mark.parametrize("prediction_fails", [False, True])
def test_thread_restore_failure_is_visible_but_does_not_replace_original_inference_error(monkeypatch, prediction_fails):
    threads, _ = thread_runtime(monkeypatch, restoration_error=True)
    model, _, _, invoke = model_user(monkeypatch, "detect", device="cpu")
    def predict(**arguments):
        threads[0] = 8
        if prediction_fails:
            raise RuntimeError("original inference error")
        return []
    model.predict.side_effect = predict
    expected = "original inference error" if prediction_fails else "ограничение CPU"
    with pytest.raises(DetectorError, match=expected):
        invoke()
