"""CPU setup extension does not bypass real inference or accelerator warmup."""
from types import SimpleNamespace
import sys
from unittest.mock import Mock

import pytest

from workplace_guard.runtime_predictor import _native_cpu_predictor, cpu_prediction_options


@pytest.mark.parametrize("device,format,half,skip", [
    ("cpu", "pt", False, True), ("cpu", "pt", True, False),
    ("cpu", "onnx", False, False), ("mps", "pt", False, False),
    ("cuda", "pt", False, False), ("cpu", None, False, False),
])
def test_only_verified_native_cpu_fp32_marks_redundant_warmup_done(device, format, half, skip):
    setup = Mock()
    class Base:
        done_warmup = False
        def setup_model(self, *args, **kwargs):
            setup(*args, **kwargs)
            self.model = SimpleNamespace(device=SimpleNamespace(type=device), format=format, fp16=half)
        def __call__(self, frame):
            return ("real forward", frame)
    cls = _native_cpu_predictor(Base)
    obj = cls()
    obj.setup_model("weights", verbose=False)
    assert obj.done_warmup is skip
    setup.assert_called_once_with("weights", verbose=False)
    assert obj("fresh BGR") == ("real forward", "fresh BGR")
    assert _native_cpu_predictor(Base) is cls


def test_setup_failure_is_not_marked_prepared():
    class Broken:
        done_warmup = False
        def setup_model(self):
            raise RuntimeError("real setup failure")
    obj = _native_cpu_predictor(Broken)()
    with pytest.raises(RuntimeError, match="real setup failure"):
        obj.setup_model()
    assert obj.done_warmup is False


@pytest.mark.parametrize("device,enabled", [("mps", True), ("cuda:0", True), ("cpu", False)])
def test_other_devices_and_developer_baseline_keep_standard_predictor(device, enabled):
    assert cpu_prediction_options(SimpleNamespace(device=device, cpu_fast_start=enabled)) == {}


def test_custom_models_do_not_gain_unverified_setup_override():
    assert cpu_prediction_options(SimpleNamespace(device="cpu", _model=Mock())) == {}


def test_unreviewed_upstream_release_falls_back_to_standard_predictor(monkeypatch):
    class External:
        __module__ = "ultralytics.models.yolo.model"
        task = "detect"
        _smart_load = Mock()
    fake = SimpleNamespace(__version__="99.1.0")
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    assert cpu_prediction_options(SimpleNamespace(device="cpu", _model=External())) == {}
    External._smart_load.assert_not_called()
