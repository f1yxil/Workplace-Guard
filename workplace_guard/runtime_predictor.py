"""Measured CPU-only Ultralytics predictor extension; imports stay lazy.

In the verified upstream version, AutoBackend.warmup() on CPU/native .pt does
not run a forward pass: it only imports torchvision, which imports Dynamo and
SymPy (~3.6 s here). The application already runs a real synthetic prediction
before monitoring. Skip only that redundant CPU preparation, retaining the
upstream forward/preprocess/NMS/results and all real detections.

Ultralytics' own TorchNMS implementation is used when torchvision is absent.
Never replace it or monkeypatch shared upstream classes/functions. An untested
upstream release, accelerator or custom model uses the ordinary predictor.
"""
from __future__ import annotations

from functools import lru_cache
import logging

LOGGER = logging.getLogger(__name__)
VERIFIED_ULTRALYTICS = {"8.4.147"}


@lru_cache(maxsize=4)
def _native_cpu_predictor(base):
    class NativeCPUPredictor(base):
        def setup_model(self, *args, **kwargs):
            super().setup_model(*args, **kwargs)
            backend = getattr(self, "model", None)
            if (getattr(getattr(backend, "device", None), "type", None) == "cpu"
                    and getattr(backend, "format", None) == "pt"
                    and getattr(backend, "fp16", None) is False):
                self.done_warmup = True
                LOGGER.info("YOLO CPU: native FP32 predictor; redundant torchvision-only warmup skipped; "
                            "real application preparation prediction retained")
    NativeCPUPredictor.__name__ = "WorkplaceGuard" + base.__name__
    return NativeCPUPredictor


def cpu_prediction_options(owner):
    """Return public predict() extension options only for verified native YOLO.

    ``owner.cpu_fast_start=False`` is a developer comparison switch. No setting
    or security threshold changes, model downloads or device fallback happen.
    Explicit torch.device('cpu') also prevents select_device('cpu') temporarily
    replacing the application's thread budget during setup and first forward.
    """
    if (not getattr(owner, "cpu_fast_start", True)
            or str(getattr(owner, "device", "")).strip().lower() != "cpu"):
        return {}
    model = getattr(owner, "_model", None)
    if not type(model).__module__.startswith("ultralytics."):
        return {}
    import ultralytics
    if getattr(ultralytics, "__version__", "") not in VERIFIED_ULTRALYTICS:
        return {}
    if getattr(model, "task", None) not in {"detect", "pose"}:
        return {}
    from ultralytics.engine.predictor import BasePredictor
    import torch
    base = model._smart_load("predictor")
    if not isinstance(base, type) or not issubclass(base, BasePredictor):
        return {}
    return {"device": torch.device("cpu"), "predictor": _native_cpu_predictor(base)}
