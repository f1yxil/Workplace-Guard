"""Bounded fallback for explicitly requested, experimental MPS inference.

CPU stays the default. No accelerator is selected automatically and no weights
are reloaded. This helper is shared by person and pose inference; the camera is
never involved in changing the model's execution device.
"""
from __future__ import annotations

import logging
import sys


LOGGER = logging.getLogger(__name__)


def _unsupported_mps(error):
    if not isinstance(error, (RuntimeError, NotImplementedError, AssertionError, ValueError)):
        return False
    message = str(error).lower()
    return "mps" in message and any(marker in message for marker in (
        "not available", "unavailable", "not built", "not compiled", "not implemented",
        "not supported", "does not support", "unsupported", "out of memory",
        "placeholder storage has not been allocated", "invalid cuda",
    ))


def predict_with_device_fallback(owner, **arguments):
    """Preserve the configured CPU budget, including lazy backend creation.

    Ultralytics' select_device('cpu') can replace torch's configured thread
    count during the first prediction. Restoring it here also covers a failed
    MPS setup followed by CPU fallback. Importing this module alone must not
    import torch in the isolated camera process.
    """
    import torch
    cpu_threads = torch.get_num_threads()
    try:
        return _predict_with_mps_fallback(owner, **arguments)
    finally:
        original_error = sys.exc_info()[0] is not None
        try:
            if torch.get_num_threads() != cpu_threads:
                torch.set_num_threads(cpu_threads)
        except Exception as error:
            LOGGER.error("Could not restore the configured inference CPU thread budget (%s)",
                         type(error).__name__)
            if not original_error:
                raise RuntimeError("Не удалось восстановить ограничение CPU для анализа. Перезапустите мониторинг.") from error


def _predict_with_mps_fallback(owner, **arguments):
    """Retry once with the same weights and discard a cached MPS predictor.

    owner.device records CPU only after the transfer succeeds. The caller
    translates failures into its own DetectorError message.
    """
    if getattr(owner, "_device_transition_failed", False):
        raise RuntimeError("The model could not be moved from MPS to CPU; restart analysis with CPU.")
    from .runtime_predictor import cpu_prediction_options
    cpu_options = cpu_prediction_options(owner)
    try:
        return owner._model.predict(**(dict(device=owner.device) | cpu_options), **arguments)
    except Exception as error:
        if (owner.device.strip().lower() != "mps"
                or not owner.allow_mps_fallback or not _unsupported_mps(error)):
            raise
        LOGGER.warning("Experimental MPS inference unavailable; reusing model on CPU (%s)",
                       type(error).__name__)
        owner._model.predictor = None
        try:
            owner._model.to("cpu")
        except Exception:
            # A failed transfer must not claim that CPU inference succeeded, or
            # retry a broken MPS backend forever on subsequent camera frames.
            owner._device_transition_failed = True
            raise
        owner.device = "cpu"
        owner._model.predictor = None
        return owner._model.predict(device="cpu", **arguments)
