"""Computer-vision components with lazy public imports.

Importing a small utility such as startup profiling must not load OpenCV/Torch
before Qt's Windows DLL bootstrap. Existing public names remain available.
"""

from importlib import import_module


_EXPORTS = {
    "Camera": ".camera", "CameraError": ".camera",
    "Detection": ".detection", "DetectorError": ".detection",
    "HOGPersonDetector": ".detection", "PersonDetector": ".detection",
    "YOLOPersonDetector": ".yolo_detector",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
