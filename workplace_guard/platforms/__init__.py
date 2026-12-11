"""Lazy platform selection shared by Windows and macOS."""
import sys


def get_platform(name=None):
    name = sys.platform if name is None else name
    if name == "win32":
        from .windows import WindowsPlatform
        return WindowsPlatform()
    if name == "darwin":
        from .macos import MacOSPlatform
        return MacOSPlatform()
    from .base import RuntimePlatform
    return RuntimePlatform()


def available_camera_backends():
    return get_platform().camera_backends
