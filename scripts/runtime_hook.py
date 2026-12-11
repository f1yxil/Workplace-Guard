"""Configure bundled third-party libraries before importing application code."""

import os
from pathlib import Path
import sys
import ctypes
import io

_dll_directory_handles = []

# Windowed bootloaders have no standard streams. Third-party libraries may
# call write/flush/isatty unconditionally; provide sinks, never a console.
# Application logging is handled separately by the rotating local log file.
class _WindowlessStream(io.TextIOWrapper):
    def isatty(self):
        # Windows reports NUL as a character device; it is not a terminal.
        return False


for _stream_name in ("stdout", "stderr"):
    if getattr(sys, _stream_name, None) is None:
        setattr(sys, _stream_name, _WindowlessStream(open(os.devnull, "wb", buffering=0), encoding="utf-8"))


# The install directory can be read-only (Program Files). Settings belong to the
# current user, including when launched by an Inno Setup postinstall checkbox.
if sys.platform == "darwin":
    _local_data = Path.home() / "Library" / "Application Support"
elif sys.platform == "win32":
    _local_data = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
else:
    _local_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
_user_data = Path(os.environ.get("WORKPLACE_GUARD_HOME", _local_data / "WorkplaceGuard"))
_config_directory = _user_data / "ultralytics"
os.environ.setdefault("YOLO_CONFIG_DIR", str(_config_directory))
os.environ.setdefault("MPLCONFIGDIR", str(_user_data / "matplotlib"))
try:
    _config_directory.mkdir(parents=True, exist_ok=True)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
except OSError:
    # Let the application present an actionable GUI error or self-test report.
    pass
os.environ["YOLO_AUTOINSTALL"] = "False"
os.environ["YOLO_OFFLINE"] = "True"

# PySide6 ships its own MSVC runtime.  Torch/NumPy also carry DLLs with the
# generic ``msvcp140.dll`` name; registering Qt's directory first prevents
# Windows from loading an incompatible copy when the frozen GUI imports QtCore.
if sys.platform == "win32" and getattr(sys, "frozen", False):
    try:
        _bundle_root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        _qt_directories = [_bundle_root / "PySide6", _bundle_root / "shiboken6", _bundle_root]
        for _qt_directory in reversed(_qt_directories):
            if _qt_directory.is_dir():
                _dll_directory_handles.append(os.add_dll_directory(str(_qt_directory)))
                os.environ["PATH"] = str(_qt_directory) + os.pathsep + os.environ.get("PATH", "")
        # Load the exact Qt CRT by absolute path before any cv2/torch import.
        # This is necessary on machines where a global MSVC runtime is older.
        for _runtime_name in ("MSVCP140.dll", "VCRUNTIME140.dll", "VCRUNTIME140_1.dll"):
            _runtime_path = _bundle_root / "PySide6" / _runtime_name
            if _runtime_path.is_file():
                try:
                    ctypes.WinDLL(str(_runtime_path))
                except OSError:
                    pass
    except (OSError, TypeError):
        pass
