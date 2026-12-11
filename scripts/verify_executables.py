"""Check the Windows PE subsystem of the actual built GUI and CLI binaries."""

from pathlib import Path
import argparse
import ctypes
from ctypes import wintypes
import struct
import sys


def windows_subsystem(path: Path) -> int:
    with path.open("rb") as executable:
        if executable.read(2) != b"MZ":
            raise ValueError(f"Not a Windows executable: {path.name}")
        executable.seek(0x3C)
        offset, = struct.unpack("<I", executable.read(4))
        executable.seek(offset)
        if executable.read(4) != b"PE\0\0":
            raise ValueError(f"Invalid PE header: {path.name}")
        # Subsystem has the same offset in PE32 and PE32+ optional headers.
        executable.seek(offset + 4 + 20 + 68)
        subsystem, = struct.unpack("<H", executable.read(2))
        return subsystem


def version_strings(path: Path) -> dict[str, str]:
    """Read Windows version resources without extra build dependencies."""
    if sys.platform != "win32":
        raise RuntimeError("Windows metadata verification requires Windows")
    library = ctypes.WinDLL("version", use_last_error=True)
    library.GetFileVersionInfoSizeW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    library.GetFileVersionInfoSizeW.restype = wintypes.DWORD
    library.GetFileVersionInfoW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
    library.GetFileVersionInfoW.restype = wintypes.BOOL
    library.VerQueryValueW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.UINT)]
    library.VerQueryValueW.restype = wintypes.BOOL
    unused = wintypes.DWORD()
    size = library.GetFileVersionInfoSizeW(str(path), ctypes.byref(unused))
    if not size:
        raise ValueError(f"Missing Windows version metadata: {path.name}")
    buffer = ctypes.create_string_buffer(size)
    if not library.GetFileVersionInfoW(str(path), 0, size, buffer):
        raise ctypes.WinError(ctypes.get_last_error())
    result = {}
    for key in ("CompanyName", "LegalCopyright", "FileDescription", "FileVersion",
                "OriginalFilename", "ProductName", "ProductVersion"):
        address = ctypes.c_void_p()
        length = wintypes.UINT()
        if library.VerQueryValueW(buffer, f"\\StringFileInfo\\040904B0\\{key}", ctypes.byref(address), ctypes.byref(length)):
            result[key] = ctypes.wstring_at(address.value)
    return result


def validate_metadata(filename: str, actual: dict[str, str], expected_version: str):
    expected = {
        "CompanyName": "Workplace Guard Project",
        "LegalCopyright": "Copyright © 2026 Workplace Guard Project",
        "FileDescription": "Workplace Guard" if filename == "WorkplaceGuard.exe" else "Workplace Guard developer diagnostics",
        "FileVersion": expected_version,
        "OriginalFilename": filename,
        "ProductName": "Workplace Guard",
        "ProductVersion": expected_version,
    }
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"Wrong Windows metadata {key} in {filename}: expected {value!r}")


def verify(directory: Path, expected_version: str | None = None):
    for filename, expected in (("WorkplaceGuard.exe", 2), ("WorkplaceGuardCLI.exe", 3)):
        actual = windows_subsystem(directory / filename)
        if actual != expected:
            raise ValueError(f"Wrong Windows subsystem for {filename}: {actual}; expected {expected}")
        print(f"PASS: {filename} {'GUI (no console)' if expected == 2 else 'console diagnostics'}")
        if expected_version is not None:
            validate_metadata(filename, version_strings(directory / filename), expected_version)
            print(f"PASS: {filename} Windows metadata version {expected_version}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--version")
    options = parser.parse_args()
    verify(options.directory, options.version)
