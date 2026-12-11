# -*- mode: python ; coding: utf-8 -*-
"""Native Apple Silicon .app with the same four offline CV models as Windows.

This definition is not evidence of a tested macOS build. Native self-tests,
camera permission checks and signing validation remain mandatory.
"""

from pathlib import Path
import hashlib
import json
import os
import platform
import runpy
import sys

if sys.platform != "darwin" or platform.machine() != "arm64":
    raise SystemExit("Build Workplace Guard for macOS on a native Apple Silicon Mac; cross-compilation is unsupported.")

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs, copy_metadata
import cv2

root = Path(SPECPATH).resolve()
helpers = runpy.run_path(str(root / "scripts" / "packaging.py"))
version = helpers["read_version"](root)
release_notes = helpers["write_release_notes"](root)

required_assets = [
    (root / "models" / "yolo11n.pt", "models"),
    (root / "models" / "yolo11n-pose.pt", "models"),
    (root / "config" / "defaults.json", "config"),
    (root / "config" / "face-models.json", "config"),
    (Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml", "cv2/data"),
    (root / "assets" / "ui" / "arrow-up.svg", "assets/ui"),
    (root / "assets" / "ui" / "arrow-down.svg", "assets/ui"),
    (root / "assets" / "ui" / "check.svg", "assets/ui"),
]
face_manifest = json.loads((root / "config" / "face-models.json").read_text(encoding="utf-8"))
for filename, asset in face_manifest.items():
    model = root / "models" / filename
    if (not model.is_file() or model.stat().st_size != asset["size_bytes"]
            or hashlib.sha256(model.read_bytes()).hexdigest() != asset["sha256"]):
        raise ValueError(f"Required offline face model is missing or invalid: {filename}.")
    required_assets.extend([(model, "models"), (root / asset["license"], "assets/licenses")])

for source, _ in required_assets:
    if not source.is_file():
        raise FileNotFoundError(f"Required offline asset is missing: {source.name}. Run scripts/build_macos.sh.")

datas = [(str(source), destination) for source, destination in required_assets]
datas.append((str(release_notes), "."))
for filename in ("README.md", "LICENSE", "LICENSE.txt", "THIRD_PARTY_NOTICES.md"):
    source = root / filename
    if source.is_file():
        datas.append((str(source), "."))
manifest = root / "build" / "models-manifest.json"
if manifest.is_file():
    datas.append((str(manifest), "."))

ultralytics_data, binaries, hiddenimports = collect_all("ultralytics")
datas += ultralytics_data
# Authorize through the native bridge, not an optional Qt permissions plugin.
# Validate API availability without requesting access or opening a camera.
from AVFoundation import AVCaptureDevice, AVMediaTypeVideo
if not AVMediaTypeVideo or not all(callable(getattr(AVCaptureDevice, name, None)) for name in (
        "authorizationStatusForMediaType_", "requestAccessForMediaType_completionHandler_")):
    raise RuntimeError("The native AVFoundation camera authorization API is unavailable.")
for distribution_name in ("ultralytics", "torch", "torchvision", "numpy", "opencv-python"):
    datas += copy_metadata(distribution_name)
datas += collect_data_files("torch", includes=["**/LICENSE*", "**/licenses/**"])
# macOS torchvision wheels use _C.so (or _C_stable.so)/image.so rather than lib*.dylib.
# The default hook pattern misses these native operators on some wheels.
torchvision_binaries = collect_dynamic_libs(
    "torchvision", search_patterns=["*.dll", "*.dylib", "*.so", "*.so.*"],
)
if not any(Path(source).name.startswith(("_C.", "_C_stable.")) for source, _ in torchvision_binaries):
    raise RuntimeError("The torchvision native operator library (_C or _C_stable) is missing.")
binaries += torchvision_binaries
hiddenimports += [
    "torch", "torchvision", "torchvision.ops", "cv2", "numpy", "psutil",
    "PySide6", "PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets", "PySide6.QtMultimedia",
    "AVFoundation", "objc",
    "workplace_guard.gui.app", "workplace_guard.gui.dialogs", "workplace_guard.gui.widgets",
    "workplace_guard.gui.diagnostics", "workplace_guard.gui.tasks", "workplace_guard.worker",
    "workplace_guard.pipeline", "workplace_guard.identity", "workplace_guard.events",
    "workplace_guard.settings", "workplace_guard.security", "workplace_guard.benchmark",
    "workplace_guard.performance", "workplace_guard.session", "workplace_guard.demo",
]

signing_identity = os.environ.get("WORKPLACE_GUARD_MAC_SIGN_IDENTITY") or None
entitlements = root / "scripts" / "macos_entitlements.plist"
icon = root / "assets" / "workplace_guard.icns"

analysis = Analysis(
    [str(root / "main.py")],
    pathex=[str(root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(root / "scripts" / "runtime_startup.py"), str(root / "scripts" / "runtime_hook.py")],
    excludes=["pytest", "IPython", "jupyter", "notebook", "tensorboard", "tensorflow",
              "polars", "_polars_runtime_32", "_polars_runtime_64", "_polars_runtime_compat"],
    noarchive=False,
)
archive = PYZ(analysis.pure)
executable = EXE(
    archive, analysis.scripts, [],
    exclude_binaries=True,
    name="WorkplaceGuard",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=True,
    argv_emulation=False,
    target_arch="arm64",
    codesign_identity=signing_identity,
    entitlements_file=str(entitlements),
)
distribution = COLLECT(
    executable, analysis.binaries, analysis.datas,
    strip=False, upx=False, name="WorkplaceGuard",
)
application = BUNDLE(
    distribution,
    name="WorkplaceGuard.app",
    icon=str(icon) if icon.is_file() else None,
    bundle_identifier="org.workplaceguard.app",
    version=version,
    info_plist={
        "CFBundleName": "Workplace Guard",
        "CFBundleDisplayName": "Workplace Guard",
        "CFBundleIdentifier": "org.workplaceguard.app",
        "CFBundleExecutable": "WorkplaceGuard",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": version,
        "NSCameraUsageDescription": "Workplace Guard использует камеру для локального контроля рабочего места и регистрации владельца. Видео не отправляется в интернет.",
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": "14.0",
        "NSPrincipalClass": "NSApplication",
        "LSUIElement": False,
        "NSHumanReadableCopyright": "Copyright © 2026 Workplace Guard Project",
    },
)
