# -*- mode: python ; coding: utf-8 -*-
"""Windows x64 onedir distribution with models and read-only defaults."""

from pathlib import Path
import hashlib
import json
import importlib.util
import runpy

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs, copy_metadata
import cv2


root = Path(SPECPATH)
packaging_helpers = runpy.run_path(str(root / "scripts" / "packaging.py"))
version_resource = packaging_helpers["write_version_resource"](root)
cli_version_resource = packaging_helpers["write_version_resource"](root, "WorkplaceGuardCLI.exe")
release_notes = packaging_helpers["write_release_notes"](root)
required_assets = [
    (root / "build" / "runtime" / "helpers" / "WorkplaceGuardCameraProbe.exe", "helpers"),
    (root / "assets" / "camera_devices" / "metadata.cs", "assets/camera_devices"),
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
    model_path = root / "models" / filename
    if not model_path.is_file() or hashlib.sha256(model_path.read_bytes()).hexdigest() != asset["sha256"]:
        raise ValueError(f"Required face model missing or invalid: {model_path}. Use scripts/build.ps1.")
    required_assets.append((model_path, "models"))
    required_assets.append((root / asset["license"], "assets/licenses"))
for source, _ in required_assets:
    if not source.is_file():
        raise FileNotFoundError(
            f"Required offline asset is missing: {source}. Use scripts/build.ps1."
        )

datas = [(str(source), destination) for source, destination in required_assets]
datas.append((str(release_notes), "."))
for filename in ("README.md", "LICENSE", "LICENSE.txt", "THIRD_PARTY_NOTICES.md"):
    path = root / filename
    if path.is_file():
        datas.append((str(path), "."))
manifest = root / "build" / "models-manifest.json"
if manifest.is_file():
    datas.append((str(manifest), "."))

# Ultralytics resolves model classes dynamically and needs packaged YAML files.
# The maintained PyInstaller hooks collect OpenCV, NumPy, Torch/Torchvision DLLs
# and their transitive dependencies; do not remove Torch DLLs to shrink a build.
ultralytics_datas, binaries, hiddenimports = collect_all("ultralytics")
datas += ultralytics_datas
for distribution in ("ultralytics", "torch", "torchvision", "numpy", "opencv-python"):
    datas += copy_metadata(distribution)
datas += collect_data_files("torch", includes=["**/LICENSE*", "**/licenses/**"])
hiddenimports += [
    "torch", "torchvision", "torchvision.ops", "cv2", "numpy", "psutil",
    "PySide6", "PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets", "PySide6.QtMultimedia",
    "workplace_guard.gui.app", "workplace_guard.gui.dialogs", "workplace_guard.gui.widgets",
    "workplace_guard.worker", "workplace_guard.pipeline", "workplace_guard.events",
    "workplace_guard.benchmark",
    "workplace_guard.performance", "workplace_guard.session", "workplace_guard.demo",
    "workplace_guard.identity", "workplace_guard.settings", "workplace_guard.security",
    "workplace_guard.protection", "workplace_guard.gui.protection", "workplace_guard.device",
    "workplace_guard.gui.diagnostics", "workplace_guard.gui.tasks",
]
# Newer CPU torchvision wheels expose the operator extension as _C_stable.pyd;
# collect it explicitly because generic hooks may only look for torchvision._C.
binaries += collect_dynamic_libs("torchvision")
torchvision_root = Path(next(iter(importlib.util.find_spec("torchvision").submodule_search_locations)))
for filename in ("_C_stable.pyd", "image_stable.pyd"):
    extension = torchvision_root / filename
    if extension.is_file():
        binaries.append((str(extension), "torchvision"))

# PyInstaller places Torch/NumPy MSVC runtimes at the bundle root.  Qt's
# extension is loaded before those packages in ``main.py``; copy the matching
# PySide6 runtimes to the same root so Windows resolves the correct symbols.
pyside_root = Path(next(iter(importlib.util.find_spec("PySide6").submodule_search_locations)))
for runtime in pyside_root.glob("*.dll"):
    if runtime.name.lower().startswith(("msvcp", "vcruntime", "concrt", "vcomp", "vccorlib", "vcamp")):
        binaries.append((str(runtime), "."))

icon = root / "assets" / "workplace_guard.ico"
analysis = Analysis(
    [str(root / "main.py")],
    pathex=[str(root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(root / "scripts" / "runtime_startup.py"), str(root / "scripts" / "runtime_hook.py")],
    # Workplace Guard reads boxes/keypoints directly and exports its own SQLite
    # journal with Python's csv module. Ultralytics' Polars imports are confined
    # to training plots/benchmarks and DataExportMixin.to_df/to_csv/to_json.
    # Source self-test (both real models + face + Qt) was verified with Polars
    # imports blocked; every build must also pass the frozen self-test below.
    excludes=["pytest", "IPython", "jupyter", "notebook", "tensorboard", "tensorflow",
              "polars", "_polars_runtime_32", "_polars_runtime_64", "_polars_runtime_compat"],
    noarchive=False,
)
archive = PYZ(analysis.pure)
executable = EXE(
    archive,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="WorkplaceGuard",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=True,
    version=str(version_resource),
    icon=str(icon) if icon.is_file() else None,
    contents_directory="_internal",
)
# The developer executable uses the same archive and _internal directory.  It
# keeps stdout/exit codes for diagnostics without giving the GUI a console.
cli_executable = EXE(
    archive,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="WorkplaceGuardCLI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    version=str(cli_version_resource),
    icon=str(icon) if icon.is_file() else None,
    contents_directory="_internal",
)
distribution = COLLECT(
    executable,
    cli_executable,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="WorkplaceGuard",
)
