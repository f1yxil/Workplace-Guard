#!/bin/bash
# Native macOS arm64 builder; never cross-compile or alter Windows artifacts.
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
    printf '%s\n' 'Run this script on macOS. PyInstaller cannot cross-compile a macOS .app from Windows/Linux.' >&2
    exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"
ARCH=arm64
PYTHON=""
SKIP_DEPENDENCIES=0
SKIP_MODEL_DOWNLOAD=0
NOTARIZE=0
usage() {
    printf '%s\n' 'Usage: bash scripts/build_macos.sh [--arch arm64] [--python PATH] [--skip-dependencies] [--skip-model-download] [--notarize]'
}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch|--python)
            [[ $# -ge 2 ]] || { usage >&2; exit 2; }
            if [[ "$1" == --arch ]]; then ARCH="$2"; else PYTHON="$2"; fi
            shift 2 ;;
        --skip-dependencies) SKIP_DEPENDENCIES=1; shift ;;
        --skip-model-download) SKIP_MODEL_DOWNLOAD=1; shift ;;
        --notarize) NOTARIZE=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
[[ "$ARCH" == arm64 && "$(uname -m)" == arm64 ]] || {
    printf '%s\n' 'The initial macOS target is native arm64. Run outside Rosetta on an Apple Silicon Mac.' >&2
    exit 2
}
for tool in hdiutil codesign ditto file lipo plutil; do
    command -v "$tool" >/dev/null || { printf 'Required macOS tool is missing: %s\n' "$tool" >&2; exit 2; }
done

SIGN_IDENTITY="${WORKPLACE_GUARD_MAC_SIGN_IDENTITY:-}"
NOTARY_PROFILE="${WORKPLACE_GUARD_MAC_NOTARY_PROFILE:-}"
if [[ -n "$SIGN_IDENTITY" ]]; then
    # An arbitrary self-signed identity is not a production Developer ID.
    SIGNING_IDENTITIES="$(security find-identity -v -p codesigning)"
    if ! printf '%s\n' "$SIGNING_IDENTITIES" | grep -F -- "$SIGN_IDENTITY" | grep -q 'Developer ID Application:'; then
        printf '%s\n' 'A valid Developer ID Application identity in the login keychain is required for release signing.' >&2
        exit 2
    fi
else
    printf '%s\n' 'WARNING: unsigned development build (macOS ad-hoc signing only; no trusted Developer ID).' >&2
fi
if [[ "$NOTARIZE" == 1 ]]; then
    [[ -n "$SIGN_IDENTITY" && -n "$NOTARY_PROFILE" ]] || {
        printf '%s\n' '--notarize requires a Developer ID identity and WORKPLACE_GUARD_MAC_NOTARY_PROFILE.' >&2
        exit 2
    }
    xcrun --find notarytool >/dev/null
    xcrun --find stapler >/dev/null
fi

if [[ -z "$PYTHON" ]]; then
    PYTHON="$PROJECT_ROOT/.venv/bin/python"
    if [[ ! -x "$PYTHON" ]]; then
        [[ "$SKIP_DEPENDENCIES" == 0 ]] || { printf '%s\n' 'Create a native Python virtual environment first, or pass --python PATH.' >&2; exit 2; }
        [[ ! -d "$PROJECT_ROOT/.venv/Scripts" ]] || {
            printf '%s\n' 'A Windows virtual environment is not portable. Use a separate Mac checkout or --python pointing to a native Mac virtual environment.' >&2
            exit 2
        }
        command -v python3.12 >/dev/null || { printf '%s\n' 'Building requires native Python 3.12 arm64 on macOS 14+. See docs/MACOS_BUILD_AND_TEST.md. End users do not need Python.' >&2; exit 2; }
        python3.12 "$PROJECT_ROOT/scripts/check_macos_environment.py"
        python3.12 -m venv "$PROJECT_ROOT/.venv"
    fi
fi
[[ -x "$PYTHON" ]] || { printf 'Python executable not found: %s\n' "$PYTHON" >&2; exit 2; }
"$PYTHON" "$PROJECT_ROOT/scripts/check_macos_environment.py" --require-venv

cd -- "$PROJECT_ROOT"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export YOLO_AUTOINSTALL=False
export YOLO_OFFLINE=True
export YOLO_CONFIG_DIR="$PROJECT_ROOT/.cache/macos-build/ultralytics"
export MPLCONFIGDIR="$PROJECT_ROOT/.cache/macos-build/matplotlib"
export QT_QPA_PLATFORM=offscreen
export PYINSTALLER_STRICT_BUNDLE_CODESIGN_ERROR=1
# Ultralytics checks the parent before creating its own settings directory.
# Create the declared location before any preflight import, never in the CWD.
mkdir -p -- "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"

if [[ "$SKIP_DEPENDENCIES" == 0 ]]; then
    "$PYTHON" -m pip install -r requirements.txt -r requirements-build.txt
fi

# Check dependencies, native architecture and cleanup boundaries before deleting
# any prior macOS application/DMG. Windows build/ and dist/ contents are retained.
"$PYTHON" - "$PROJECT_ROOT" "$ARCH" <<'WG_PREFLIGHT'
from pathlib import Path
import importlib
import platform
import sys


def safe_cleanup_targets(project):
    project = Path(project).resolve(strict=True)
    if project == project.parent or not (project / "main.py").is_file() or not (project / "WorkplaceGuard.macos.spec").is_file():
        raise ValueError("Not a Workplace Guard project root")
    targets = []
    for relative in (Path("build") / "macos", Path("dist") / "macos"):
        current = project
        for component in relative.parts:
            current = current / component
            if current.is_symlink():
                raise ValueError("Refusing cleanup through a symbolic link")
        expected = project / relative
        if expected.resolve() != expected or not expected.is_relative_to(project):
            raise ValueError("Cleanup path escapes the project")
        targets.append(expected)
    return targets


if __name__ == "__main__":
    assert sys.platform == "darwin" and platform.machine() == sys.argv[2] == "arm64"
    safe_cleanup_targets(sys.argv[1])
    for name in ("cv2", "numpy", "psutil", "torch", "torchvision", "ultralytics", "PySide6.QtCore", "PySide6.QtWidgets", "PySide6.QtMultimedia", "PyInstaller", "pytest", "AVFoundation", "objc"):
        importlib.import_module(name)
    from AVFoundation import AVCaptureDevice, AVMediaTypeVideo
    if not AVMediaTypeVideo or not all(callable(getattr(AVCaptureDevice, name, None)) for name in (
            "authorizationStatusForMediaType_", "requestAccessForMediaType_completionHandler_")):
        raise RuntimeError("The native AVFoundation camera authorization API is unavailable.")
    # Loading operators here catches an incompatible torch/torchvision wheel
    # before deleting an earlier Mac build. No camera or permission prompt.
    import torch
    from torchvision.ops import nms
    assert nms(torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]]),
               torch.tensor([.9, .8]), .5).tolist() == [0]
    print("Native macOS dependencies, AVFoundation authorization, torchvision NMS and cleanup boundaries verified.")
WG_PREFLIGHT

MODEL_ARGUMENTS=("$PROJECT_ROOT/scripts/prepare_models.py")
if [[ "$SKIP_MODEL_DOWNLOAD" == 1 ]]; then MODEL_ARGUMENTS+=(--no-download); fi
"$PYTHON" "${MODEL_ARGUMENTS[@]}"

BUILD_ROOT="$PROJECT_ROOT/build/macos"
DIST_ROOT="$PROJECT_ROOT/dist/macos"
rm -rf -- "$BUILD_ROOT" "$DIST_ROOT"
VALIDATION_ROOT="$BUILD_ROOT/validation"
mkdir -p -- "$VALIDATION_ROOT" "$DIST_ROOT"
export WORKPLACE_GUARD_HOME="$VALIDATION_ROOT/data"

"$PYTHON" -m pytest -q -p no:cacheprovider --basetemp "$VALIDATION_ROOT/pytest"
"$PYTHON" -m compileall -q workplace_guard main.py scripts
"$PYTHON" main.py --self-test --self-test-report "$VALIDATION_ROOT/source-self-test.txt"
APP_VERSION="$("$PYTHON" - "$PROJECT_ROOT" <<'WG_VERSION'
from pathlib import Path
import runpy
import sys
root = Path(sys.argv[1])
print(runpy.run_path(str(root / "scripts" / "packaging.py"))["read_version"](root))
WG_VERSION
)"

"$PYTHON" -m PyInstaller --noconfirm --clean --distpath "$DIST_ROOT" --workpath "$BUILD_ROOT/pyinstaller" "$PROJECT_ROOT/WorkplaceGuard.macos.spec"
APP="$DIST_ROOT/WorkplaceGuard.app"
EXECUTABLE="$APP/Contents/MacOS/WorkplaceGuard"
[[ -x "$EXECUTABLE" ]] || { printf '%s\n' 'The bundled macOS executable is missing.' >&2; exit 1; }
ACTUAL_ARCH="$(lipo -archs "$EXECUTABLE")"
[[ "$ACTUAL_ARCH" == arm64 ]] || { printf 'Unexpected executable architecture: %s\n' "$ACTUAL_ARCH" >&2; exit 1; }
file "$EXECUTABLE" | tee "$VALIDATION_ROOT/executable-architecture.txt"
plutil -lint "$APP/Contents/Info.plist" "$PROJECT_ROOT/scripts/macos_entitlements.plist"
"$PYTHON" - "$APP" "$APP_VERSION" <<'WG_BUNDLE_CHECK'
from pathlib import Path
import plistlib
import sys
app = Path(sys.argv[1])
with (app / "Contents" / "Info.plist").open("rb") as handle:
    info = plistlib.load(handle)
assert info["CFBundleShortVersionString"] == info["CFBundleVersion"] == sys.argv[2]
assert info.get("NSCameraUsageDescription") and info.get("NSHighResolutionCapable") is True
assert info.get("LSMinimumSystemVersion") == "14.0"
for name in ("yolo11n.pt", "yolo11n-pose.pt", "face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx", "haarcascade_frontalface_default.xml", "defaults.json", "face-models.json", "libqcocoa.dylib", "arrow-up.svg", "arrow-down.svg", "check.svg"):
    assert any(app.rglob(name)), f"Missing bundled runtime resource: {name}"
# Qt's optional permissions plugin is not used: gui/permissions.py requests
# access through AVFoundation. Frozen self-test verifies that bridge can import.
assert any(item.name.startswith(("_C.", "_C_stable.")) and ".so" in item.name
           and "torchvision" in item.parts for item in app.rglob("*")), "Missing torchvision native operators"
assert any(item.name.startswith("_objc.") and ".so" in item.name
           and "objc" in item.parts for item in app.rglob("*")), "Missing native PyObjC bridge"
print("Offline models, Haar, Qt Cocoa, torchvision operators and native PyObjC resources verified.")
WG_BUNDLE_CHECK
"$EXECUTABLE" --self-test --self-test-report "$VALIDATION_ROOT/frozen-self-test.txt"

if [[ -n "$SIGN_IDENTITY" ]]; then
    # PyInstaller signs nested binaries with this same identity. Re-sign only
    # the outer app here; do not hide nested signature failures with --deep.
    codesign --force --options runtime --timestamp --entitlements "$SCRIPT_DIR/macos_entitlements.plist" --sign "$SIGN_IDENTITY" "$APP"
fi
codesign --verify --all-architectures --deep --strict --verbose=2 "$APP"

assert_notary_accepted() {
    "$PYTHON" - "$1" <<'WG_NOTARY_STATUS'
from pathlib import Path
import json
import sys
report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if report.get("status") != "Accepted":
    raise SystemExit("Apple notarization was not accepted. Inspect the local notarization report; no distribution is ready.")
WG_NOTARY_STATUS
}

if [[ "$NOTARIZE" == 1 ]]; then
    APP_ZIP="$BUILD_ROOT/notarization-app.zip"
    ditto -c -k --keepParent "$APP" "$APP_ZIP"
    xcrun notarytool submit "$APP_ZIP" --keychain-profile "$NOTARY_PROFILE" --wait --output-format json > "$VALIDATION_ROOT/notarization-app.json"
    assert_notary_accepted "$VALIDATION_ROOT/notarization-app.json"
    xcrun stapler staple "$APP"
    xcrun stapler validate "$APP"
    spctl --assess --type execute --verbose=2 "$APP"
fi

# A DMG is a drag-to-Applications distribution, not an administrator installer.
# The staging tree is copied with ditto so bundle symlinks/signatures survive.
STAGING="$BUILD_ROOT/dmg-staging"
MOUNT_POINT="$BUILD_ROOT/dmg-verification-mount"
DMG="$DIST_ROOT/WorkplaceGuard-v$APP_VERSION-macOS-$ARCH.dmg"
MOUNT_REQUESTED=0
cleanup_mount() {
    status=$?
    trap - EXIT INT TERM
    # Attempt detachment even when attach failed part-way. Do not parse human
    # mount output, which escapes paths differently for spaces/non-ASCII names.
    if [[ "$MOUNT_REQUESTED" == 1 ]]; then
        if ! hdiutil detach "$MOUNT_POINT" -quiet; then
            printf '%s\n' 'WARNING: DMG verification mount could not be detached; unmount it manually.' >&2
            status=1
        fi
    fi
    exit "$status"
}
trap cleanup_mount EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir -p -- "$STAGING" "$MOUNT_POINT"
ditto "$APP" "$STAGING/WorkplaceGuard.app"
ln -s /Applications "$STAGING/Applications"
hdiutil create -volname 'Workplace Guard' -srcfolder "$STAGING" -format UDZO -ov "$DMG"
if [[ -n "$SIGN_IDENTITY" ]]; then
    codesign --force --timestamp --sign "$SIGN_IDENTITY" "$DMG"
    codesign --verify --strict --verbose=2 "$DMG"
fi
if [[ "$NOTARIZE" == 1 ]]; then
    xcrun notarytool submit "$DMG" --keychain-profile "$NOTARY_PROFILE" --wait --output-format json > "$VALIDATION_ROOT/notarization-dmg.json"
    assert_notary_accepted "$VALIDATION_ROOT/notarization-dmg.json"
    xcrun stapler staple "$DMG"
    xcrun stapler validate "$DMG"
fi
hdiutil verify "$DMG"
MOUNT_REQUESTED=1
hdiutil attach "$DMG" -readonly -nobrowse -mountpoint "$MOUNT_POINT"
[[ -x "$MOUNT_POINT/WorkplaceGuard.app/Contents/MacOS/WorkplaceGuard" && -L "$MOUNT_POINT/Applications" ]]
[[ "$(readlink "$MOUNT_POINT/Applications")" == /Applications ]]
codesign --verify --all-architectures --deep --strict "$MOUNT_POINT/WorkplaceGuard.app"
hdiutil detach "$MOUNT_POINT" -quiet
MOUNT_REQUESTED=0
trap - EXIT INT TERM

"$PYTHON" - "$VALIDATION_ROOT/build-report.json" "$APP_VERSION" "$ACTUAL_ARCH" "$NOTARIZE" <<'WG_BUILD_REPORT'
from pathlib import Path
import json
import os
import sys
report = {"version": sys.argv[2], "platform": "macOS", "architecture": sys.argv[3],
          "developer_id_signed": bool(os.environ.get("WORKPLACE_GUARD_MAC_SIGN_IDENTITY")),
          "notarized": sys.argv[4] == "1", "source_self_test": "passed", "frozen_self_test": "passed",
          "camera_hardware_verified": False}
import platform
from importlib.metadata import version
report.update(macos_version=platform.mac_ver()[0], python_version=platform.python_version(),
              packages={name: version(name) for name in ("torch", "torchvision", "opencv-python", "PySide6", "ultralytics")})
Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
WG_BUILD_REPORT
printf 'Application: %s\nDMG: %s\nValidation: %s\n' "$APP" "$DMG" "$VALIDATION_ROOT"
printf '%s\n' 'Native camera permission, registration, monitoring and installed-copy smoke tests are still required on a real Mac.'
if [[ "$NOTARIZE" == 0 ]]; then
    printf '%s\n' 'WARNING: This build is not notarized. Gatekeeper may block distribution to another Mac.' >&2
fi
