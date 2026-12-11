"""Validate build definitions, not pretend to build a Mac application on Windows."""
import ast
from pathlib import Path
import plistlib
import re
import hashlib
import json
from types import SimpleNamespace

import cv2
import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_mac_spec_is_parseable_and_has_native_arm64_guard():
    source = (ROOT / "WorkplaceGuard.macos.spec").read_text(encoding="utf-8")
    ast.parse(source)
    assert 'sys.platform != "darwin"' in source
    assert 'target_arch="arm64"' in source
    assert "NSCameraUsageDescription" in source
    assert "console=False" in source
    assert 'helpers["read_version"](root)' in source
    assert "haarcascade_frontalface_default.xml" in source
    assert "face-models.json" in source


def test_mac_builder_embedded_python_checks_compile():
    source = (ROOT / "scripts/build_macos.sh").read_text(encoding="utf-8")
    blocks = re.findall(r"<<'(WG_[A-Z_]+)'\n(.*?)\n\1", source, re.S)
    assert len(blocks) >= 4
    for name, code in blocks:
        compile(code, name, "exec")
    assert "hdiutil create" in source and "hdiutil verify" in source
    assert '--keychain-profile "$NOTARY_PROFILE"' in source
    assert "Windows artifacts" in source or "Windows build/" in source
    assert '"$EXECUTABLE" --self-test' in source


def test_mac_entitlements_allow_camera_without_disabling_security_checks():
    with (ROOT / "scripts/macos_entitlements.plist").open("rb") as handle:
        values = plistlib.load(handle)
    assert values["com.apple.security.device.camera"] is True
    assert "com.apple.security.cs.disable-library-validation" not in values
    assert "com.apple.security.cs.allow-unsigned-executable-memory" not in values


def test_mac_distribution_names_match_documented_installation_contract():
    spec = (ROOT / "WorkplaceGuard.macos.spec").read_text(encoding="utf-8")
    script = (ROOT / "scripts/build_macos.sh").read_text(encoding="utf-8")
    docs = (ROOT / "docs/BUILD_MACOS.md").read_text(encoding="utf-8")
    assert 'name="WorkplaceGuard.app"' in spec
    assert 'APP="$DIST_ROOT/WorkplaceGuard.app"' in script
    assert 'WorkplaceGuard-v$APP_VERSION-macOS-$ARCH.dmg' in script
    assert '"$STAGING/WorkplaceGuard.app"' in script
    assert '"$MOUNT_POINT/WorkplaceGuard.app"' in script
    assert "WorkplaceGuard-v<version>-macOS-arm64.dmg" in docs
    assert "Workplace Guard.app" not in script


def test_mac_signing_errors_cannot_be_silently_accepted():
    script = (ROOT / "scripts/build_macos.sh").read_text(encoding="utf-8")
    assert "export PYINSTALLER_STRICT_BUNDLE_CODESIGN_ERROR=1" in script
    assert "assert_notary_accepted" in script
    assert "codesign --verify --all-architectures --deep --strict" in script


def _execute_mac_spec(*, native_api=None, torchvision_binaries=None):
    """Execute the definition; no Mach-O code or macOS artifact is built."""
    source = (ROOT / "WorkplaceGuard.macos.spec").read_text(encoding="utf-8")
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    calls = {}

    def target(kind):
        def create(*args, **kwargs):
            calls[kind] = (args, kwargs)
            if kind == "Analysis":
                return SimpleNamespace(pure=[], scripts=[], binaries=kwargs["binaries"], datas=kwargs["datas"])
            return SimpleNamespace()
        return create

    version = "1.2.3"
    native_api = native_api if native_api is not None else SimpleNamespace(
        authorizationStatusForMediaType_=lambda _: 0,
        requestAccessForMediaType_completionHandler_=lambda *args: None,
    )
    if torchvision_binaries is None:
        torchvision_binaries = [("/native/torchvision/_C.so", "torchvision"),
                                ("/native/torchvision/image.so", "torchvision")]

    def dynamic_libs(package, **kwargs):
        calls["collect_dynamic_libs"] = (package, kwargs)
        return torchvision_binaries
    scope = {
        "SPECPATH": str(ROOT), "Path": Path, "hashlib": hashlib, "json": json,
        "os": SimpleNamespace(environ={}), "platform": SimpleNamespace(machine=lambda: "arm64"),
        "sys": SimpleNamespace(platform="darwin"), "cv2": cv2,
        "runpy": SimpleNamespace(run_path=lambda _: {"read_version": lambda root: version,
            "write_release_notes": lambda root: root / "RELEASE_NOTES.md"}),
        "collect_all": lambda _: ([], [], []), "collect_dynamic_libs": dynamic_libs,
        "collect_data_files": lambda *args, **kwargs: [], "copy_metadata": lambda _: [],
        "AVCaptureDevice": native_api, "AVMediaTypeVideo": "video",
    }
    scope.update({name: target(name) for name in ("Analysis", "PYZ", "EXE", "COLLECT", "BUNDLE")})
    exec(compile(tree, "WorkplaceGuard.macos.spec", "exec"), scope)
    return calls


def test_entire_mac_spec_resolves_offline_assets_with_build_tools_substituted():
    calls = _execute_mac_spec()
    analysis = calls["Analysis"][1]
    sources = {Path(source).name for source, _ in analysis["datas"]}
    assert {"yolo11n.pt", "yolo11n-pose.pt", "face_detection_yunet_2023mar.onnx",
            "face_recognition_sface_2021dec.onnx", "haarcascade_frontalface_default.xml",
            "defaults.json", "face-models.json"} <= sources
    assert ("/native/torchvision/_C.so", "torchvision") in analysis["binaries"]
    assert ("/native/torchvision/image.so", "torchvision") in analysis["binaries"]
    assert calls["collect_dynamic_libs"] == ("torchvision", {
        "search_patterns": ["*.dll", "*.dylib", "*.so", "*.so.*"],
    })
    assert {"AVFoundation", "objc"} <= set(analysis["hiddenimports"])
    assert [Path(item).name for item in analysis["runtime_hooks"]] == ["runtime_startup.py", "runtime_hook.py"]
    assert calls["EXE"][1]["target_arch"] == "arm64"
    assert calls["EXE"][1]["console"] is False
    bundle = calls["BUNDLE"][1]
    assert bundle["name"] == "WorkplaceGuard.app"
    assert bundle["version"] == bundle["info_plist"]["CFBundleVersion"] == "1.2.3"
    assert bundle["info_plist"]["NSCameraUsageDescription"]
    assert bundle["info_plist"]["LSMinimumSystemVersion"] == "14.0"


def test_macos_builder_checks_native_target_before_installing_dependencies():
    source = (ROOT / "scripts/build_macos.sh").read_text(encoding="utf-8")
    assert source.index('"$PYTHON" "$PROJECT_ROOT/scripts/check_macos_environment.py" --require-venv') < source.index('"$PYTHON" -m pip install')
    assert 'python3.12 -m venv "$PROJECT_ROOT/.venv"' in source
    assert source.index('mkdir -p -- "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"') < source.index("WG_PREFLIGHT")
    assert 'macos_version=platform.mac_ver()[0]' in source


@pytest.mark.parametrize("api", [SimpleNamespace(), SimpleNamespace(
    authorizationStatusForMediaType_=lambda _: 0,
    requestAccessForMediaType_completionHandler_=None,
)])
def test_mac_spec_rejects_missing_native_authorization_api(api):
    with pytest.raises(RuntimeError, match="AVFoundation camera authorization API"):
        _execute_mac_spec(native_api=api)


@pytest.mark.parametrize("libraries", [[], [("/native/torchvision/image.so", "torchvision")],
    [("/native/torchvision/image_stable.so", "torchvision")],
    [("/native/torchvision/_C_stable_typo.so", "torchvision")]])
def test_mac_spec_requires_native_torchvision_operators(libraries):
    with pytest.raises(RuntimeError, match="torchvision native operator library"):
        _execute_mac_spec(torchvision_binaries=libraries)


@pytest.mark.parametrize("operator_name", ["_C.so", "_C.cpython-312-darwin.so",
    "_C_stable.so", "_C_stable.cpython-312-darwin.so"])
def test_mac_spec_accepts_legacy_and_stable_abi_torchvision_operators(operator_name):
    library = (f"/native/torchvision/{operator_name}", "torchvision")
    calls = _execute_mac_spec(torchvision_binaries=[library])
    assert library in calls["Analysis"][1]["binaries"]


def _builder_python_block(name):
    source = (ROOT / "scripts/build_macos.sh").read_text(encoding="utf-8")
    return re.search(r"<<'" + name + r"'\n(.*?)\n" + name, source, re.S).group(1)


def _create_bundle_fixture(app, operator_name="_C.so"):
    info = {"CFBundleShortVersionString": "1.2.3", "CFBundleVersion": "1.2.3",
            "NSCameraUsageDescription": "Local camera", "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "14.0"}
    (app / "Contents").mkdir(parents=True)
    with (app / "Contents/Info.plist").open("wb") as handle:
        plistlib.dump(info, handle)
    resources = app / "Contents/Resources"
    resources.mkdir()
    for name in ("yolo11n.pt", "yolo11n-pose.pt", "face_detection_yunet_2023mar.onnx",
                 "face_recognition_sface_2021dec.onnx", "haarcascade_frontalface_default.xml",
                 "defaults.json", "face-models.json", "libqcocoa.dylib",
                 "arrow-up.svg", "arrow-down.svg", "check.svg"):
        (resources / name).touch()
    for directory, name in (("torchvision", operator_name), ("objc", "_objc.cpython-312-darwin.so")):
        path = app / "Contents/Frameworks" / directory / name
        path.parent.mkdir(parents=True)
        path.touch()


def _check_bundle(app):
    code = _builder_python_block("WG_BUNDLE_CHECK")
    tree = ast.parse(code)
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    scope = {"Path": Path, "plistlib": plistlib,
             "sys": SimpleNamespace(argv=["bundle-check", str(app), "1.2.3"])}
    exec(compile(tree, "WG_BUNDLE_CHECK", "exec"), scope)


@pytest.mark.parametrize("operator_name", ["_C.so", "_C.cpython-312-darwin.so",
    "_C_stable.so", "_C_stable.cpython-312-darwin.so"])
def test_mac_bundle_check_accepts_native_bridge_without_qt_permission_plugin(tmp_path, operator_name):
    app = tmp_path / "WorkplaceGuard.app"
    _create_bundle_fixture(app, operator_name)
    _check_bundle(app)
    assert not list(app.rglob("permissions"))


@pytest.mark.parametrize("missing, message", [
    ("Contents/Frameworks/torchvision/_C.so", "torchvision native operators"),
    ("Contents/Frameworks/objc/_objc.cpython-312-darwin.so", "native PyObjC bridge"),
    ("Contents/Resources/libqcocoa.dylib", "libqcocoa"),
])
def test_mac_bundle_check_keeps_required_native_components(tmp_path, missing, message):
    app = tmp_path / "WorkplaceGuard.app"
    _create_bundle_fixture(app)
    (app / missing).unlink()
    with pytest.raises(AssertionError, match=message):
        _check_bundle(app)


def test_mac_builder_keeps_tests_selftests_and_native_preflight():
    source = (ROOT / "scripts/build_macos.sh").read_text(encoding="utf-8")
    assert '"$PYTHON" -m pytest -q' in source
    assert '"$PYTHON" main.py --self-test' in source
    assert '"$EXECUTABLE" --self-test' in source
    assert "Missing Qt camera permission plugin" not in source
    preflight = _builder_python_block("WG_PREFLIGHT")
    assert '"AVFoundation", "objc"' in preflight
    assert "authorizationStatusForMediaType_" in preflight
    assert "requestAccessForMediaType_completionHandler_" in preflight
    assert "from torchvision.ops import nms" in preflight
    assert source.index('<<\'WG_PREFLIGHT\'') < source.index('rm -rf --')
