"""Compile the sole administrator installer without creating/executing Setup.

The miniature bundle only supplies metadata and file-existence fixtures.  These
checks exercise the real Inno preprocessor, not runtime model compatibility.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def inno_compiler():
    if sys.platform != "win32":
        pytest.skip("Inno Setup scope compilation is Windows-specific")
    candidates = [os.environ.get("WG_ISCC"), shutil.which("ISCC.exe")]
    for root in (os.environ.get("LOCALAPPDATA"), os.environ.get("ProgramFiles(x86)"),
                 os.environ.get("ProgramFiles")):
        if root:
            base = Path(root) / "Programs" if root == os.environ.get("LOCALAPPDATA") else Path(root)
            candidates.append(str(base / "Inno Setup 6" / "ISCC.exe"))
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    pytest.skip("Inno Setup compiler unavailable; run the documented manual scope checklist")


@pytest.fixture(scope="module")
def prepared_admin(inno_compiler, tmp_path_factory):
    project = tmp_path_factory.mktemp("один установщик с пробелами")
    installer = project / "installer"
    installer.mkdir()
    bundle = project / "dist" / "WorkplaceGuard"
    bundle.mkdir(parents=True)
    # Use a real small Windows PE for GetStringFileInfo/GetFileVersion only.
    shutil.copyfile(sys.executable, bundle / "WorkplaceGuard.exe")
    (bundle / "WorkplaceGuardCLI.exe").write_bytes(b"metadata fixture")
    required = (
        "models/yolo11n.pt", "models/yolo11n-pose.pt",
        "models/face_detection_yunet_2023mar.onnx",
        "models/face_recognition_sface_2021dec.onnx",
        "cv2/data/haarcascade_frontalface_default.xml",
        "config/defaults.json", "config/face-models.json",
        "PySide6/plugins/platforms/qwindows.dll",
        "assets/ui/arrow-up.svg", "assets/ui/arrow-down.svg", "assets/ui/check.svg",
        "helpers/WorkplaceGuardCameraProbe.exe", "assets/camera_devices/metadata.cs",
    )
    for relative in required:
        target = bundle / "_internal" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fixture")
    source = (ROOT / "installer" / "WorkplaceGuard.iss").read_text(encoding="utf-8")
    results = {}
    for scope in ("default", "all-users"):
        preprocessed = installer / (scope + ".preprocessed.iss")
        script = installer / (scope + ".iss")
        script.write_text(source + f'\n#expr SaveToFile("{preprocessed}")\n', encoding="utf-8-sig")
        scope_args = [] if scope == "default" else [f"/DInstallScope={scope}"]
        result = subprocess.run(
            [str(inno_compiler), "/O-", "/Q", *scope_args, str(script)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert preprocessed.is_file(), "Inno did not export the interpreted installer source"
        results[scope] = preprocessed.read_text(encoding="utf-8-sig")
    assert not list(project.rglob("*Setup*.exe")), "Scope validation must not build an installer"
    return results


def setup_values(text):
    section = text.split("[Setup]", 1)[1].split("[Languages]", 1)[0]
    return dict(re.findall(r"^([A-Za-z][A-Za-z0-9]*)=(.*)$", section, flags=re.MULTILINE))


def test_default_and_explicit_admin_preprocess_to_same_configuration(prepared_admin):
    assert set(prepared_admin) == {"default", "all-users"}
    assert setup_values(prepared_admin["default"]) == setup_values(prepared_admin["all-users"])


@pytest.mark.parametrize("scope", ["current-user", "unexpected-scope"])
def test_retired_or_unknown_install_scope_is_rejected_before_packaging(inno_compiler, tmp_path, scope):
    script = tmp_path / "invalid-scope.iss"
    script.write_text((ROOT / "installer" / "WorkplaceGuard.iss").read_text(encoding="utf-8"),
                      encoding="utf-8-sig")
    result = subprocess.run(
        [str(inno_compiler), "/O-", "/Q", f"/DInstallScope={scope}", str(script)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    assert result.returncode != 0
    assert "Only the all-users administrator installer is supported" in result.stdout + result.stderr
    assert not list(tmp_path.rglob("*.exe"))


def test_administrator_setup_retains_existing_upgrade_identity(prepared_admin):
    all_users = setup_values(prepared_admin["default"])
    assert all_users["AppId"] == "{{BE416CBB-64C3-43F8-B462-A37BBFC1C793}"
    assert all_users["PrivilegesRequired"] == "admin"
    assert all_users["DefaultDirName"] == "{autopf}\\Workplace Guard"
    assert "PrivilegesRequiredOverridesAllowed" not in all_users


def test_only_main_installer_name_and_consistent_version_are_produced(prepared_admin):
    all_users = setup_values(prepared_admin["default"])
    assert all_users["AppVersion"] == all_users["VersionInfoProductVersion"]
    assert all_users["OutputBaseFilename"] == f'WorkplaceGuard-Setup-v{all_users["AppVersion"]}'
    assert "CurrentUser" not in all_users["VersionInfoOriginalFileName"]


def test_shortcuts_target_gui_and_uninstall_preserves_runtime_data(prepared_admin):
    source = prepared_admin["default"]
    assert '[UninstallDelete]' not in source and '[InstallDelete]' not in source
    assert 'Name: "{autoprograms}\\Workplace Guard"; Filename: "{app}\\WorkplaceGuard.exe"' in source
    assert 'Name: "{autodesktop}\\Workplace Guard"; Filename: "{app}\\WorkplaceGuard.exe"' in source
    assert 'Flags: nowait postinstall skipifsilent unchecked runasoriginaluser' in source
    files = source.split("[Files]", 1)[1].split("[Icons]", 1)[0]
    assert 'DestDir: "{app}"' in files
    assert '{localappdata}' not in files.lower()


@pytest.fixture
def short_inno_project():
    # ISPP's FileExists does not resolve all >MAX_PATH names even when Python
    # can create them. Keep compiler fixtures under a short isolated system
    # temp root rather than nesting them under --basetemp/build/validation/UUID.
    # Unicode and spaces remain intentional parts of the exercised path.
    with tempfile.TemporaryDirectory(prefix="wg-кириллица ") as directory:
        yield Path(directory) / "staged с пробелами"


def test_explicit_staged_distribution_is_used_without_a_canonical_bundle(inno_compiler, short_inno_project):
    project = short_inno_project
    installer = project / "installer"
    installer.mkdir(parents=True)
    bundle = project / ".cache" / "windows-staged-output" / "dist" / "WorkplaceGuard"
    bundle.mkdir(parents=True)
    shutil.copyfile(sys.executable, bundle / "WorkplaceGuard.exe")
    (bundle / "WorkplaceGuardCLI.exe").write_bytes(b"fixture")
    required = (
        "models/yolo11n.pt", "models/yolo11n-pose.pt",
        "models/face_detection_yunet_2023mar.onnx", "models/face_recognition_sface_2021dec.onnx",
        "cv2/data/haarcascade_frontalface_default.xml", "config/defaults.json", "config/face-models.json",
        "PySide6/plugins/platforms/qwindows.dll", "assets/ui/arrow-up.svg", "assets/ui/arrow-down.svg",
        "assets/ui/check.svg", "helpers/WorkplaceGuardCameraProbe.exe", "assets/camera_devices/metadata.cs",
    )
    for relative in required:
        path = bundle / "_internal" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    source = (ROOT / "installer" / "WorkplaceGuard.iss").read_text(encoding="utf-8")
    script, preprocessed = installer / "staged.iss", installer / "staged.preprocessed.iss"
    script.write_text(source+f'\n#expr SaveToFile("{preprocessed}")\n', encoding="utf-8-sig")
    result = subprocess.run([str(inno_compiler), "/O-", "/Q", f"/DDistribution={bundle}", str(script)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    assert result.returncode == 0, result.stdout+result.stderr
    text = preprocessed.read_text(encoding="utf-8-sig")
    assert str(bundle) in text
    values = setup_values(text)
    assert values["PrivilegesRequired"] == "admin"
    assert values["OutputDir"].endswith("\\dist\\installer")
    assert not (project / "dist" / "WorkplaceGuard").exists()
    assert not list(project.rglob("*Setup*.exe"))
