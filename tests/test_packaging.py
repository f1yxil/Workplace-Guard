"""Regressions for versioned offline builds and safe artifact cleanup."""

import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import struct

import pytest


ROOT = Path(__file__).resolve().parents[1]
HELPERS = runpy.run_path(str(ROOT / "scripts" / "packaging.py"))


@pytest.fixture
def version_project(tmp_path):
    root = tmp_path / "проект с пробелами"
    (root / "workplace_guard").mkdir(parents=True)
    (root / "scripts").mkdir()
    shutil.copyfile(ROOT / "scripts" / "windows_version_info.txt", root / "scripts" / "windows_version_info.txt")
    (root / "workplace_guard" / "version.py").write_text('__version__ = "2.14.7"\n', encoding="utf-8")
    return root


@pytest.mark.skipif(sys.platform != "win32", reason="Windows versioninfo requires native win32api")
def test_windows_resource_follows_version_source_in_unicode_path(version_project):
    from PyInstaller.utils.win32.versioninfo import load_version_info_from_text_file

    output = HELPERS["write_version_resource"](version_project)
    resource = load_version_info_from_text_file(str(output))
    assert resource.ffi.fileVersionMS == (2 << 16) | 14
    assert resource.ffi.fileVersionLS == 7 << 16
    strings = resource.kids[0].kids[0].kids
    assert {item.name: item.val for item in strings}["ProductVersion"] == "2.14.7"
    assert output.parent == version_project / "build" / "generated"


@pytest.mark.parametrize("filename", ["WorkplaceGuard.exe", "WorkplaceGuardCLI.exe"])
@pytest.mark.skipif(sys.platform != "win32", reason="Windows versioninfo requires native win32api")
def test_all_windows_metadata_and_cli_filename_follow_source(version_project, filename):
    from PyInstaller.utils.win32.versioninfo import load_version_info_from_text_file
    output = HELPERS["write_version_resource"](version_project, filename)
    resource = load_version_info_from_text_file(str(output))
    values = {item.name: item.val for item in resource.kids[0].kids[0].kids}
    verifier = runpy.run_path(str(ROOT / "scripts" / "verify_executables.py"))
    verifier["validate_metadata"](filename, values, "2.14.7")
    values["OriginalFilename"] = "Wrong.exe"
    with pytest.raises(ValueError, match="OriginalFilename"):
        verifier["validate_metadata"](filename, values, "2.14.7")


def test_release_notes_follow_version_without_importing_application(version_project):
    (version_project / "docs").mkdir()
    (version_project / "docs" / "RELEASE_NOTES.template.md").write_text("Release @VERSION@", encoding="utf-8")
    notes = HELPERS["write_release_notes"](version_project)
    assert notes.read_text(encoding="utf-8") == "Release 2.14.7"


@pytest.mark.parametrize("value", ['"1.2"', '"1.2.3-beta"', '"65536.2.3"', '"01.2.3"', '123', 'str(123)'])
def test_invalid_version_cannot_create_mismatched_installer_metadata(version_project, value):
    (version_project / "workplace_guard" / "version.py").write_text(f"__version__ = {value}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        HELPERS["write_version_resource"](version_project)
    assert not (version_project / "build").exists()


def test_installer_reads_built_binary_version_and_preserves_user_data():
    source = (ROOT / "installer" / "WorkplaceGuard.iss").read_text(encoding="utf-8")
    assert '#define AppVersion GetStringFileInfo(' in source
    assert 'VersionInfoVersion={#AppFileVersion}' in source
    assert '[UninstallDelete]' not in source
    assert '[InstallDelete]' not in source
    assert 'DestDir: "{app}"' in source
    assert 'Flags: nowait postinstall skipifsilent unchecked runasoriginaluser' in source
    assert 'Name: "desktopicon";' in source and 'Flags: unchecked' in source
    assert 'qwindows.dll' in source


def test_runtime_hook_uses_writable_user_data_and_forces_offline(monkeypatch, tmp_path):
    install = tmp_path / "Program Files" / "Workplace Guard"
    install.mkdir(parents=True)
    data = tmp_path / "данные пользователя"
    monkeypatch.chdir(install)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(data))
    monkeypatch.delenv("YOLO_CONFIG_DIR", raising=False)
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    monkeypatch.setenv("YOLO_AUTOINSTALL", "True")
    monkeypatch.setenv("YOLO_OFFLINE", "False")
    runpy.run_path(str(ROOT / "scripts" / "runtime_hook.py"))
    assert Path(os.environ["YOLO_CONFIG_DIR"]) == data / "ultralytics"
    assert Path(os.environ["MPLCONFIGDIR"]) == data / "matplotlib"
    assert os.environ["YOLO_AUTOINSTALL"] == "False"
    assert os.environ["YOLO_OFFLINE"] == "True"
    assert list(install.iterdir()) == []


def test_windowed_runtime_gives_libraries_safe_streams(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    runpy.run_path(str(ROOT / "scripts" / "runtime_hook.py"))
    for stream in (sys.stdout, sys.stderr):
        assert stream is not None and not stream.isatty()
        stream.write("library initialization")
        stream.flush()
        stream.close()


def test_spec_builds_gui_and_cli_together_with_distinct_subsystems():
    import ast
    tree = ast.parse((ROOT / "WorkplaceGuard.spec").read_text(encoding="utf-8"))
    executables = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "EXE":
            options = {item.arg: item.value.value for item in node.keywords if isinstance(item.value, ast.Constant)}
            executables[options["name"]] = options["console"]
    assert executables == {"WorkplaceGuard": False, "WorkplaceGuardCLI": True}


def test_build_validation_rejects_console_gui_binary(tmp_path):
    verifier = runpy.run_path(str(ROOT / "scripts" / "verify_executables.py"))
    def fake_pe(filename, subsystem):
        header = bytearray(256)
        header[:2] = b"MZ"
        struct.pack_into("<I", header, 0x3C, 64)
        header[64:68] = b"PE\0\0"
        struct.pack_into("<H", header, 64 + 4 + 20 + 68, subsystem)
        (tmp_path / filename).write_bytes(header)
    fake_pe("WorkplaceGuard.exe", 3)
    fake_pe("WorkplaceGuardCLI.exe", 3)
    with pytest.raises(ValueError, match="WorkplaceGuard.exe"):
        verifier["verify"](tmp_path)
    fake_pe("WorkplaceGuard.exe", 2)
    verifier["verify"](tmp_path)


def _powershell(script):
    if sys.platform != "win32":
        pytest.skip("Windows build cleanup is PowerShell-specific")
    shell = shutil.which("powershell.exe")
    if shell is None:
        pytest.skip("Windows PowerShell unavailable")
    return subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )


def _literal(path):
    return "'" + str(path).replace("'", "''") + "'"


def _release(script):
    return _powershell(
        "$ErrorActionPreference = 'Stop'\n"
        f". {_literal(ROOT / 'scripts' / 'release_support.ps1')}\n" + script
    )


def test_inno_selects_current_version_and_refuses_old_compiler():
    result = _release("""
$Old = [pscustomobject]@{ Path='old'; Version=[version]'6.7.0' }
$Current = [pscustomobject]@{ Path='current'; Version=[version]'6.7.3' }
$Selected = Select-InnoCompiler -Compilers @($Old, $Current)
if ($Selected.Path -ne 'current') { throw 'Selected obsolete compiler' }
try { Select-InnoCompiler -Compilers @($Old); exit 2 } catch { Write-Output 'OLD_REFUSED' }
""")
    assert result.returncode == 0, result.stderr
    assert "OLD_REFUSED" in result.stdout


def test_inno_major_upgrade_requires_explicit_opt_in():
    result = _release("""
$Major7 = [pscustomobject]@{ Path='new-major'; Version=[version]'7.0.1' }
try { Select-InnoCompiler -Compilers @($Major7); exit 2 } catch { Write-Output 'MAJOR_REFUSED' }
$Selected = Select-InnoCompiler -Compilers @($Major7) -AllowInno7
if ($Selected.Path -ne 'new-major') { throw 'Explicit opt-in failed' }
""")
    assert result.returncode == 0, result.stderr
    assert "MAJOR_REFUSED" in result.stdout


def test_missing_certificate_is_explicit_unsigned_and_partial_config_fails():
    result = _release("""
$env:WG_SIGN_CERT_SHA1 = ''
$env:WG_SIGN_TIMESTAMP_URL = ''
$env:WG_SIGNTOOL = ''
$Signing = Get-SigningConfiguration
if ($null -ne $Signing) { throw 'Invented signature configuration' }
$env:WG_SIGN_TIMESTAMP_URL = 'https://timestamp.example.invalid'
try { Get-SigningConfiguration; exit 2 } catch { Write-Output 'PARTIAL_REFUSED' }
""")
    assert result.returncode == 0, result.stderr
    assert "unsigned development build" in result.stdout
    assert "PARTIAL_REFUSED" in result.stdout


def test_signing_arguments_use_sha256_rfc3161_and_literal_unicode_path():
    # This is argument construction only; no certificate/signature is created.
    result = _release("""
$Configuration = [pscustomobject]@{
  Thumbprint = ('A' * 40); Store='My'; Machine=$true;
  TimestampUrl='https://timestamp.example.invalid'
}
$Arguments = @(Get-SignToolArguments -Configuration $Configuration -Path 'C:\\данные с пробелами\\WorkplaceGuard.exe')
$Arguments | ConvertTo-Json -Compress
""")
    assert result.returncode == 0, result.stderr
    import json
    arguments = json.loads(result.stdout)
    assert arguments[:5] == ["sign", "/fd", "SHA256", "/td", "SHA256"]
    assert arguments[5:7] == ["/tr", "https://timestamp.example.invalid"]
    assert "/sm" in arguments
    assert arguments[-1].endswith("WorkplaceGuard.exe")
    assert "/p" not in arguments and "/t" not in arguments


def test_bundle_audit_categorizes_and_reports_duplicates_without_mutation(tmp_path):
    audit_helpers = runpy.run_path(str(ROOT / "scripts" / "audit_bundle.py"))
    fixtures = {"_internal/torch/lib/runtime.dll": b"runtime",
                "_internal/torchvision/runtime.pyd": b"runtime",
                "_internal/models/face.onnx": b"weights"}
    for name, content in fixtures.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    report = audit_helpers["audit"](tmp_path)
    assert report["total_bytes"] == 21
    assert report["components_bytes"] == {"PyTorch": 7, "Torchvision": 7, "Models": 7}
    assert report["duplicate_dlls"][0]["redundant_bytes"] == 7
    assert report["extensions_bytes"][".onnx"] == 7
    assert len(report["top_30"]) == 3
    for name, content in fixtures.items():
        assert (tmp_path / name).read_bytes() == content


def test_packaging_excludes_only_unused_polars_paths_and_runs_frozen_validation():
    spec = (ROOT / "WorkplaceGuard.spec").read_text(encoding="utf-8")
    build = (ROOT / "scripts" / "build.ps1").read_text(encoding="utf-8")
    assert '"polars", "_polars_runtime_32"' in spec
    assert "frozen-self-test.txt" in build
    assert "verify_executables.py" in build and "'--version', $AppVersion" in build
    assert build.index("Find-InnoCompiler") < build.index("Remove-Item -LiteralPath")


def _check_cleanup(root):
    return _powershell(
        "$ErrorActionPreference = 'Stop'\n"
        "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()\n"
        f". {_literal(ROOT / 'scripts' / 'build_support.ps1')}\n"
        f"Get-SafeBuildTargets -ProjectRoot {_literal(root)}\n"
    )


def test_clean_targets_are_absolute_and_limited_to_build_and_dist(tmp_path):
    root = tmp_path / "каталог проекта"
    (root / "build" / "nested").mkdir(parents=True)
    (root / "dist").mkdir()
    (root / "build" / "nested" / "artifact.txt").write_text("generated")
    result = _check_cleanup(root)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [str(root / "build"), str(root / "dist")]
    assert (root / "build" / "nested" / "artifact.txt").exists()


def test_clean_refuses_file_named_dist_without_touching_build(tmp_path):
    (tmp_path / "build").mkdir()
    marker = tmp_path / "build" / "keep.txt"
    marker.write_text("keep")
    (tmp_path / "dist").write_text("not an artifact directory")
    result = _check_cleanup(tmp_path)
    assert result.returncode != 0
    assert "not a directory" in result.stderr
    assert marker.read_text() == "keep"


@pytest.mark.parametrize("junction_location", ["build", "dist/nested"])
def test_clean_refuses_junctions_and_does_not_touch_external_data(tmp_path, junction_location):
    root = tmp_path / "project"
    external = tmp_path / "outside"
    root.mkdir()
    external.mkdir()
    marker = external / "keep.txt"
    marker.write_text("private data")
    junction = root / junction_location
    junction.parent.mkdir(parents=True, exist_ok=True)
    created = _powershell(
        "$ErrorActionPreference = 'Stop'\n"
        f"New-Item -ItemType Junction -Path {_literal(junction)} -Target {_literal(external)} | Out-Null"
    )
    assert created.returncode == 0, created.stderr
    try:
        result = _check_cleanup(root)
        assert result.returncode != 0
        assert "reparse point" in result.stderr
        assert marker.read_text() == "private data"
    finally:
        # Remove the junction itself, never recurse through its external target.
        os.rmdir(junction)
