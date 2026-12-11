"""Retired installers survive clean builds, without following redirects."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _literal(path):
    return "'" + str(path).replace("'", "''") + "'"


def archive(root):
    if sys.platform != "win32" or not shutil.which("powershell.exe"):
        pytest.skip("Windows build helper requires Windows PowerShell")
    source = ROOT / "scripts" / "build_support.ps1"
    script = ("$ErrorActionPreference = 'Stop'\n"
              "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()\n"
              f". {_literal(source)}\nSave-LegacyInstallers -ProjectRoot {_literal(root)}")
    return subprocess.run([shutil.which("powershell.exe"), "-NoProfile", "-NonInteractive",
                           "-ExecutionPolicy", "Bypass", "-Command", script],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "проект [с] пробелами"
    setup = root / "dist" / "installer"
    setup.mkdir(parents=True)
    return root


def test_archives_only_retired_setup_outside_clean_build_targets(project):
    current_user = project / "dist/installer/WorkplaceGuard-Setup-CurrentUser-v0.1.0.exe"
    current_user.write_bytes(b"previous verified setup")
    main = project / "dist/installer/WorkplaceGuard-Setup-v0.1.0.exe"
    main.write_bytes(b"main installer is handled separately")
    result = archive(project)
    assert result.returncode == 0, result.stderr
    saved = [Path(line) for line in result.stdout.splitlines()]
    assert len(saved) == 1
    assert saved[0].parent == project / "artifacts/legacy-installers"
    assert saved[0].name.startswith("WorkplaceGuard-Setup-CurrentUser-v0.1.0-legacy-")
    assert saved[0].read_bytes() == current_user.read_bytes() == b"previous verified setup"
    assert main.read_bytes() == b"main installer is handled separately"


def test_archives_do_not_overwrite_previous_backups(project):
    source = project / "dist/installer/WorkplaceGuard-Setup-CurrentUser-v0.1.0.exe"
    source.write_bytes(b"first generation")
    first = archive(project)
    assert first.returncode == 0, first.stderr
    source.write_bytes(b"second generation")
    second = archive(project)
    assert second.returncode == 0, second.stderr
    archived = list((project / "artifacts/legacy-installers").glob("*.exe"))
    assert len(archived) == 2
    assert {path.read_bytes() for path in archived} == {b"first generation", b"second generation"}


def test_no_legacy_setup_does_not_create_empty_archives(project):
    (project / "dist/installer/WorkplaceGuard-Setup-v0.1.0.exe").write_bytes(b"current")
    result = archive(project)
    assert result.returncode == 0, result.stderr
    assert not (project / "artifacts").exists()


@pytest.mark.parametrize("redirect", ["artifacts", "artifacts/legacy-installers", "dist/installer"])
def test_archive_refuses_redirects_without_touching_external_files(project, tmp_path, redirect):
    if sys.platform != "win32":
        pytest.skip("Windows junction regression")
    external = tmp_path / "outside"
    external.mkdir()
    marker = external / "keep.txt"
    marker.write_bytes(b"external user data")
    source = project / "dist/installer/WorkplaceGuard-Setup-CurrentUser-v0.1.0.exe"
    if redirect == "dist/installer":
        (project / "dist/installer").rmdir()
        (external / source.name).write_bytes(b"external setup")
    else:
        source.write_bytes(b"local legacy setup")
    junction = project / redirect
    junction.parent.mkdir(parents=True, exist_ok=True)
    shell = shutil.which("powershell.exe")
    if not shell:
        pytest.skip("Windows PowerShell unavailable")
    creation = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command",
        f"New-Item -ItemType Junction -Path {_literal(junction)} -Target {_literal(external)} | Out-Null"],
        capture_output=True, text=True, timeout=30)
    assert creation.returncode == 0, creation.stderr
    try:
        result = archive(project)
        assert result.returncode != 0
        assert "reparse point" in result.stderr
        assert marker.read_bytes() == b"external user data"
        assert not list(external.glob("*-legacy-*.exe"))
        if redirect != "dist/installer":
            assert source.read_bytes() == b"local legacy setup"
    finally:
        os.rmdir(junction)  # Remove only the junction, never its external target.


def test_build_preserves_legacy_before_cleanup_and_produces_one_setup():
    source = (ROOT / "scripts/build.ps1").read_text(encoding="utf-8")
    assert source.index("Save-LegacyInstallers -ProjectRoot") < source.index("Remove-Item -LiteralPath")
    assert "current-user" not in source
    assert "WorkplaceGuard-Setup-CurrentUser" not in source
    assert "artifacts/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
