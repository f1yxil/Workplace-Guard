"""Safe alternate output never cleans a driver-locked canonical distribution."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def literal(path):
    return "'" + str(path).replace("'", "''") + "'"


def shell(script):
    if sys.platform != "win32":
        pytest.skip("PowerShell cleanup is Windows-specific")
    executable = shutil.which("powershell.exe")
    if not executable:
        pytest.skip("PowerShell unavailable")
    return subprocess.run([executable, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command",
        "$ErrorActionPreference='Stop'\n[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new()\n"
        f". {literal(ROOT / 'scripts' / 'build_support.ps1')}\n"+script],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)


def test_staged_cleanup_ignores_canonical_dist_and_preserves_other_cache_files(tmp_path):
    root = tmp_path / "проект с пробелами"
    canonical = root / "dist" / "WorkplaceGuard" / "_internal" / "base_library.zip"
    canonical.parent.mkdir(parents=True)
    canonical.write_bytes(b"canonical locked bundle")
    stage = root / ".cache" / "windows-staged-output" / "dist"
    stage.mkdir(parents=True)
    (stage / "old-generated.bin").write_bytes(b"generated")
    (root / "build").mkdir()
    marker = root / ".cache" / "important-report.json"
    marker.write_text("keep report")
    with canonical.open("rb"):
        result = shell(f"$Targets=@(Get-SafeBuildTargets -ProjectRoot {literal(root)} -StagedOutput)\n"
                       "$Targets\nforeach($Target in $Targets) { if(Test-Path -LiteralPath $Target) { Remove-Item -LiteralPath $Target -Recurse -Force } }")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [str(root / "build"), str(stage)]
    assert canonical.read_bytes() == b"canonical locked bundle"
    assert marker.read_text() == "keep report"
    assert not stage.exists() and not (root / "build").exists()


@pytest.mark.parametrize("location", [".cache", ".cache/windows-staged-output", ".cache/windows-staged-output/dist/nested"])
def test_staged_cleanup_refuses_redirected_ancestors_and_descendants(tmp_path, location):
    root, external = tmp_path / "project", tmp_path / "outside"
    root.mkdir()
    external.mkdir()
    marker = external / "keep.txt"
    marker.write_text("user data")
    (root / "build").mkdir()
    build_marker = root / "build" / "keep.txt"
    build_marker.write_text("must not clean before validation")
    junction = root / location
    junction.parent.mkdir(parents=True, exist_ok=True)
    result = shell(f"New-Item -ItemType Junction -Path {literal(junction)} -Target {literal(external)} | Out-Null")
    assert result.returncode == 0, result.stderr
    try:
        rejected = shell(f"Get-SafeBuildTargets -ProjectRoot {literal(root)} -StagedOutput")
        assert rejected.returncode != 0
        assert "reparse point" in rejected.stderr
        assert marker.read_text() == "user data"
        assert build_marker.exists()
    finally:
        os.rmdir(junction)


def test_build_keeps_staged_validation_equal_to_normal_build():
    source = (ROOT / "scripts" / "build.ps1").read_text(encoding="utf-8")
    assert "[switch]$StagedOutput" in source
    assert "-StagedOutput:$StagedOutput" in source
    for marker in ("'pytest'", "'compileall'", "'--self-test'", "verify_executables.py", "audit_bundle.py"):
        assert marker in source
    assert "'--distpath', $DistributionDirectory" in source
    assert '"/DDistribution=$BundleDirectory"' in source
    assert "$BundleDirectory = Join-Path $DistributionDirectory 'WorkplaceGuard'" in source
    assert '"dist\\installer\\WorkplaceGuard-Setup-v$AppVersion.exe"' in source
    assert "staged_output = [bool]$StagedOutput" in source
