"""Source-transfer privacy/integrity and native-environment gate regressions."""
import importlib.util
import json
from pathlib import Path
import shutil
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_helper(filename):
    spec = importlib.util.spec_from_file_location(filename.removesuffix(".py"), ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRANSFER = load_helper("prepare_macos_source.py")
ENVIRONMENT = load_helper("check_macos_environment.py")


@pytest.fixture
def source_tree(tmp_path):
    root = tmp_path / "Исходники проекта"
    root.mkdir()
    for relative in (*TRANSFER.ROOT_FILES, *TRANSFER.EXACT_FILES,
                     *(f"models/{name}" for name in TRANSFER.MODELS)):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("source or fixed runtime asset", encoding="utf-8")
    for directory in TRANSFER.TREE_TYPES:
        (root / directory).mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "scripts/packaging.py", root / "scripts/packaging.py")
    (root / "workplace_guard/version.py").write_text('__version__ = "0.1.0"\n', encoding="utf-8")
    (root / "workplace_guard/identity.py").write_text("# source, not a biometric profile\n", encoding="utf-8")
    (root / "scripts/build_macos.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    return root


def test_transfer_allowlist_excludes_profiles_logs_windows_builds_and_personal_photos(source_tree, tmp_path):
    forbidden = (".venv/Scripts/python.exe", "build/private.txt", "dist/WorkplaceGuard/WorkplaceGuard.exe",
                 "owner/profile.npz", ".cache/WorkplaceGuard/owner/profile.npz", "logs/workplace_guard.log",
                 "data/events.sqlite3", "workplace_guard/__pycache__/identity.pyc",
                 "models/private-embedding.npy", "assets/private-face.png", "tests/face.jpg",
                 "scripts/.env", "workplace_guard/owner/private.py")
    for relative in forbidden:
        file = source_tree / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("PRIVATE_DATA", encoding="utf-8")
    output = tmp_path / "transfer.zip"
    manifest = TRANSFER.prepare_archive(source_tree, output)
    with zipfile.ZipFile(output) as archive:
        names = archive.namelist()
        assert all("WorkplaceGuard/" + relative not in names for relative in forbidden)
        # A recovered checkout must pass the same installer-preservation check
        # run by the native Mac build before PyInstaller starts.
        assert "WorkplaceGuard/.gitignore" in names
        assert "WorkplaceGuard/workplace_guard/identity.py" in names
        assert all("WorkplaceGuard/models/" + name in names for name in TRANSFER.MODELS)
        assert archive.getinfo("WorkplaceGuard/scripts/build_macos.sh").external_attr >> 16 & 0o111
        assert all(b"PRIVATE_DATA" not in archive.read(name) for name in names)
    assert manifest["version"] == "0.1.0"
    assert all(not Path(row["path"]).is_absolute() for row in manifest["files"])


def test_extracted_transfer_verifies_hashes_and_rejects_changes(source_tree, tmp_path):
    output = tmp_path / "transfer.zip"
    manifest = TRANSFER.prepare_archive(source_tree, output)
    with zipfile.ZipFile(output) as archive:
        archive.extractall(tmp_path / "unpacked")
    unpacked = tmp_path / "unpacked/WorkplaceGuard"
    result = TRANSFER.verify_source(unpacked)
    assert result["passed"] and result["verified_files"] == len(manifest["files"])
    (unpacked / "main.py").write_text("damaged transfer", encoding="utf-8")
    with pytest.raises(ValueError, match="Transfer (size|checksum) mismatch"):
        TRANSFER.verify_source(unpacked)


@pytest.mark.parametrize("unsafe", ["../private", "/private", "C:/private", "owner/profile.npz", "..\\private"])
def test_manifest_cannot_escape_source_folder_or_claim_user_profile(source_tree, unsafe):
    manifest = {"files": [{"path": unsafe, "size_bytes": 1, "sha256": "a" * 64}]}
    (source_tree / TRANSFER.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe"):
        TRANSFER.verify_source(source_tree)


def test_source_archive_does_not_replace_existing_file_without_explicit_flag(source_tree, tmp_path):
    output = tmp_path / "transfer.zip"
    output.write_bytes(b"previous archive")
    with pytest.raises(FileExistsError):
        TRANSFER.prepare_archive(source_tree, output)
    assert output.read_bytes() == b"previous archive"


def test_missing_model_stops_transfer_before_creating_output(source_tree, tmp_path):
    (source_tree / "models/yolo11n.pt").unlink()
    with pytest.raises(ValueError, match="Missing or unsafe"):
        TRANSFER.prepare_archive(source_tree, tmp_path / "out.zip")
    assert not (tmp_path / "out.zip").exists()


@pytest.mark.parametrize("options", [
    {"system": "win32"}, {"machine": "x86_64"}, {"macos": "13.6.1"},
    {"macos": ""}, {"python": (3, 11, 9)}, {"python": (3, 14, 0)},
    {"in_venv": False, "require_venv": True},
])
def test_environment_rejects_wrong_os_rosetta_old_macos_and_wrong_python(options):
    values = {"system": "darwin", "machine": "arm64", "macos": "14.7.3",
              "python": (3, 12, 10), "in_venv": True} | options
    report = ENVIRONMENT.inspect_environment(**values)
    assert not report["passed"] and report["errors"]
    assert not report["native_camera_or_mps_tested"]


def test_native_target_preflight_is_not_a_hardware_support_claim():
    report = ENVIRONMENT.inspect_environment(system="darwin", machine="arm64", macos="15.1",
                                             python=(3, 12, 10), in_venv=True, require_venv=True)
    assert report["passed"] and not report["native_camera_or_mps_tested"]
    assert "user" not in json.dumps(report)
