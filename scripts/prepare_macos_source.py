"""Create an allowlisted source/model transfer archive without Git or user data.

Standard library only: this can also verify a freshly unpacked copy on a Mac
before installing CV dependencies. The archive is source, not a macOS binary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import runpy
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("yolo11n.pt", "yolo11n-pose.pt", "face_detection_yunet_2023mar.onnx",
          "face_recognition_sface_2021dec.onnx")
ROOT_FILES = ("main.py", "requirements.txt", "requirements-build.txt", "WorkplaceGuard.spec",
              "WorkplaceGuard.macos.spec", "README.md", "THIRD_PARTY_NOTICES.md", "pytest.ini", ".gitignore")
TREE_TYPES = {"workplace_guard": {".py"}, "scripts": {".py", ".sh", ".ps1", ".plist", ".txt"},
              "tests": {".py"}, "docs": {".md"}, "installer": {".iss"},
              "assets/licenses": {".txt", ".md"}, "assets/ui": {".svg"}, "assets/camera_devices": {".cs"}}
EXACT_FILES = ("config/defaults.json", "config/face-models.json", "assets/workplace_guard.ico",
               "assets/workplace_guard.icns", "assets/workplace_guard.png")
PRIVATE_PARTS = {"owner", "snapshots", "logs", "data", "__pycache__", "build", "dist", "artifacts",
                 ".cache", ".venv", "venv", ".git", ".pytest_cache"}
MANIFEST = "SOURCE_MANIFEST.json"


def _safe_file(root, relative):
    path = root / relative
    current = root
    for part in Path(relative).parts:
        current /= part
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError(f"Refusing a linked source path: {relative}")
    if not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Missing or unsafe source file: {relative}")
    return path


def source_files(root):
    root = Path(root).resolve(strict=True)
    selected = set(ROOT_FILES) | set(EXACT_FILES) | {f"models/{name}" for name in MODELS}
    for optional in ("LICENSE", "LICENSE.txt"):
        if (root / optional).is_file():
            selected.add(optional)
    for directory, extensions in TREE_TYPES.items():
        base = root / directory
        if not base.is_dir():
            raise ValueError(f"Missing source directory: {directory}")
        for folder, directories, files in os.walk(base, followlinks=False):
            directories[:] = [name for name in directories if not name.startswith(".") and name.lower() not in PRIVATE_PARTS]
            for name in files:
                relative = (Path(folder) / name).relative_to(root)
                if (not name.startswith(".") and Path(name).suffix.lower() in extensions
                        and not any(part.lower() in PRIVATE_PARTS for part in relative.parts)):
                    selected.add(relative.as_posix())
    return [(relative, _safe_file(root, relative)) for relative in sorted(selected)]


def prepare_archive(root, destination, *, replace=False):
    root, destination = Path(root).resolve(strict=True), Path(destination).expanduser().resolve()
    if destination.suffix.lower() != ".zip":
        raise ValueError("Choose a separate .zip file for the source archive.")
    if destination.exists() and not replace:
        raise FileExistsError("Archive already exists; use --replace only to replace this source archive.")
    files = source_files(root)
    version = runpy.run_path(str(root / "scripts/packaging.py"))["read_version"](root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".zip.tmp", delete=False) as handle:
            temporary = Path(handle.name)
        manifest = {"version": version, "scope": "source_and_offline_runtime_models_not_a_macOS_binary",
                    "privacy": "allowlist_excludes_user_data_personal_images_profiles_embeddings_and_builds", "files": []}
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for relative, source in files:
                before = source.stat()
                digest = hashlib.sha256()
                item = zipfile.ZipInfo("WorkplaceGuard/" + relative)
                item.create_system = 3
                item.external_attr = ((0o100755 if source.suffix == ".sh" else 0o100644) << 16)
                item.compress_type = zipfile.ZIP_DEFLATED
                size = 0
                with source.open("rb") as stream, archive.open(item, "w") as output:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                        output.write(block)
                        size += len(block)
                after = source.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError(f"Source changed during transfer preparation: {relative}; retry after development stops.")
                manifest["files"].append({"path": relative, "size_bytes": size, "sha256": digest.hexdigest()})
            archive.writestr("WorkplaceGuard/" + MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        if not replace and destination.exists():
            raise FileExistsError("Archive appeared while preparing transfer; it was not replaced.")
        os.replace(temporary, destination)
        temporary = None
        return manifest
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def verify_source(root):
    root = Path(root).resolve(strict=True)
    manifest = json.loads(_safe_file(root, MANIFEST).read_text(encoding="utf-8"))
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Transfer manifest has no source files.")
    seen = set()
    for row in rows:
        relative = row.get("path") if isinstance(row, dict) else None
        if not isinstance(relative, str):
            raise ValueError("Invalid transfer manifest path.")
        path = PurePosixPath(relative)
        if (path.is_absolute() or ".." in path.parts or "\\" in relative or ":" in relative
                or relative in seen or any(part.lower() in PRIVATE_PARTS for part in path.parts)):
            raise ValueError("Unsafe or duplicate transfer manifest path.")
        seen.add(relative)
        source = _safe_file(root, relative)
        if source.stat().st_size != row.get("size_bytes"):
            raise ValueError(f"Transfer size mismatch: {relative}")
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != row.get("sha256"):
            raise ValueError(f"Transfer checksum mismatch: {relative}")
    return {"version": manifest.get("version"), "verified_files": len(rows), "passed": True,
            "scope": "transfer_integrity_only_not_native_model_or_camera_validation"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--verify", type=Path, help="Verify an extracted archive instead of generating one.")
    args = parser.parse_args(argv)
    try:
        if args.verify is not None:
            print(json.dumps(verify_source(args.verify), ensure_ascii=False, indent=2))
        else:
            version = runpy.run_path(str(args.root / "scripts/packaging.py"))["read_version"](args.root)
            output = args.output or args.root / "artifacts/transfer" / f"WorkplaceGuard-source-v{version}-macOS.zip"
            manifest = prepare_archive(args.root, output, replace=args.replace)
            print(json.dumps({"archive": str(output.resolve()), "version": version,
                              "files": len(manifest["files"]), "size_bytes": output.stat().st_size}, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Source transfer failed: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
