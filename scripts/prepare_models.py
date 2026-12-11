"""Prepare and validate offline model assets before packaging (developer tool)."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_READ_VERSION = runpy.run_path(str(PROJECT_ROOT / "scripts" / "packaging.py"))["read_version"]
MODELS = {"yolo11n.pt": "detect", "yolo11n-pose.pt": "pose"}
# Both face models are mandatory: grayscale appearance is not face identity.
# Pinned upstream revisions and published hashes make offline builds auditable.
FACE_MODEL_MANIFEST = PROJECT_ROOT / "config" / "face-models.json"
ASSET_BASE_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0"


def download_model(destination: Path, url: str | None = None, sha256: str | None = None) -> None:
    """Only the build machine downloads assets; keep incomplete files separate."""
    url = url or f"{ASSET_BASE_URL}/{destination.name}"
    partial = destination.with_suffix(destination.suffix + ".download")
    print(f"Downloading {url}", flush=True)
    try:
        request = Request(url, headers={"User-Agent": f"WorkplaceGuard-build/{_READ_VERSION(PROJECT_ROOT)}"})
        with urlopen(request, timeout=30) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        if partial.stat().st_size < 100_000:
            raise RuntimeError(f"Downloaded model is unexpectedly small: {destination.name}")
        if sha256 is not None and hashlib.sha256(partial.read_bytes()).hexdigest() != sha256:
            raise RuntimeError(f"Downloaded model checksum mismatch: {destination.name}")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-download", action="store_true", help="fail if any model is missing")
    args = parser.parse_args(argv)
    model_directory = PROJECT_ROOT / "models"
    model_directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".cache" / "ultralytics"))
    os.environ["YOLO_AUTOINSTALL"] = "False"

    try:
        for filename in MODELS:
            destination = model_directory / filename
            if not destination.is_file():
                if args.no_download:
                    raise FileNotFoundError(
                        f"Missing offline model: {destination}. Run without --no-download."
                    )
                download_model(destination)

        face_models = json.loads(FACE_MODEL_MANIFEST.read_text(encoding="utf-8"))
        validated_face_models = []
        for filename, asset in face_models.items():
            path = model_directory / filename
            if not path.is_file():
                if args.no_download:
                    raise FileNotFoundError(f"Missing required face model: {path}. Run without --no-download.")
                download_model(path, asset["url"], asset["sha256"])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != asset["sha256"] or path.stat().st_size != asset["size_bytes"]:
                raise RuntimeError(f"Face model checksum/size mismatch: {path}. Restore the original model.")
            if not (PROJECT_ROOT / asset["license"]).is_file():
                raise FileNotFoundError(f"Model license is missing: {asset['license']}")
            validated_face_models.append({"file": f"models/{filename}", **asset})

        # Validate actual loading AND CPU execution before spending time packaging.
        # The runtime has no reason to reach the network once assets are bundled.
        os.environ["YOLO_OFFLINE"] = "True"
        import numpy as np
        from ultralytics import YOLO, settings

        settings.update({"sync": False})
        blank = np.zeros((320, 320, 3), dtype=np.uint8)
        manifest = {
            "application_version": __import__("runpy").run_path(str(PROJECT_ROOT / "workplace_guard" / "version.py"))["__version__"],
            "packages": {name: version(name) for name in ("ultralytics", "torch", "torchvision")},
            "models": [],
        }
        for filename, task in MODELS.items():
            path = model_directory / filename
            print(f"Validating {filename} ({task}, CPU)...", flush=True)
            model = YOLO(str(path))
            if model.task != task:
                raise RuntimeError(f"{filename}: expected {task}, found {model.task}")
            model.predict(blank, imgsz=320, device="cpu", verbose=False, save=False)
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest() if sys.version_info >= (3, 11) else hashlib.sha256(source.read()).hexdigest()
            manifest["models"].append({
                "file": f"models/{filename}", "task": task,
                "sha256": digest, "size_bytes": path.stat().st_size,
            })
        # Exercise the exact Unicode-safe loaders used by the installed app.
        sys.path.insert(0, str(PROJECT_ROOT))
        from workplace_guard.identity import FaceIdentity, OwnerProfile, load_face_cascade

        print("Validating required face models (YuNet + SFace, CPU)...", flush=True)
        print(FaceIdentity(OwnerProfile()).self_test_models(), flush=True)
        load_face_cascade().detectMultiScale(np.zeros((64, 64), dtype=np.uint8))
        manifest["models"].extend(validated_face_models)
        manifest_path = PROJECT_ROOT / "build" / "models-manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Offline models are ready. Manifest: {manifest_path}", flush=True)
        return 0
    except Exception as error:
        print(f"Model preparation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
