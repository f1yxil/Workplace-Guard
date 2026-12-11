"""Read-only size/PE audit. Never deletes or patches bundled files."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct


def pe_properties(path: Path) -> dict:
    with path.open("rb") as stream:
        if stream.read(2) != b"MZ":
            raise ValueError("Not a PE executable")
        stream.seek(0x3C)
        offset, = struct.unpack("<I", stream.read(4))
        stream.seek(offset)
        if stream.read(4) != b"PE\0\0":
            raise ValueError("Invalid PE signature")
        stream.seek(offset + 24 + 64)
        checksum, subsystem, flags = struct.unpack("<IHH", stream.read(8))
        return {"checksum": checksum, "subsystem": subsystem, "aslr": bool(flags & 0x40),
                "dep": bool(flags & 0x100), "high_entropy_va": bool(flags & 0x20),
                "guard_cf": bool(flags & 0x4000)}


def component(relative: Path) -> str:
    parts = relative.parts[1:] if relative.parts[0] == "_internal" else relative.parts
    top = parts[0].lower()
    for category, prefixes in {
        "Torchvision": ("torchvision",), "PyTorch": ("torch",), "OpenCV": ("cv2",),
        "Qt": ("pyside6", "shiboken6"), "Ultralytics": ("ultralytics",),
        "Models": ("models",), "ONNX runtime/packages": ("onnx",),
        "Polars": ("polars", "_polars"), "NumPy": ("numpy",),
    }.items():
        if top.startswith(prefixes):
            return category
    if len(parts) == 1 and relative.suffix.lower() == ".exe":
        return "Application executables"
    return "Other runtime"


def audit(directory: Path) -> dict:
    directory = directory.resolve(strict=True)
    files = []
    categories = defaultdict(int)
    extension_totals = defaultdict(int)
    duplicate_candidates = defaultdict(list)
    for path in directory.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        relative, size = path.relative_to(directory), path.stat().st_size
        files.append({"path": relative.as_posix(), "bytes": size})
        categories[component(relative)] += size
        extension_totals[path.suffix.lower() or "(none)"] += size
        if path.suffix.lower() in (".dll", ".pyd"):
            duplicate_candidates[size].append(path)
    duplicates = []
    for size, paths in duplicate_candidates.items():
        if len(paths) < 2:
            continue
        hashes = defaultdict(list)
        for path in paths:
            with path.open("rb") as stream:
                # Keep the build helper compatible with the supported Python
                # 3.10 minimum (hashlib.file_digest was introduced in 3.11).
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                digest = digest.hexdigest()
            hashes[digest].append(path.relative_to(directory).as_posix())
        for digest, matches in hashes.items():
            if len(matches) > 1:
                duplicates.append({"sha256": digest, "bytes_each": size, "paths": matches,
                                   "redundant_bytes": size * (len(matches) - 1)})
    executables = {}
    for path in directory.glob("*.exe"):
        executables[path.name] = pe_properties(path)
    return {"total_bytes": sum(item["bytes"] for item in files), "file_count": len(files),
            "components_bytes": dict(sorted(categories.items(), key=lambda item: -item[1])),
            "extensions_bytes": dict(sorted(extension_totals.items(), key=lambda item: -item[1])),
            "top_30": sorted(files, key=lambda item: -item["bytes"])[:30],
            "duplicate_dlls": sorted(duplicates, key=lambda item: -item["redundant_bytes"]),
            "pe": executables,
            "note": "Extension totals overlap component totals. Duplicate DLLs are reported, not removed; loader paths can require them."}


def markdown(report: dict) -> str:
    lines = ["# Аудит Windows bundle", "", f"Общий размер: {report['total_bytes'] / 2**20:.2f} MiB; файлов: {report['file_count']}.",
             "", "| Компонент | MiB |", "|---|---:|"]
    lines += [f"| {key} | {value / 2**20:.2f} |" for key, value in report["components_bytes"].items()]
    lines += ["", "Размер DLL: %.2f MiB; ONNX-файлов: %.2f MiB (уже входят в компоненты выше)." % (
        report["extensions_bytes"].get(".dll", 0) / 2**20, report["extensions_bytes"].get(".onnx", 0) / 2**20),
        "", "## 30 крупнейших файлов", "", "| Файл | MiB |", "|---|---:|"]
    lines += [f"| `{item['path']}` | {item['bytes'] / 2**20:.2f} |" for item in report["top_30"]]
    lines += ["", "## PE", "", "```json", json.dumps(report["pe"], indent=2), "```", "",
              "Совпадающие DLL перечислены в JSON. Автоматическое удаление не выполняется: каталоги загрузки могут требовать копии.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    options = parser.parse_args()
    report = audit(options.directory)
    options.json.parent.mkdir(parents=True, exist_ok=True)
    options.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if options.markdown:
        options.markdown.parent.mkdir(parents=True, exist_ok=True)
        options.markdown.write_text(markdown(report), encoding="utf-8")
    print(f"Bundle: {report['total_bytes'] / 2**20:.2f} MiB, {report['file_count']} files; report: {options.json}")
