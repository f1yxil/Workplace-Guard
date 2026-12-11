"""Small build-only helpers; importing these does not load CV dependencies."""

from __future__ import annotations

import ast
from pathlib import Path
import re


def read_version(root: Path) -> str:
    """Read the sole version source without executing application imports."""
    source = root / "workplace_guard" / "version.py"
    values = []
    for statement in ast.parse(source.read_text(encoding="utf-8"), str(source)).body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__version__"
            for target in statement.targets
        ):
            values.append(ast.literal_eval(statement.value))
    if len(values) != 1 or not isinstance(values[0], str):
        raise ValueError("version.py must contain exactly one literal __version__ string")
    version = values[0]
    if not re.fullmatch(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)", version):
        raise ValueError("Windows builds require a numeric major.minor.patch version")
    if any(int(part) > 65535 for part in version.split(".")):
        raise ValueError("Windows version components must not exceed 65535")
    return version


def write_version_resource(root: Path, executable: str = "WorkplaceGuard.exe") -> Path:
    """Generate PyInstaller's Windows resource from the version-free template."""
    if executable not in ("WorkplaceGuard.exe", "WorkplaceGuardCLI.exe"):
        raise ValueError("Unknown application executable")
    version = read_version(root)
    components = tuple(int(part) for part in version.split(".")) + (0,)
    template = (root / "scripts" / "windows_version_info.txt").read_text(encoding="utf-8")
    if "@VERSION@" not in template or "@VERSION_TUPLE@" not in template:
        raise ValueError("Windows version resource template is missing placeholders")
    content = (template.replace("@VERSION_TUPLE@", repr(components)).replace("@VERSION@", version)
               .replace("@EXE@", executable).replace("@INTERNAL_NAME@", Path(executable).stem)
               .replace("@DESCRIPTION@", "Workplace Guard" if executable == "WorkplaceGuard.exe"
                        else "Workplace Guard developer diagnostics"))
    destination = root / "build" / "generated" / f"{Path(executable).stem}_version_info.txt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    return destination


def write_release_notes(root: Path) -> Path:
    """Generate the distributable notes without maintaining another version."""
    template = root / "docs" / "RELEASE_NOTES.template.md"
    content = template.read_text(encoding="utf-8").replace("@VERSION@", read_version(root))
    destination = root / "build" / "release-notes.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    return destination
