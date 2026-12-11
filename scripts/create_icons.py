"""Export the existing shield logo for Windows/Retina without redrawing branding."""
from pathlib import Path
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from PySide6.QtWidgets import QApplication
    from PIL import Image
    from workplace_guard.gui.theme import app_icon
    app = QApplication.instance() or QApplication([])
    image = ROOT / "assets/workplace_guard.png"
    if not app_icon(size=1024).pixmap(1024, 1024).save(str(image), "PNG"):
        raise RuntimeError("Cannot export application logo")
    with Image.open(image) as source:
        source.save(ROOT / "assets/workplace_guard.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
        source.save(ROOT / "assets/workplace_guard.icns", format="ICNS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
