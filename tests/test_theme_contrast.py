"""Readable forms regardless of the Windows theme, including disabled text."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QLabel, QCheckBox,
    QRadioButton, QSpinBox, QDoubleSpinBox, QComboBox, QTabWidget)

from workplace_guard.gui.theme import apply_theme, STYLE
from workplace_guard.gui.dialogs import SettingsDialog
from workplace_guard.settings import defaults, SettingsStore
from workplace_guard.identity import OwnerProfile
from workplace_guard.events import SnapshotStore


def luminance(color):
    rgb = [color.redF(), color.greenF(), color.blueF()]
    linear = [x/12.92 if x <= .04045 else ((x+.055)/1.055)**2.4 for x in rgb]
    return sum(a*b for a,b in zip(linear, (.2126,.7152,.0722)))


def contrast(a, b):
    light, dark = sorted((luminance(a), luminance(b)), reverse=True)
    return (light+.05)/(dark+.05)


@pytest.mark.parametrize("enabled", [True, False])
def test_form_controls_remain_readable_on_dark_panels(enabled):
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    panel = QWidget()
    layout = QVBoxLayout(panel)
    controls = [QLabel("Подпись"), QCheckBox("Флажок"), QRadioButton("Режим"),
                QSpinBox(), QDoubleSpinBox(), QComboBox()]
    for widget in controls:
        layout.addWidget(widget)
        widget.setEnabled(enabled)
    panel.show()
    app.processEvents()
    try:
        for widget in controls:
            group = QPalette.ColorGroup.Active if enabled else QPalette.ColorGroup.Disabled
            role = QPalette.ColorRole.WindowText if isinstance(widget, (QLabel,QCheckBox,QRadioButton)) else QPalette.ColorRole.Text
            text = widget.palette().color(group, role)
            assert contrast(text, QColor("#202c3e")) >= 4.5
        assert luminance(panel.grab().toImage().pixelColor(1,1)) < .05
        assert "QScrollBar::handle" in STYLE and "QToolTip" in STYLE
    finally:
        panel.close()


def test_all_settings_tabs_use_dark_background_and_offer_camera_fps(tmp_path):
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    dialog = SettingsDialog(defaults(), SettingsStore(tmp_path/"settings.json"),
                            OwnerProfile(tmp_path/"owner"), SnapshotStore(tmp_path/"snapshots"))
    tabs = dialog.findChild(QTabWidget)
    assert tabs.count() == 4
    control = dialog.controls["camera_fps"]
    assert [control.itemData(i) for i in range(control.count())] == [0,30,15]
    dialog.show()
    try:
        for index in range(3):
            tabs.setCurrentIndex(index)
            app.processEvents()
            page = tabs.widget(index).widget()
            assert luminance(page.grab().toImage().pixelColor(1,1)) < .05
            for label in page.findChildren(QLabel):
                assert contrast(label.palette().color(QPalette.ColorRole.WindowText), QColor("#141c29")) >= 4.5
    finally:
        dialog.close()
        # Background profile metadata task must complete before deleting Qt objects.
        from workplace_guard.gui.tasks import tasks_running
        import time
        deadline = time.monotonic()+3
        while tasks_running() and time.monotonic()<deadline:
            app.processEvents()
            time.sleep(.005)
        app.processEvents()
