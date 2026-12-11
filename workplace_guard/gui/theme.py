"""Единая палитра и системная иконка без внешних ресурсов."""

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF


# Consistent dark surfaces, independent of the Windows light/dark preference.
STYLE = """
QWidget { background: #141c29; color: #edf2fa; font-family: 'Segoe UI'; font-size: 13px; }
QMainWindow, QDialog, QWizard, QStackedWidget { background: #141c29; }
QLabel { background: transparent; color: #edf2fa; }
QLabel#heading { font-size: 26px; font-weight: 700; }
QLabel#subheading { color: #b5c4d8; font-size: 13px; }
QLabel#metric { font-size: 29px; font-weight: 700; }
QLabel#brand { color: #ffffff; font-size: 19px; font-weight: 700; }
QFrame#sidebar { background: #101827; border-radius: 0px; }
QFrame#sidebar QLabel { background: transparent; color: #c5d2e5; }
QFrame#card { background: #202c3e; border: 1px solid #394b64; border-radius: 12px; }
QFrame#video { background: #0c1320; border-radius: 12px; }
QLabel#videoPlaceholder { background: #0c1320; color: #bccbe0; font-size: 16px; }
QPushButton { background: #27364b; color: #edf2fa; border: 1px solid #53647c;
 border-radius: 7px; padding: 9px 15px; min-height: 20px; font-weight: 600; }
QPushButton:hover { background: #344a66; border-color: #8bb5ec; }
QPushButton:pressed { background: #1e3049; }
QPushButton#primary { background: #285bb8; border-color: #6b9ce9; color: #ffffff; }
QPushButton#primary:hover { background: #3269ce; }
QPushButton#danger { color: #ffbdc3; border-color: #ad6674; }
QPushButton#nav { text-align: left; background: #101827; color: #dce6f5;
 border: 0; padding: 12px 15px; }
QPushButton#nav:hover, QPushButton#nav:checked { background: #29415e; color: #ffffff; }
QPushButton:disabled, QPushButton#primary:disabled, QPushButton#nav:disabled {
 background: #293443; color: #aebacd; border-color: #465266; }
QLabel:disabled, QCheckBox:disabled, QRadioButton:disabled { color: #aebacd; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QDateEdit, QTextEdit, QPlainTextEdit {
 background: #202c3e; color: #edf2fa; border: 1px solid #53647c; border-radius: 5px;
 padding: 7px; min-height: 20px; selection-background-color: #385d91; selection-color: #ffffff; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled,
QDateEdit:disabled { background: #293443; color: #aebacd; border-color: #465266; }
QComboBox QAbstractItemView { background: #202c3e; color: #edf2fa;
 selection-background-color: #385d91; selection-color: #ffffff; }
QComboBox::drop-down { width: 26px; border: 0; }
QComboBox::down-arrow { image: url("UI_ASSET_BASE/arrow-down.svg"); width: 12px; height: 8px; }
QSpinBox, QDoubleSpinBox, QDateEdit { padding-right: 26px; }
QSpinBox::up-button, QDoubleSpinBox::up-button, QDateEdit::up-button {
 subcontrol-origin: border; subcontrol-position: top right; width: 24px;
 background: #304762; border: 1px solid #53647c; }
QSpinBox::down-button, QDoubleSpinBox::down-button, QDateEdit::down-button {
 subcontrol-origin: border; subcontrol-position: bottom right; width: 24px;
 background: #304762; border: 1px solid #53647c; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow, QDateEdit::up-arrow {
 image: url("UI_ASSET_BASE/arrow-up.svg"); width: 12px; height: 8px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow, QDateEdit::down-arrow {
 image: url("UI_ASSET_BASE/arrow-down.svg"); width: 12px; height: 8px; }
QCheckBox, QRadioButton { background: transparent; color: #edf2fa; spacing: 9px; padding: 5px 0; }
QCheckBox::indicator, QRadioButton::indicator { width: 17px; height: 17px;
 background: #202c3e; border: 1px solid #aabbd2; }
QRadioButton::indicator { border-radius: 9px; }
QCheckBox::indicator:checked, QRadioButton::indicator:checked { background: #70a7f5; border-color: #bed7ff; }
QCheckBox::indicator:checked { image: url("UI_ASSET_BASE/check.svg"); }
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled { border-color: #74859b; }
QGroupBox { background: #202c3e; color: #edf2fa; border: 1px solid #53647c;
 border-radius: 8px; margin-top: 16px; padding: 16px 12px 12px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; color: #edf2fa; }
QTabWidget::pane { border: 1px solid #53647c; background: #141c29; }
QTabBar::tab { padding: 12px 14px; background: #202c3e; color: #c5d2e5; }
QTabBar::tab:selected { background: #304762; color: #ffffff; border-bottom: 2px solid #70a7f5; }
QTabBar::tab:disabled { color: #aebacd; }
QTableWidget { background: #202c3e; color: #edf2fa; border: 1px solid #53647c;
 gridline-color: #394b64; alternate-background-color: #253348;
 selection-background-color: #385d91; selection-color: #ffffff; }
QHeaderView::section { background: #2b3b52; color: #edf2fa; border: 0; padding: 10px; font-weight: 600; }
QScrollArea { border: none; background: #141c29; }
QScrollArea > QWidget > QWidget { background: #141c29; }
QScrollBar:vertical { background: #141c29; width: 13px; margin: 0; }
QScrollBar:horizontal { background: #141c29; height: 13px; margin: 0; }
QScrollBar::handle { background: #657b98; border-radius: 5px; min-height: 24px; min-width: 24px; }
QScrollBar::handle:hover { background: #92acca; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: #141c29; }
QStatusBar, QMenu { background: #202c3e; color: #edf2fa; }
QMenu::item:selected { background: #385d91; color: #ffffff; }
QToolTip { color: #ffffff; background: #304762; border: 1px solid #92acca; padding: 7px; }
"""


def apply_theme(app):
    from PySide6.QtGui import QPalette
    from ..paths import resource_path
    app.setStyle("Fusion")
    palette = QPalette()
    for role, value in {
        QPalette.ColorRole.Window: "#141c29", QPalette.ColorRole.WindowText: "#edf2fa",
        QPalette.ColorRole.Base: "#202c3e", QPalette.ColorRole.AlternateBase: "#253348",
        QPalette.ColorRole.Text: "#edf2fa", QPalette.ColorRole.Button: "#27364b",
        QPalette.ColorRole.ButtonText: "#edf2fa", QPalette.ColorRole.Highlight: "#385d91",
        QPalette.ColorRole.HighlightedText: "#ffffff", QPalette.ColorRole.ToolTipBase: "#304762",
        QPalette.ColorRole.ToolTipText: "#ffffff", QPalette.ColorRole.PlaceholderText: "#b5c4d8",
    }.items():
        palette.setColor(role, QColor(value))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#aebacd"))
    app.setPalette(palette)
    app.setStyleSheet(STYLE.replace("UI_ASSET_BASE", resource_path("assets/ui").as_posix()))



def app_icon(color: str = "#2563eb", size: int = 256) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 64, size / 64)
    painter.setBrush(QColor(color))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawPolygon(QPolygonF([
        QPointF(32, 3), QPointF(57, 13), QPointF(53, 40),
        QPointF(43, 52), QPointF(32, 61), QPointF(21, 52),
        QPointF(11, 40), QPointF(7, 13),
    ]))
    painter.setPen(QPen(QColor("white"), 5, Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    painter.drawLine(20, 31, 29, 40)
    painter.drawLine(29, 40, 45, 23)
    painter.end()
    return QIcon(pixmap)
