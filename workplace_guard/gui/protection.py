"""Dismissible warning UI. Never intercepts keys or implements authentication."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialog, QLabel, QPushButton, QVBoxLayout

from ..platforms import get_platform


def protection_label(settings):
    if not settings.get("protection_enabled"):
        return "Только мониторинг"
    return {"warning": "Предупреждение", "windows_lock": "Блокировка Windows"}.get(
        settings.get("protection_mode"), "Только мониторинг")


class ProtectionWarning(QDialog):
    """ESC, close button and OS shortcuts remain available on both platforms."""
    dismissed = Signal()

    def __init__(self, parent=None, *, test=False):
        super().__init__(parent)
        self.setWindowTitle("Предупреждение • Workplace Guard")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
        self.setModal(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(64, 48, 64, 48)
        layout.addStretch()
        brand = QLabel("WORKPLACE GUARD")
        brand.setStyleSheet("color:#ffb678;font-size:38px;font-weight:700")
        layout.addWidget(brand)
        title = QLabel("Проверка предупреждающего экрана" if test else "Доступ к рабочему месту не подтверждён")
        title.setWordWrap(True)
        title.setStyleSheet("color:#eef4ff;font-size:28px;font-weight:600")
        layout.addWidget(title)
        self.reason = QLabel("Обнаружено присутствие человека, требующее проверки.")
        self.reason.setWordWrap(True)
        layout.addWidget(self.reason)
        self.progress = QLabel()
        self.progress.setWordWrap(True)
        layout.addWidget(self.progress)
        help_text = QLabel("Это предупреждение приложения. Закройте его кнопкой или Esc.\n"
                           "Системные сочетания клавиш доступны. После блокировки Windows используйте PIN, пароль или Windows Hello.")
        help_text.setWordWrap(True)
        help_text.setObjectName("subheading")
        layout.addWidget(help_text)
        layout.addStretch()
        close = QPushButton("Закрыть предупреждение и отменить действие для этого события")
        close.clicked.connect(self.reject)
        layout.addWidget(close)

    def update_decision(self, reason, remaining=None):
        self.reason.setText(reason)
        self.progress.setText(
            f"До возможной блокировки: {remaining:.0f} с. Условия будут проверены повторно."
            if isinstance(remaining, (int, float)) and remaining > 0
            else "Ограничение доступа выполняется только при достаточных подтверждениях.")

    def reject(self):
        self.dismissed.emit()
        super().reject()

    def closeEvent(self, event):
        self.dismissed.emit()
        super().closeEvent(event)


def show_warning_test(parent):
    """No policy, no camera, no lock API is involved in this visual test."""
    dialog = ProtectionWarning(parent, test=True)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.showFullScreen()
    return dialog


def test_session_lock(parent):
    """Only an explicit UI click followed by default-No confirmation may lock."""
    from PySide6.QtWidgets import QMessageBox
    platform = get_platform()
    if not platform.capabilities().get("system_lock_supported"):
        QMessageBox.information(parent, "Блокировка недоступна",
                                "Штатная блокировка для этой платформы не поддерживается. Доступно предупреждение.")
        return False
    answer = QMessageBox.question(
        parent, "Проверка штатной блокировки Windows",
        "Сейчас Windows немедленно заблокирует рабочую сессию.\n"
        "Для возврата потребуется ваш PIN, пароль или Windows Hello. Продолжить?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No)
    if answer != QMessageBox.StandardButton.Yes:
        return False
    try:
        platform.lock_session()
        return True
    except (OSError, RuntimeError):
        import logging
        logging.getLogger(__name__).exception("Manual session-lock test failed")
        QMessageBox.warning(parent, "Workplace Guard", "Windows не смогла заблокировать сессию. Подробности в журнале программы.")
        return False
