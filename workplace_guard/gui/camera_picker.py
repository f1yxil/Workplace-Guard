"""Non-capturing, asynchronous device picker; manual index remains available."""
from PySide6.QtWidgets import QWidget, QComboBox, QSpinBox, QPushButton, QLabel, QVBoxLayout

from .tasks import run_task


def enumerate_devices():
    from ..camera_devices import enumerate_camera_devices
    return enumerate_camera_devices(refresh=True)


class CameraPicker(QWidget):
    def __init__(self, index=0, device_id="", parent=None, *, enumerate_fn=enumerate_devices):
        super().__init__(parent)
        self._enumerate = enumerate_fn
        self._id = device_id
        self._busy = self._started = False
        self._user_selected = False
        self.devices = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.choice = QComboBox()
        self.choice.addItem("Указать номер камеры вручную", None)
        self.manual = QSpinBox()
        self.manual.setRange(0, 99)
        self.manual.setValue(index)
        self.manual.setPrefix("Камера № ")
        self.hint = QLabel("Поиск устройств не включает видеозахват.")
        self.hint.setObjectName("subheading")
        self.hint.setWordWrap(True)
        self.refresh_button = QPushButton("Обновить список камер")
        self.refresh_button.clicked.connect(self.refresh)
        for widget in (self.choice, self.manual, self.hint, self.refresh_button):
            layout.addWidget(widget)
        self.choice.currentIndexChanged.connect(self._chosen)
        self.choice.activated.connect(self._explicit_selection)
        self.manual.valueChanged.connect(self._manual_changed)
        self.manual.editingFinished.connect(self._explicit_selection)

    def _explicit_selection(self):
        self._user_selected = True

    def showEvent(self, event):
        super().showEvent(event)
        if not self._started:
            self.refresh()

    def value(self):
        device = self.choice.currentData()
        return device["index"] if device is not None else self.manual.value()

    def setValue(self, index):
        if index != self.value():
            self._id = ""
        self.manual.setValue(index)
        self._select_current()

    def set_device_id(self, value):
        self._id = value or ""
        self._select_current()

    def device_id(self):
        device = self.choice.currentData()
        return device.get("device_id", "") if device is not None else self._id

    def _manual_changed(self):
        if self.choice.currentData() is None:
            self._id = ""

    def _chosen(self):
        device = self.choice.currentData()
        self._id = device.get("device_id", "") if device else ""
        self.manual.setVisible(device is None)
        if device:
            self.manual.setValue(device["index"])

    def _select_current(self):
        index = self.manual.value()
        selected = next((i for i in range(1, self.choice.count())
                         if self._id and self.choice.itemData(i).get("device_id") == self._id), None)
        if selected is None:
            selected = next((i for i in range(1, self.choice.count())
                             if self.choice.itemData(i)["index"] == index), 0)
        self.choice.setCurrentIndex(selected)
        self.manual.setVisible(selected == 0)

    def refresh(self):
        if self._busy:
            return
        self._started = self._busy = True
        self.refresh_button.setEnabled(False)
        self.hint.setText("Ищу устройства… Камера не включается.")
        run_task(self._enumerate, self._loaded, self._failed, self._finished)

    def _loaded(self, devices):
        self.devices = devices
        current, saved_id = self.value(), self._id
        self.choice.blockSignals(True)
        self.choice.clear()
        self.choice.addItem("Указать номер камеры вручную", None)
        for device in devices:
            # Metadata-only providers must not guess another backend's indices.
            if type(device.get("index")) is int and device["index"] >= 0:
                self.choice.addItem(device.get("name") or "Камера", device)
        self.choice.blockSignals(False)
        self.manual.setValue(current)
        self._id = saved_id
        self._select_current()
        if not self._user_selected and self.choice.currentIndex() == 0 and self.choice.count() > 1:
            self.choice.setCurrentIndex(1)
        self.hint.setText("Выберите устройство. Захват начнётся только при проверке или мониторинге."
            if self.choice.count() > 1 else "Камеры не найдены автоматически. Проверьте подключение и разрешения системы; номер можно указать вручную.")

    def _failed(self, _message):
        self.hint.setText("Не удалось получить список устройств. Укажите номер камеры вручную.")

    def _finished(self):
        self._busy = False
        self.refresh_button.setEnabled(True)
