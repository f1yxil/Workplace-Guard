"""Последовательная проверка доступности камер без GUI и детектора людей."""

from __future__ import annotations

from dataclasses import dataclass
import os

import cv2
import numpy as np

from .camera import Camera, CameraError, get_camera_backends


@dataclass(frozen=True)
class CameraProbeResult:
    """Результат попытки получить кадр с конкретным индексом и backend."""

    index: int
    backend: str
    opened: bool
    details: str


def diagnose_cameras(
    *,
    max_index: int,
    width: int | None,
    height: int | None,
    backend: str = "auto",
    open_timeout: float = 5.0,
    read_timeout: float = 3.0,
) -> list[CameraProbeResult]:
    """Проверить индексы 0..max_index для каждого выбранного backend.

    Это проверка доступности, а не перечисление физических устройств.
    Успех требует получения непустого кадра. Кадры не сохраняются.
    KeyboardInterrupt передаётся вызывающему коду после освобождения камеры.
    """
    if max_index < 0:
        raise ValueError("последний индекс диагностики должен быть неотрицательным")

    backends = get_camera_backends(backend)
    print(
        f"Диагностика камер: индексы 0..{max_index}; "
        f"backend: {', '.join(name.upper() for name in backends)}.\n"
        "Каждая пара проверяется отдельно; успех означает получение кадра.\n"
        "Перед проверкой закройте приложение Windows «Камера» и другие "
        "программы, использующие камеру.",
        flush=True,
    )
    results: list[CameraProbeResult] = []
    for index in range(max_index + 1):
        for backend_name in backends:
            try:
                with Camera(
                    index=index,
                    width=width,
                    height=height,
                    backend=backend_name,
                    open_timeout=open_timeout,
                    read_timeout=read_timeout,
                ) as camera:
                    frame = camera.read()
                    if (
                        not isinstance(frame, np.ndarray)
                        or frame.ndim != 3
                        or frame.shape[2] != 3
                        or frame.size == 0
                    ):
                        raise CameraError("камера вернула пустой или некорректный BGR-кадр")
                    frame_height, frame_width = frame.shape[:2]
                    details = f"получен кадр {frame_width} × {frame_height}"
                result = CameraProbeResult(index, backend_name, True, details)
            except (CameraError, ValueError, cv2.error) as error:
                result = CameraProbeResult(index, backend_name, False, str(error))
            results.append(result)
            status = "ДОСТУПНА" if result.opened else "НЕДОСТУПНА"
            print(
                f"Камера {index} | {backend_name.upper()} | {status}: {result.details}",
                flush=True,
            )

    available = [result for result in results if result.opened]
    print(
        f"\nПроверено пар индекс/backend: {len(results)}. "
        f"Успешно: {len(available)}.",
        flush=True,
    )
    if available:
        print(
            "Доступные пары: "
            + "; ".join(
                f"индекс {result.index}, {result.backend.upper()}" for result in available
            ),
            flush=True,
        )
        selected = available[0]
        python = r".\.venv\Scripts\python.exe" if os.name == "nt" else "./.venv/bin/python"
        command = (
            f"{python} main.py --camera-index {selected.index} "
            f"--camera-backend {selected.backend} "
            f"--open-timeout {open_timeout:g} --read-timeout {read_timeout:g}"
        )
        if width is not None:
            command += f" --width {width}"
        if height is not None:
            command += f" --height {height}"
        print(f"Команда запуска с первой доступной парой:\n{command}", flush=True)
    else:
        print(
            "Ни одна пара не дала кадр. Проверьте доступ к камере для классических "
            "приложений в настройках Windows и закройте программы с видеозахватом. "
            "При необходимости расширьте диапазон --max-camera-index или "
            "увеличьте --open-timeout.",
            flush=True,
        )
    return results
