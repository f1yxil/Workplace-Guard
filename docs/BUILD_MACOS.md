# Нативная сборка macOS Apple Silicon

Подготовлены общий исходный код, AVFoundation-адаптер, нативный запрос разрешения AVFoundation/PyObjC, `.spec`, иконка ICNS и сценарий `.app`/`.dmg`. Предоставленный macOS merge-kit содержит исправления ранее запущенной на MacBook сборки; после объединения с актуальным Windows-кодом **новую общую версию нужно заново собрать и проверить на Mac**. На Windows нативная сборка и аппаратные Mac-проверки не выполняются. Поддержка Intel Mac пока не проверена. Версия читается из `workplace_guard/version.py`.

## Сборка на Mac

Нужны настоящий Apple Silicon Mac с macOS 14+, нативный arm64 Python 3.12 и инструменты командной строки Xcode. Это первая целевая конфигурация проверки проекта, а не заявление о проведённых испытаниях на всех версиях macOS. Не переносите Windows `.venv`; используйте отдельную папку проекта с исходниками и четырьмя файлами `models/`. Git для сборки не требуется. Подробная инструкция для владельца MacBook: [MACOS_BUILD_AND_TEST.md](MACOS_BUILD_AND_TEST.md).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
bash -n scripts/build_macos.sh
bash scripts/build_macos.sh --skip-model-download
```

При отсутствии локальных весов режим без `--skip-model-download` позволяет разработчику подготовить их на этапе сборки. Установленное приложение использует исключительно вложенные модели и не должно загружать их из сети. Совместимость версий OpenCV/PyTorch/Qt проверяется при установке зависимостей на конкретном Mac; нативный build должен остановиться при любой ошибке тестов.

Результаты успешного выполнения на Mac:

- `dist/macos/WorkplaceGuard.app`;
- `dist/macos/WorkplaceGuard-v<version>-macOS-arm64.dmg`;
- `build/macos/validation/`: source/frozen self-test и отчёт сборки.

В DMG находятся приложение и ссылка Applications. Перетащите приложение в Applications и запустите именно установленную копию. `NSCameraUsageDescription` и camera entitlement включены. Запрос разрешения выполняется в GUI-потоке до запуска изолированного capture-процесса. Без разрешения камера не должна открываться или бесконечно переподключаться.

Разрешение запрашивает AVFoundation через PyObjC. Необязательный Qt permissions plugin для этого не нужен. Preflight и `.spec` проверяют доступность нативного API; Info.plist содержит `NSCameraUsageDescription`, entitlement разрешает камеру. macOS остаётся владельцем системного диалога TCC. Запоздалый ответ не должен запускать камеру после отмены действия, закрытия окна регистрации или ухода со страницы проверки. Повторный запуск при открытом системном запросе должен использовать один уже начатый запрос. Эти сценарии проверяются unit-тестами с подменой API и отдельно вручную на Mac.

Данные frozen-приложения: `~/Library/Application Support/WorkplaceGuard`. Основной лог: `~/Library/Logs/WorkplaceGuard/workplace_guard.log`. `WORKPLACE_GUARD_HOME` позволяет явно выбрать отдельный каталог проверки; исходники по умолчанию используют `.cache/WorkplaceGuard`.

## Вычисления

По умолчанию остаётся CPU: именно он проверяется исходным и frozen self-test. YuNet/SFace работают через OpenCV на CPU. Наличие Apple Silicon само по себе не подтверждает пригодность MPS для этой версии зависимостей.

На Mac отдельно сравните:

```bash
.venv/bin/python main.py --benchmark-models --device cpu --benchmark-seconds 3 --benchmark-report .cache/models-cpu.json
.venv/bin/python main.py --benchmark-models --device mps --benchmark-seconds 3 --benchmark-report .cache/models-mps.json
```

Измерения MPS синхронизируются перед окончанием таймера. Ошибка доступности/оператора должна завершить model benchmark с ошибкой, а не выдаваться за ускорение. До проверки реальных сцен CPU остаётся штатным вариантом. Автоматическое включение непроверенного MPS не реализовано.

MPS сейчас является **явным экспериментальным режимом**, а не автоматически подтверждённым ускорением. Не выбирайте его для повседневной защиты до успешных нативных model benchmark и проверки сценариев owner/visitor/occlusion. В обычном inference известная ошибка недоступного MPS backend/оператора вызывает один переход модели на CPU и один повтор запроса: используются те же локальные веса, кэш predictor сбрасывается, камера не переоткрывается. После перехода это CPU, а не успешно проверенный MPS. При ошибке CPU анализ сообщает ошибку; бесконечных повторов нет. Для сравнительного model benchmark fallback отключается. Сборка на Windows не проверяет M1, M2, M3 или M4.

Требования зависят от установленной версии PyTorch: например, актуальная документация PyTorch 2.14 указывает macOS 14+ для MPS. Перед сборкой проверьте версию системы и доступность `torch.backends.mps.is_available()`. Это не обещание поддержки старых версий macOS. Источники: [PyTorch MPS](https://docs.pytorch.org/docs/2.14/notes/mps.html), [Qt Camera Permission](https://doc.qt.io/qtforpython-6.8/PySide6/QtCore/QCameraPermission.html), [архитектуры macOS в PyInstaller](https://pyinstaller.org/en/stable/feature-notes.html#macos-multi-arch-support).

## Подпись и notarization

Без Developer ID получается development build с ad-hoc подписью bootloader; это **не доверенная подпись издателя**. Gatekeeper другого Mac может блокировать запуск. Не отключайте Gatekeeper глобально. Для распространения нужен настоящий Apple Developer ID Application и notarization.

После настройки сертификата и профиля `notarytool` в Keychain:

```bash
export WORKPLACE_GUARD_MAC_SIGN_IDENTITY='Developer ID Application: <ваше имя и Team ID>'
export WORKPLACE_GUARD_MAC_NOTARY_PROFILE='<профиль Keychain>'
bash scripts/build_macos.sh --skip-model-download --notarize
```

Пароли не записываются в исходники. Сценарий проверяет статус Accepted, подпись, stapling и содержимое DMG. Нельзя считать неподписанный/непроверенный DMG готовым к свободному распространению.

## Приёмка на настоящем Mac

1. Сборка и тесты в arm64-окружении, без Rosetta.
2. Запуск установленной `.app` из Applications без терминала и без сети.
3. Разрешение камеры: согласие, отказ, повторный запуск после изменения доступа.
4. Встроенная/USB-камера, правильные названия и соответствие индексов AVFoundation.
5. Непрерывный preview, FPS захвата отдельно от inference; Start/Stop ×10 и регистрация → мониторинг.
6. Регистрация 3–5 качественных разных ракурсов; owner/occlusion/visitor/two_people через `scripts/check_identity.py`.
7. Нет ложного ALERT при кратковременной потере лица; новый track не получает SAFE старого владельца.
8. Menu bar, восстановление окна, настройки, системные уведомления и разрешение на их доставку. Наличие Qt API не доказывает реальную доставку уведомления.
9. Retina/HiDPI, журнал, данные вне `.app`, освобождение камеры при полном выходе.
10. CPU и отдельно MPS; никакая ошибка камеры/UNKNOWN не блокирует ОС. Штатная блокировка macOS остаётся неподдерживаемой: непроверенные команды и собственный экран аутентификации не используются. Режим мониторинга включён по умолчанию; предупреждение не заменяет системную блокировку.

Эти пункты остаются открытыми до выполнения на Mac. Программные проверки с подменой платформы на Windows являются только проверками контрактов адаптеров.

## Уведомления и menu bar

Общая логика дедупликации событий используется обеими платформами. Доставка на macOS пока выполняется через `QSystemTrayIcon.showMessage`; наличие этого вызова **не подтверждает**, что конкретная версия macOS разрешила и доставила системное уведомление. Отдельный backend UserNotifications не объявляется проверенным без нативной регистрации приложения, запроса разрешения и испытания доставки.

На настоящем Mac проверьте разрешения уведомлений, режим «Фокусирование», menu bar, открытие настроек и полный выход. События безопасности и журнал должны работать при запрещённых уведомлениях. Нельзя считать наличие menu bar значка признаком успешной активной защиты.

## Повторная проверка после macOS merge-kit от 27.10.2026

В актуальную общую базу переносятся только исправления нативного запроса доступа и упаковки torchvision. Старые исходники Mac не накладываются поверх Windows-проекта. Версия сохраняется из единого источника. Диагностический `build_macos_dev.sh` из пакета не входит в production workflow: полный pytest, source/frozen self-test, проверка моделей и подписей обязательны.

Из корня проекта в нативном arm64-окружении:

```bash
source .venv/bin/activate
python -m pip check
python -m pytest -q -p no:cacheprovider tests/test_macos_runtime.py tests/test_macos_packaging.py tests/test_camera_backends.py
python -m pytest -q -p no:cacheprovider
python -m compileall -q workplace_guard main.py scripts
bash -n scripts/build_macos.sh
bash scripts/build_macos.sh --skip-dependencies --skip-model-download
```

Сборщик проверяет реальный вызов torchvision NMS до удаления предыдущей Mac-сборки, собирает `_C.so` и другие native библиотеки, затем проверяет их наличие вместе с PyObjC bridge и Qt Cocoa в `.app`. Frozen self-test остаётся обязательным. Успешное выполнение этих проверок не запрашивает доступ к камере и не подтверждает TCC; первый GUI-запуск должен выполняться отдельно из Applications.

Для разрешений вручную проверьте: первый запрос → согласие; первый запрос → отказ; Start → Stop до ответа; закрытие регистрации до ответа; уход со страницы preview мастера до ответа; Start → Stop → Start при открытом запросе. После позднего согласия отменённое действие не должно включать камеру. Проверьте повторный Start после отмены, чтобы отмена не оставила приложение навечно в состоянии ожидания. Для исходников и установленной `.app` разрешения могут относиться к разным процессам; не сбрасывайте TCC автоматически и не отключайте Gatekeeper.
