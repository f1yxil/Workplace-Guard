# Workplace Guard на MacBook друга: сборка и проверка

**Исходники и сценарий сборки объединены с macOS merge-kit от 27.10.2026. В пакете описана ранее работавшая Mac-сборка, но новую объединённую версию ещё нужно заново проверить на настоящем Mac.** Windows EXE нельзя переименовать в приложение Mac. Для создания DMG нужен настоящий Mac.

Первая целевая конфигурация проекта: **Apple Silicon arm64, macOS 14 или новее, Python 3.12.x**. Это консервативная исходная конфигурация для испытаний, а не обещание работоспособности на каждой версии macOS. Qt 6.8 допускает macOS 12+, но документация PyTorch 2.14 требует macOS 14+ для MPS; фактическая совместимость также зависит от установленных wheels. Поэтому скрипт намеренно останавливается на более старой системе. Источники: [Qt 6.8](https://doc.qt.io/qt-6.8/supported-platforms.html), [PyTorch MPS](https://docs.pytorch.org/docs/2.14/notes/mps.html).

## 1. Узнать процессор и систему

На Mac откройте меню Apple → «Об этом Mac». Поле «Чип: Apple M1/M2/M3/M4…» означает Apple Silicon; «Процессор: Intel…» означает Intel. Серийный номер для проверки не нужен. [Инструкция Apple](https://support.apple.com/en-us/102767).

Откройте приложение «Терминал» и выполните по одной строке:

```bash
uname -m
sw_vers -productVersion
sysctl -n machdep.cpu.brand_string
```

Нужен результат `arm64`. Если у Apple Silicon отображается `x86_64`, проверьте в Finder → Программы → Утилиты → Терминал → «Свойства», что «Открывать с помощью Rosetta» выключено, и полностью перезапустите Терминал. Python тоже должен быть arm64. На настоящем Intel Mac этот arm64 build не запускается; отдельная x86_64-сборка, версии зависимостей и тестирование пока не подготовлены. Не пытайтесь обходить проверку архитектуры.

## 2. Перенести исходники без GitHub

На Windows владелец проекта из его папки выполняет:

```powershell
.\.venv\Scripts\python.exe .\scripts\prepare_macos_source.py
```

Архив появится в `artifacts/transfer/WorkplaceGuard-source-v<версия>-macOS.zip`. Его можно передать флешкой, AirDrop через другое устройство или прямой передачей файла. Это **исходники для сборки, не готовый установщик**. Скрипт не использует Git или GitHub. Существующий архив без явного `--replace` не заменяется.

В архив входят Python-код, тесты, build scripts, документация, штатные иконки, defaults, лицензии и четыре локальные модели. По allowlist исключены `.venv`, `.cache`, `build`, `dist`, runtime settings, журнал, снимки, профиль владельца и embeddings. Штатная иконка PNG является ресурсом интерфейса, а не пользовательской фотографией. Не пересылайте всю папку проекта обычным «Сжать»: так в неё легко попадут личные данные.

На Mac распакуйте ZIP двойным щелчком и переместите папку `WorkplaceGuard` в «Загрузки». Внутри должны находиться `main.py`, `scripts` и `models`. Если имя или расположение другое, введите в Терминале `cd ` с пробелом, перетащите нужную папку в окно Терминала и нажмите Enter. Пример:

```bash
cd "$HOME/Downloads/WorkplaceGuard"
```

Не переносите Windows `.venv` и профиль владельца. Для испытаний на другом человеке нужен его собственный локально зарегистрированный профиль.

## 3. Установить инструменты разработчика

Интернет нужен при подготовке среды и скачивании зависимостей; установленное приложение должно работать без него.

```bash
xcode-select --install
```

Если инструменты уже установлены, система сообщит об этом. Дождитесь завершения установки. Сам Workplace Guard не требует Xcode у конечного пользователя.

Установите актуальный Python **ветки 3.12** в arm64-режиме. Если Homebrew уже установлен:

```bash
brew install python@3.12
```

Если Homebrew отсутствует, используйте инструкции его [официального сайта](https://brew.sh/) или официальный macOS universal2 installer Python с [python.org](https://www.python.org/downloads/macos/). Не используйте системный Python и не устанавливайте Windows Python. Homebrew имеет собственные ограничения поддерживаемых версий macOS; для старой системы не пытайтесь исправлять их случайными пакетами. [Официальная формула Python 3.12](https://formulae.brew.sh/formula/python@3.12).

Проверьте выбранный интерпретатор и целостность перенесённых файлов:

```bash
python3.12 --version
python3.12 -c 'import platform; print(platform.machine())'
python3.12 scripts/check_macos_environment.py
python3.12 scripts/prepare_macos_source.py --verify .
```

Должны быть Python 3.12.x, `arm64` и `passed: true`. SHA256-проверка показывает целостность передачи, но ещё не проверяет работу моделей или камеры. Если `python3.12` не найден после установки Homebrew, используйте `/opt/homebrew/bin/python3.12` либо настройте PATH по инструкции установщика.

## 4. Создать окружение и поставить зависимости arm64

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python scripts/check_macos_environment.py --require-venv
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: -r requirements.txt -r requirements-build.txt
python -m pip check
```

`--only-binary` требует готовые совместимые wheels, чтобы не начинать долгую случайную компиляцию Torch/OpenCV/PySide. Ошибка «No matching distribution» — повод передать версию macOS/Python и имя пакета разработчику, а не отключать проверки. Дождитесь завершения установки до следующего шага.

Для сборки полностью без сети сначала на **другом совместимом Mac arm64 с Python 3.12** подготовьте wheelhouse командой `python -m pip download --only-binary=:all: -r requirements.txt -r requirements-build.txt --dest wheelhouse`, перенесите его и замените установку на `python -m pip install --no-index --find-links wheelhouse -r requirements.txt -r requirements-build.txt`. Windows wheels для Mac не подходят. Python и инструменты Xcode тоже должны быть уже установлены.

## 5. Проверить модули и четыре модели без камеры

```bash
mkdir -p .cache/mac-test
python -c 'import cv2,torch,torchvision,AVFoundation; from PySide6 import QtCore; print("OpenCV",cv2.__version__,"Torch",torch.__version__,"Qt",QtCore.qVersion())'
python scripts/prepare_models.py --no-download
python main.py --self-test --self-test-report .cache/mac-test/source-self-test.txt
```

`prepare_models.py` проверяет локальные YOLO11n, YOLO11n-pose, YuNet и SFace; модель в этом режиме не скачивается. Self-test не требует физическую камеру. Ошибка загрузки означает, что к мониторингу переходить рано. Сохраните отчёт ошибки.

## 6. Первый запуск исходников и разрешение камеры

```bash
python main.py --gui
```

Оставьте режим **«Только мониторинг»** и активную защиту выключенной. В мастере первого запуска выберите камеру и проверьте preview. Windows backend DSHOW/MSMF на Mac не используется: нужен AVFoundation/«Автоматически».

Разрешите использование камеры, когда macOS спросит. Для запуска из исходников разрешение может относиться к Терминалу/Python; для установленной `.app` потребуется отдельное разрешение Workplace Guard. Реальное поведение этих вариантов ещё нужно подтвердить на Mac. При отказе откройте «Системные настройки → Конфиденциальность и безопасность → Камера», измените доступ и полностью перезапустите соответствующее приложение. Не меняйте системную базу разрешений вручную.

Если исходный Python не может запросить доступ, не редактируйте системные Info.plist и не обходите TCC. Выполните сборку ниже и проверьте `.app`: её собственные `NSCameraUsageDescription`, camera entitlement и нативный AVFoundation/PyObjC bridge включаются и проверяются build script. Отсутствующий в некоторых PySide6 wheels Qt permissions plugin не требуется. Это не обход TCC: доступ по-прежнему выдаёт macOS.

Закройте GUI через «Выйти», затем отдельно измерьте камеру, уже получив разрешение:

```bash
python main.py --benchmark-camera --benchmark-mode preview --camera-backend avfoundation --benchmark-seconds 15 --benchmark-report .cache/mac-test/camera-preview.json
```

Камера включается явно. Этот режим должен измерять preview независимо от YOLO. Нормальная работа физической камеры не доказывается GUI FPS. Сравните фактический camera FPS, время открытия, первый кадр и число reopen. Встроенную и USB-камеру проверяйте отдельно, выбирая её в настройках; не запускайте несколько экземпляров одновременно.

## 7. CPU и MPS

```bash
python -c 'import torch; print("MPS built:",torch.backends.mps.is_built(),"available:",torch.backends.mps.is_available())'
python main.py --benchmark-models --device cpu --benchmark-seconds 3 --benchmark-report .cache/mac-test/models-cpu.json
python main.py --benchmark-models --device mps --benchmark-seconds 3 --benchmark-report .cache/mac-test/models-mps.json
```

MPS проверяйте только при `available: True`. Наличие Apple M-чипа не доказывает совместимость всех операций YOLO/pose. Model benchmark отключает CPU fallback, синхронизирует ускоритель и при ошибке завершает проверку с ошибкой: CPU не выдаётся за результат MPS.

Штатный режим остаётся CPU. В обычном inference явно выбранный MPS при известной ошибке backend/оператора один раз переводит ту же модель на CPU, сбрасывая predictor. Это безопасный fallback, **не подтверждение MPS**. ЮNet/SFace используют OpenCV CPU. Синтетический benchmark измеряет время, а не качество распознавания.

## 8. Зарегистрировать владельца и проверить реальные сцены

Откройте GUI, зарегистрируйте человека, который будет владельцем на данном Mac: 3–5 качественных разных ракурсов при обычном рабочем свете. Не надо искусственно снижать threshold, чтобы «заработало». При отказе снимка сохраните причину: лицо не найдено, слишком далеко, темно, размыто, поворот и т. п.

Проверьте: owner один → SAFE; небольшой поворот; рука у головы; краткое перекрытие лица; возвращение нормального ракурса; входит второй человек → WARNING; второй уходит → SAFE; владелец полностью уходит и появляется другой → ALERT после подтверждения. Плохой кадр не должен становиться биометрическим NON_OWNER. Новый track не должен наследовать SAFE.

Для source-профиля используйте явный каталог, потому что диагностический скрипт по умолчанию читает данные установленной `.app`:

```bash
python scripts/check_identity.py --scenario owner --seconds 45 --data-dir "$PWD/.cache/WorkplaceGuard" --report .cache/mac-test/owner.json
python scripts/check_identity.py --scenario head_turn --seconds 45 --data-dir "$PWD/.cache/WorkplaceGuard" --report .cache/mac-test/head-turn.json
python scripts/check_identity.py --scenario occlusion --seconds 45 --data-dir "$PWD/.cache/WorkplaceGuard" --report .cache/mac-test/occlusion.json
python scripts/check_identity.py --scenario lighting --seconds 45 --data-dir "$PWD/.cache/WorkplaceGuard" --report .cache/mac-test/lighting.json
python scripts/check_identity.py --scenario two_people --seconds 45 --data-dir "$PWD/.cache/WorkplaceGuard" --report .cache/mac-test/two-people.json
python scripts/check_identity.py --scenario visitor --seconds 45 --data-dir "$PWD/.cache/WorkplaceGuard" --report .cache/mac-test/visitor.json
```

GUI предварительно полностью завершите. Инструмент отключает блокировку, уведомления и снимки даже при включённых настройках защиты. Отчёт не содержит фото и embeddings; метка сценария задаётся человеком. Доли времени SAFE/UNKNOWN и счётчики эпизодов не являются FAR/FRR. Подробности: [QUALITY_PROTOCOL.md](QUALITY_PROTOCOL.md).

## 9. Собрать `.app` и DMG

```bash
python -m pytest -q -p no:cacheprovider tests/test_macos_runtime.py tests/test_macos_packaging.py tests/test_camera_backends.py
python -m pytest -q -p no:cacheprovider
python -m compileall -q workplace_guard main.py scripts
bash -n scripts/build_macos.sh
bash scripts/build_macos.sh --skip-dependencies --skip-model-download
```

Используйте основной `scripts/build_macos.sh`. Диагностический `build_macos_dev.sh` из merge-kit пропускал pytest и не является заменой этому сценарию. Скрипт повторит обязательные проверки, проверит нативный AVFoundation API и реальный torchvision NMS, соберёт приложение с native `.so` torchvision, проверит ресурсы/PyObjC bridge и frozen self-test, создаст DMG и смонтирует его только для проверки. Он очищает **только** `build/macos` и `dist/macos`, не пользовательский профиль и не Windows installer. Прежний Mac DMG в `dist/macos` при пересборке заменяется, поэтому нужную старую сборку заранее скопируйте в отдельную папку.

Если всё завершилось с кодом 0, ожидаются:

- `dist/macos/WorkplaceGuard.app`;
- `dist/macos/WorkplaceGuard-v<версия>-macOS-arm64.dmg`;
- `build/macos/validation/source-self-test.txt`;
- `build/macos/validation/frozen-self-test.txt`;
- `build/macos/validation/build-report.json`.

Версия автоматически берётся из `workplace_guard/version.py`. Пока сценарий не был успешно исполнен на Mac, существование этих файлов не утверждается.

## 10. Установить и проверить именно установленную копию

Полностью завершите исходную и собранную тестовую программы. Откройте DMG в Finder, перетащите `WorkplaceGuard.app` на значок Applications, извлеките DMG и запускайте Workplace Guard из «Программ».

В `.app` включены Python, зависимости и все четыре модели. Пользователь готового приложения не устанавливает Python. Проверьте запуск без сети, разрешение камеры для Workplace Guard, новую регистрацию, мониторинг и журнал. Source и installed profiles хранятся раздельно; отсутствие профиля в установленной копии после source-регистрации ожидаемо.

Проверьте TCC отдельно: первый запрос → согласие; отказ; Stop до ответа; закрытие регистрации до ответа; уход со страницы preview мастера; Start → Stop → Start при ещё открытом системном запросе. Отменённое действие не должно включить камеру после позднего согласия. Повторный Start после отмены должен работать; callbacks GUI должны обрабатываться в главном Qt-потоке. Исходники и `.app` могут иметь отдельные разрешения. Не меняйте базу TCC вручную.

После этого: Start/Stop ×10; регистрация → мониторинг → регистрация; встроенная/USB-камера; отключение/возврат USB; закрытие окна и menu bar; повторное открытие; полный выход. Из-за GUI/камерной ошибки не должна блокироваться сессия. Штатная блокировка macOS в проекте **не поддерживается и не включается**; закрываемое предупреждение не заменяет экран аутентификации macOS.

Проверьте системное уведомление для одного устойчивого ALERT при включённых уведомлениях и выключенной блокировке. Qt tray API не доказывает фактическую доставку: проверьте разрешение Workplace Guard в настройках уведомлений, «Фокусирование» и отсутствие повторного спама. Если уведомлений нет, журнал должен продолжать работать.

## 11. Неподписанный development build

Без Apple Developer ID сборка получает только техническую ad-hoc подпись. Это не доверенная подпись издателя. Gatekeeper может запретить запуск на другом Mac. Для знакомого локального тестового приложения используйте штатный путь Apple «Системные настройки → Конфиденциальность и безопасность → Всё равно открыть», только если доверяете полученному архиву и сборке. Не отключайте Gatekeeper глобально, не удаляйте карантин рекурсивными командами и не отключайте SIP. Если система предлагает только ошибку, передайте её текст разработчику.

Для распространения нужен настоящий Developer ID Application в Keychain и notarization Apple. Секреты в код не записываются:

```bash
export WORKPLACE_GUARD_MAC_SIGN_IDENTITY='Developer ID Application: ваше имя (TEAMID)'
export WORKPLACE_GUARD_MAC_NOTARY_PROFILE='имя заранее настроенного профиля Keychain'
bash scripts/build_macos.sh --skip-dependencies --skip-model-download --notarize
```

Сценарий требует Accepted, проверяет подпись и stapling приложения/DMG. Наличие сертификата само по себе не заменяет тесты камеры и идентификации. [Документация Apple](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution).

## 12. Логи, завершение и отчёт разработчику

Исходный запуск хранит настройки/профиль в `.cache/WorkplaceGuard`, лог — `.cache/WorkplaceGuard/logs/workplace_guard.log`. Установленная `.app` использует:

- данные: `~/Library/Application Support/WorkplaceGuard`;
- основной лог: `~/Library/Logs/WorkplaceGuard/workplace_guard.log`.

Меню Finder «Переход → Перейти к папке» принимает эти пути. Не пересылайте целиком Application Support: там находятся профиль и локальные данные. GUI → «Диагностика» → «Скопировать диагностический отчёт»/«Сохранить отчёт» экспортирует безопасные метаданные; перед передачей проверьте текст на личные пути.

Для проверки выхода сначала нажмите **«Выйти»** в menu bar и подождите несколько секунд. Откройте «Мониторинг системы», найдите WorkplaceGuard и убедитесь, что основного и дочернего процесса больше нет. В Терминале можно проверить:

```bash
pgrep -fl 'WorkplaceGuard|main.py|multiprocessing.spawn'
```

Команда только показывает процессы. Другие Python-программы могут совпасть с шаблоном; не завершайте их автоматически. Проверьте также, что аппаратный индикатор камеры погас. Если процесс остался, сообщите имя и время, когда нажали «Выйти».

Передайте разработчику версию macOS, чип, архитектуру Python, `source/frozen-self-test.txt`, CPU/MPS benchmark JSON, camera/identity JSON и отчёт GUI Diagnostics. При сбое сборки сохраните текст последней ошибки и `build-report.json`, если он создан. Допишите: камера встроенная или USB, свет, какой сценарий выполнялся, время ошибки, выполнялся ли тест из source или установленной `.app`. Не присылайте `profile.npz`, фотографии, embeddings, серийный номер Mac или содержимое Keychain.

Только после этого можно отмечать нативные Mac-критерии как прошедшие. Успешные unit-тесты с подменой платформы на Windows подтверждают контракты кода, но не TCC, AVFoundation, Retina, уведомления или MPS на реальном MacBook.

## 14. Сравнить первый и повторный запуск

Закройте остальные экземпляры Workplace Guard и выполните из папки проекта:

```bash
python scripts/profile_startup.py --seconds 12 --report .cache/mac-test/startup-comparison.json
```

Будут два последовательных видимых подключения камеры: первый сеанс с пустым
кэшем моделей и второй с повторным использованием моделей. Это явные
диагностические Start/Stop, а не повторное открытие камеры при обычном запуске.
Кадры не сохраняются, защита и уведомления не вызываются. Файловый кэш macOS
не очищается. Первый сеанс не следует называть холодной загрузкой самого Mac.
Передайте оба времени первого кадра, `models_ready_seconds`,
`first_security_decision_seconds`, фактические FPS и JSON целиком.

Для установленной `.app` откройте «Диагностика» и сохраните отчёт
`startup_profile`: он содержит начало Python runtime, создание Qt и первый
paint event главного окна. Загрузчик ОС до Python и физическое появление
пикселей на дисплее в это измерение не входят. Время ответа на запрос
разрешения камеры записывается отдельно и не считается работой драйвера.
