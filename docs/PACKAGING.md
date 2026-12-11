# Windows-сборка и подпись Workplace Guard

Версия берётся только из `workplace_guard/version.py`. Текущая версия сохранена:
`0.1.0`; новая версия без решения автора проекта не назначалась. PyInstaller
подставляет её в Windows resources обоих EXE и в `build/release-notes.md`.
Inno Setup читает ProductVersion/FileVersion готового GUI EXE. GUI, diagnostics,
self-test, Setup и заметки выпуска получают один номер.

## Чистая сборка

Из корня проекта на Windows x64:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1 -Installer
```

Если зависимости и четыре модели уже подготовлены, можно полностью исключить
установку пакетов и скачивание весов на этапе сборки:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1 -Installer -SkipDependencies -SkipModelDownload
```

Скрипт проверяет toolchain и настройки подписи до удаления предыдущей сборки.
Ранее созданные `WorkplaceGuard-Setup-CurrentUser-v<версия>.exe` предварительно
копируются в `artifacts/legacy-installers/` с уникальным суффиксом времени и
проверкой SHA256. При ошибке архивации очистка не начинается. Этот архив не
входит в текущую дистрибуцию и остаётся вне очищаемых `build/` и `dist/`.
Удаляются только проверенные каталоги `build/` и `dist/`; junction/symlink
в этих каталогах запрещает очистку. Пользовательские данные не затрагиваются.
Затем выполняются весь pytest, compileall, source self-test, чистая сборка
PyInstaller, проверка настоящего PE subsystem и Windows metadata, frozen
self-test, при необходимости подпись и Setup, read-only аудит размера bundle.

Результаты:

- `dist/WorkplaceGuard/WorkplaceGuard.exe` — GUI без консоли;
- `dist/WorkplaceGuard/WorkplaceGuardCLI.exe` — отдельная консольная диагностика;
- `dist/installer/WorkplaceGuard-Setup-v<версия>.exe` — единственный Windows Setup,
  для всех пользователей в Program Files, с правами администратора при установке;
- `build/release-validation.json` — фактическая версия Inno и режим подписи;
- `build/bundle-audit.json`, `build/bundle-audit.md` — размеры, top 30, PE flags,
  совпадающие DLL;
- `build/validation/<id>/` — source/frozen self-test и временные тестовые данные.

Для проверки без реальной камеры:

```powershell
.\dist\WorkplaceGuard\WorkplaceGuardCLI.exe --self-test
```

При переносе без Setup копируйте весь `dist/WorkplaceGuard`, включая `_internal`.
Отдельный EXE не содержит все библиотеки. Setup устанавливает GUI-ярлыки,
а developer CLI остаётся доступным в каталоге программы. Оба EXE используют
один набор библиотек и моделей. У конечного пользователя Python не требуется.
CurrentUser Setup больше не генерируется. Прямой вызов Inno с
`/DInstallScope=current-user` также отклоняется, чтобы случайно не получить
второй устаревший установщик. Стабильный AppId основного Setup сохраняется.

## Inno Setup

Поддерживаемая автоматическая ветка — Inno Setup 6, не ниже **6.7.3**.
Версии 6.7.0 и неопределённые версии отклоняются. `ISCC.exe`/`ISCmplr.dll` иногда
содержат PE version `0.0.0.0`, поэтому скрипт получает версию непосредственно от
compiler engine с помощью безопасной компиляции без выходного Setup.

Поиск включает PATH, Program Files и пользовательский LocalAppData/Programs.
Можно явно задать `-InnoCompilerPath` либо переменную `WG_ISCC`. Inno 7 не
выбирается автоматически: он требует `-AllowInno7` и полного checklist проверки
установщика. Обычная сборка использует уже установленный компилятор и никогда
не скачивает и не обновляет toolchain сама.

## Настоящая Authenticode-подпись

Без сертификата сборка работает и явно сообщает `unsigned development build`.
Такой EXE/Setup может вызвать Windows SmartScreen и «Неизвестный издатель».
В этом проекте нет фиктивной production-подписи и не создаётся self-signed
сертификат. Для выпуска нужен действующий code-signing сертификат реального
удостоверяющего центра с доступным приватным ключом, включая поддерживаемый
SignTool токен/HSM, и Windows SDK SignTool.

Сертификат предварительно устанавливается в Windows certificate store средствами
поставщика. Пароль PFX не передаётся сборке, не хранится в проекте и не пишется в
командной строке. Задайте:

- `WG_SIGN_CERT_SHA1` — thumbprint вашего code-signing сертификата;
- `WG_SIGN_TIMESTAMP_URL` — RFC3161 URL службы timestamp вашего поставщика;
- `WG_SIGNTOOL` — необязательный полный путь к `signtool.exe`;
- `WG_SIGN_CERT_STORE` — необязательное имя хранилища, по умолчанию `My`;
- `WG_SIGN_MACHINE_STORE=1` — только если нужен LocalMachine вместо CurrentUser.

После этого запустите ту же команду `build.ps1 -Installer`. Скрипт проверяет
валидность, срок, private key и code-signing EKU, подписывает GUI и CLI с SHA256
и RFC3161 timestamp, проверяет trusted signature, собирает Setup, подписывает
и проверяет финальный Setup. Неудачная подпись или timestamp останавливает
сборку. Частично заполненная конфигурация также отклоняется; она не должна
молча превращаться в unsigned release. Для обычной неподписанной сборки уберите
переменные подписи. Сетевое обращение к timestamp относится только к подписи
на машине разработчика, а установленное приложение остаётся offline.

## Метаданные и PE flags

GUI и CLI содержат ProductName, FileDescription, ProductVersion, FileVersion,
OriginalFilename, CompanyName=`Workplace Guard Project` и
LegalCopyright=`Copyright © 2026 Workplace Guard Project`. Setup получает
эквивалентные поля. Компания не является выдуманной юридической организацией.

PyInstaller используется со стандартным bootloader; Inno — со стандартным Setup
bootstrap. Аудит читает ASLR, DEP, high-entropy VA, GUARD_CF и PE checksum.
Если upstream bootloader не имеет GUARD_CF или содержит checksum=0, это честно
остаётся в отчёте. Скрипт не переписывает PE-флаги, не патчит бинарники и не
выдаёт изменённый флаг за поддержку Control Flow Guard. Доверенная Authenticode,
функциональная стабильность, ASLR и DEP важнее косметических изменений header.

## Размер и безопасное уменьшение

Базовый bundle до этой итерации: 963 MiB (1 009 567 860 байт). Основные составляющие:
PyTorch около 371 MiB, Polars runtime 167.7 MiB, OpenCV 101.6 MiB, Qt 89.2 MiB,
четыре модели 48.4 MiB и два EXE суммарно 92.8 MiB. Оба EXE имеют Python archive,
а тяжёлые DLL в `_internal` общие. Размер Setup меньше благодаря LZMA2 compression.

Из bundle исключён только доказанно неиспользуемый Polars. В установленной версии
Ultralytics его импорты находятся внутри training/benchmark/plot и
`DataExportMixin.to_df/to_csv/to_json`. Workplace Guard берёт `boxes/keypoints`
напрямую, а экспортирует SQLite-журнал стандартным `csv`. Перед исключением
source self-test всех четырёх моделей и импорты GUI/Qt успешно выполнены с
запрещёнными импортами Polars. Чистая сборка обязательно проверяет frozen
self-test, а фактическая экономия фиксируется в `build/bundle-audit.json`.
Обучение и Ultralytics DataFrame export не являются возможностями приложения.

Torch, Qt plugins, OpenCV, NumPy, face/YOLO models и необходимые DLL не удаляются
по размеру. Совпадающие DLL только перечисляются: разным загрузчикам могут быть
нужны файлы в разных каталогах. Дальнейшее уменьшение допускается только после
доказательства отсутствия использования и повторной проверки frozen runtime.

## Offline и пользовательские данные

YOLO11n, YOLO11n-pose, YuNet, SFace, Haar XML, конфигурация и UI assets проверяются
до упаковки и ещё раз перед компиляцией Setup. Frozen runtime запрещает
autoinstall/download. Веса никогда не требуют сети после установки.

Runtime data находятся в `%LOCALAPPDATA%\WorkplaceGuard`: settings, owner profile,
SQLite, snapshots и rotating logs. Program Files служит только для чтения
бинарников. Постоянный AppId сохраняет каталог при обновлении. Uninstall удаляет
программные файлы, но не удаляет профиль, журнал или настройки автоматически.
Проверка установки и разных Windows-ПК описана в `INSTALLER_TESTING.md`.
