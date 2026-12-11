"""Explicit metadata-only real-camera identity evaluation, using an existing owner.

Example: python scripts/check_identity.py --scenario owner --seconds 30 --report owner-check.json
Close other Workplace Guard sessions before running this developer tool.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    from workplace_guard.identity_evaluation import SCENARIOS
    parser = argparse.ArgumentParser(description="Локальная проверка личности с реальной камерой, без записи изображений.")
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--seconds", type=float, default=30.)
    parser.add_argument("--report", required=True, help="Отдельный JSON-файл отчёта.")
    parser.add_argument("--data-dir", help="Каталог существующего профиля и настроек. По умолчанию — данные установленного приложения Windows.")
    parser.add_argument("--continuity-seconds", type=float,
                        help="Экспериментальный локальный срок continuity: 2–10 с; настройки не сохраняются.")
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 300:
        parser.error("--seconds должен быть больше 0 и не больше 300.")
    if args.continuity_seconds is not None and (not math.isfinite(args.continuity_seconds)
                                               or not 2 <= args.continuity_seconds <= 10):
        parser.error("--continuity-seconds должен быть от 2 до 10 секунд.")
    directory = args.data_dir or os.environ.get("WORKPLACE_GUARD_HOME")
    if directory is None and sys.platform == "win32":
        directory = str(Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "WorkplaceGuard")
    elif directory is None and sys.platform == "darwin":
        from workplace_guard.platforms import get_platform
        directory = str(get_platform().data_directory())
    if directory is not None:
        os.environ["WORKPLACE_GUARD_HOME"] = str(Path(directory).expanduser().resolve())
    from workplace_guard.logging_setup import configure_logging
    from workplace_guard.settings import SettingsStore
    from workplace_guard.identity_evaluation import run_identity_check
    configure_logging()
    store = SettingsStore()
    settings = store.load()
    if args.continuity_seconds is not None:
        settings = dict(settings, owner_continuity_enabled=True, owner_continuity_seconds=args.continuity_seconds)
        print("Диагностический срок continuity изменён только в памяти. Более длинное доверие требует "
              "проверки подмены человека; это не подтверждённая настройка production.", flush=True)
    if store.warning:
        print(store.warning, file=sys.stderr)
    try:
        return run_identity_check(settings, scenario=args.scenario,
                                  seconds=args.seconds, report_path=args.report)
    except (OSError, ValueError) as error:
        print(f"Не удалось выполнить проверку: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
