"""Measure process creation -> first real main-window paint without using a camera.

Each run owns isolated temporary application data. The user's profile, settings,
camera and active protection are never used. Windows invokes the launched window's explicit Exit button and checks process exit.
OS caches are not flushed, so this cannot claim a cold boot measurement.
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def first_paint_profile(text):
    marker = "Startup first Qt main-window paint: "
    for line in text.splitlines():
        if marker in line:
            try:
                value = ast.literal_eval(line.split(marker, 1)[1])
            except (ValueError, SyntaxError):
                continue
            if (isinstance(value, dict) and isinstance(value.get("milestones_seconds"), dict)
                    and "main_window_first_paint" in value["milestones_seconds"]):
                return value
    return None


def request_exit(processes):
    """Invoke the visible Exit button only within the measured process tree."""
    script = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName WindowsBase, UIAutomationTypes, UIAutomationClient
$element = [System.Windows.Automation.AutomationElement]
$scope = [System.Windows.Automation.TreeScope]
$any = [System.Windows.Automation.Condition]::TrueCondition
$button = [System.Windows.Automation.ControlType]::Button
$owned = @(PROCESS_IDS)
foreach ($window in $element::RootElement.FindAll($scope::Children, $any)) {
    if ($window.Current.ProcessId -notin $owned) { continue }
    foreach ($item in $window.FindAll($scope::Descendants, $any)) {
        if ($item.Current.ControlType -eq $button -and
            $item.Current.Name.Trim() -eq 'Полностью выйти' -and $item.Current.IsEnabled) {
            $item.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
            exit 0
        }
    }
}
exit 1
"""
    script = script.replace("PROCESS_IDS", ",".join(str(item.pid) for item in processes))
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    subprocess.run([str(powershell), "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                   timeout=8, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   creationflags=subprocess.CREATE_NO_WINDOW)


def run_once(command, *, timeout=30.):
    from workplace_guard.settings import defaults
    # Windows security scanners can retain an already-exited process's log
    # handle briefly. Cleanup is bounded and reported separately from timing.
    temporary = tempfile.TemporaryDirectory(prefix="wg-gui-startup-", ignore_cleanup_errors=True)
    with temporary as directory:
        home = Path(directory)
        settings = defaults() | {"setup_complete": True, "monitor_on_start": False,
            "close_to_tray": False, "protection_enabled": False, "protection_mode": "monitor",
            "notifications_enabled": False, "snapshots_enabled": False}
        (home / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        env = os.environ.copy()
        env["WORKPLACE_GUARD_HOME"] = str(home)
        # No offscreen rendering: this measures a real displayed Qt window.
        env.pop("QT_QPA_PLATFORM", None)
        started = time.monotonic()
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        profile = None
        first_observed = None
        forced = False
        try:
            while time.monotonic() - started < timeout and process.poll() is None:
                log = home / "logs" / "workplace_guard.log"
                if log.is_file():
                    profile = first_paint_profile(log.read_text(encoding="utf-8", errors="replace"))
                    if profile is not None:
                        first_observed = time.monotonic()
                        break
                time.sleep(.01)
        finally:
            if process.poll() is None:
                root = psutil.Process(process.pid)
                owned = [root, *root.children(recursive=True)]
                try:
                    request_exit(owned)
                    process.wait(timeout=10)
                except (OSError, subprocess.SubprocessError):
                    forced = True
                    for item in reversed(owned):
                        try:
                            item.kill()
                        except psutil.NoSuchProcess:
                            pass
                    process.wait(timeout=5)
        report = {"passed": profile is not None and not forced and process.returncode == 0,
                "process_to_paint_observed_seconds": None if first_observed is None else first_observed-started,
                "poll_interval_seconds": .01, "startup_profile": profile,
                "normal_exit": not forced, "exit_code": process.returncode,
                "camera_used": False, "profile_loaded": False,
                "cache_condition": "OS filesystem caches uncontrolled; not a cold boot"}
    for _ in range(30):
        if not home.exists():
            break
        try:
            shutil.rmtree(home)
        except OSError:
            time.sleep(.1)
    report["temporary_data_cleaned"] = not home.exists()
    report["passed"] = report["passed"] and report["temporary_data_cleaned"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, help="GUI EXE; otherwise use source main.py --gui")
    parser.add_argument("--runs", type=int, choices=(1, 2, 3, 4, 5), default=3)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("Requires a Windows desktop; no offscreen or cross-platform claims")
    if args.report.exists():
        parser.error("Report exists; choose a new filename")
    command = [str(args.exe.resolve())] if args.exe else [sys.executable, str(ROOT / "main.py"), "--gui"]
    rows = [run_once(command) for _ in range(args.runs)]
    report = {"measurement_scope": "Parent monotonic clock before Popen -> first Qt paint log observed; "
              "includes process/bootloader startup and <=10ms polling overhead. "
              "Qt paint is not desktop-compositor presentation. No camera/models/profile/protection used.",
              "target": "frozen GUI" if args.exe else "source GUI", "sessions": rows,
              "passed": all(row["passed"] for row in rows)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
