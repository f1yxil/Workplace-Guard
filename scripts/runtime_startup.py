"""Earliest custom Python hook timing, without importing Qt/CV/application code."""
import os
import sys
import time


_record = getattr(sys, "_workplace_guard_startup_record", None)
if not isinstance(_record, dict) or _record.get("pid") != os.getpid():
    sys._workplace_guard_startup_record = {
        "started_at": time.monotonic(),
        "pid": os.getpid(),
    }
