"""Outstanding native children of this application, checked by OS handle."""
import sys


def pending_processes():
    result = {}
    for role, module_name, query in (
        ("camera", "workplace_guard.camera", "pending_camera_pids"),
        ("YOLO", "workplace_guard.yolo_runtime", "pending_model_pids"),
    ):
        module = sys.modules.get(module_name)
        if module is not None:
            pids = getattr(module, query)()
            if pids:
                result[role] = pids
    return result
