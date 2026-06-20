"""Diagnose the Isaac Sim standalone Python + Isaac Lab import environment.

Run with:

    ~/isaacsim/python.sh scripts/doctor_isaac_env.py --isaaclab-root ~/Developer/IsaacLab
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path


def _check_import(module_name: str) -> bool:
    try:
        __import__(module_name)
    except Exception as exc:  # noqa: BLE001 - diagnostic script
        print(f"[FAIL] import {module_name}: {exc!r}")
        return False
    print(f"[ OK ] import {module_name}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--isaaclab-root", type=Path, default=None)
    args = parser.parse_args()

    print("[INFO] executable:", sys.executable)
    print("[INFO] python:", sys.version.replace("\n", " "))
    print("[INFO] platform:", platform.platform())
    print("[INFO] OMNI_KIT_ACCEPT_EULA:", os.environ.get("OMNI_KIT_ACCEPT_EULA"))
    print("[INFO] OMNI_KIT_ALLOW_ROOT:", os.environ.get("OMNI_KIT_ALLOW_ROOT"))

    ok = True
    ok &= _check_import("carb")
    ok &= _check_import("isaacsim")
    ok &= _check_import("h5py")

    if args.isaaclab_root is not None:
        root = args.isaaclab_root.expanduser().resolve()
        print("[INFO] IsaacLab root:", root)
        if not root.exists():
            print("[FAIL] IsaacLab root does not exist")
            return 1
        source_paths = [
            root / "source" / "isaaclab",
            root / "source" / "isaaclab_assets",
            root / "source" / "isaaclab_tasks",
            root / "source" / "isaaclab_rl",
        ]
        for path in reversed(source_paths):
            if path.exists():
                sys.path.insert(0, str(path))
                print("[INFO] added source path:", path)
            else:
                print("[WARN] missing source path:", path)

        ok &= _check_import("isaaclab")
        ok &= _check_import("isaaclab_assets")
        ok &= _check_import("isaaclab_tasks")
        ok &= _check_import("isaaclab_rl")

    if ok:
        print("[PASS] Isaac environment imports look usable.")
        return 0
    print("[FAIL] Isaac environment has missing imports.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

