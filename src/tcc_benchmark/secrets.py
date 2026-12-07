from __future__ import annotations

import os
import sys


def get_secret(name: str) -> str | None:
    """Read a secret from the process or the current Windows user environment."""
    value = os.getenv(name)
    if value or sys.platform != "win32":
        return value
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            stored, _ = winreg.QueryValueEx(key, name)
            return str(stored) if stored else None
    except (FileNotFoundError, OSError):
        return None
