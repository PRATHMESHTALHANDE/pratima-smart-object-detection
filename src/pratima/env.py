"""Lightweight zero-dependency .env loader for local Pratima overrides."""

from __future__ import annotations

import os
from pathlib import Path


def load_local_env(env_path: Path | str = ".env") -> bool:
    """Load key=value pairs from a local .env file into os.environ using setdefault."""
    path = Path(env_path)
    if not path.is_file():
        return False

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)
    return True
