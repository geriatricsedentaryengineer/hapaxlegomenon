"""Small shared helpers."""
from __future__ import annotations

import re
import sys


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)[:120] or "transcript"
