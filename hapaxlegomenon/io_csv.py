"""Stage 7 - dataset CSV I/O. Exactly two columns: question, answer. Writes are atomic."""
from __future__ import annotations

import csv
import os
from pathlib import Path

FIELDS = ["question", "answer"]


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return [{"question": r["question"], "answer": r["answer"]} for r in csv.DictReader(f)]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r[k] for k in FIELDS} for r in rows)
    os.replace(tmp, path)
