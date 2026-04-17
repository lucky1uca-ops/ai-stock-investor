"""
Append-only JSONL audit trail for every scored signal (compliance-style logging).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
AUDIT_PATH = APP_DIR / "signal_audit.jsonl"


def append_signal_audit(entry: dict[str, Any]) -> None:
    row = dict(entry)
    row["_ts"] = datetime.now(timezone.utc).isoformat()
    try:
        with AUDIT_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
    except OSError:
        pass


__all__ = ["append_signal_audit", "AUDIT_PATH"]
