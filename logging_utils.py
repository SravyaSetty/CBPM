# logging_utils.py
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(parents=True, exist_ok=True)

DATA_VALIDATION_LOG = LOGS_DIR / "data_validation_log.jsonl"


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False)
        f.write("\n")


def log_data_validation(record: Dict[str, Any]) -> None:
    timestamp = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    record_with_ts = {"timestamp": timestamp, **record}
    append_jsonl(DATA_VALIDATION_LOG, record_with_ts)
