"""Stage records, the run state file and file hashes. All JSON writes go through a temp file and a rename."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RECORD_DIR = "stage_records"
RUN_STATE_NAME = "pipeline_run.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_entry(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    return {"path": str(path), "sha256": sha256_file(path) if path.is_file() else None}


def write_json(path: str | Path, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(temp, path)
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def record_path(run_dir: Path, stage: str) -> Path:
    return Path(run_dir) / RECORD_DIR / f"{stage}.json"


def read_record(run_dir: Path, stage: str) -> dict | None:
    path = record_path(run_dir, stage)
    if not path.exists():
        return None
    try:
        record = read_json(path)
    except ValueError:
        return {"status": "corrupt", "message": f"{path.name} is not valid JSON"}
    return record if isinstance(record, dict) else {"status": "corrupt"}


def write_record(run_dir: Path, stage: str, record: dict) -> Path:
    return write_json(record_path(run_dir, stage), record)
