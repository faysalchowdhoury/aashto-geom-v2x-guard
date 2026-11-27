"""Append-only provenance log (artifacts/data_provenance.json)."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path

PROV = Path("artifacts/data_provenance.json")


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record(key: str, entry: dict) -> None:
    PROV.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(PROV.read_text()) if PROV.exists() else {}
    entry = dict(entry)
    entry["retrieved_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    data[key] = entry
    PROV.write_text(json.dumps(data, indent=2))
