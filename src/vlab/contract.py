"""Requests of the first project (contract v1.0) as load for a server."""

from __future__ import annotations

import json
from pathlib import Path

BODY_FIELDS = ("messages", "max_tokens", "temperature", "response_format", "tools")


def load_requests(path: Path) -> list[dict]:
    requests = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("schema_version") != "1.0":
            raise ValueError(f"{path}:{number}: schema_version {row.get('schema_version')!r}, expected 1.0")
        if "messages" not in row:
            raise ValueError(f"{path}:{number}: no messages. Expected outcomes are for scoring, not for load")
        requests.append(
            {
                "request_id": row["request_id"],
                "load_type": row["load_type"],
                "body": {name: row[name] for name in BODY_FIELDS if name in row},
            }
        )
    return requests
