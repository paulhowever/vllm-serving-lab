"""Ask the running Prometheus and Grafana whether every panel of the dashboard has data.

Needs `make observability-up` and a vLLM server under load on port 8000.
"""

import json
import math
import re
import sys
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOARD = ROOT / "observability" / "grafana" / "dashboards" / "vllm.json"
OUT = ROOT / "results" / "observability" / "dashboard-check.json"
PROMETHEUS, GRAFANA = "http://127.0.0.1:19090", "http://127.0.0.1:13000"


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.loads(response.read())


def value(expression: str) -> float | None:
    """The newest number of the last five minutes: a mean over no requests is NaN and does not count."""
    now = datetime.now(UTC).timestamp()
    query = urllib.parse.urlencode({"query": expression, "start": now - 300, "end": now, "step": 5})
    series = get(f"{PROMETHEUS}/api/v1/query_range?{query}")["data"]["result"]
    numbers = [float(v) for s in series for _, v in s["values"]]
    return next((n for n in reversed(numbers) if math.isfinite(n)), None)


def model() -> str | None:
    query = urllib.parse.urlencode({"query": "last_over_time(vllm:num_requests_running[5m])"})
    series = get(f"{PROMETHEUS}/api/v1/query?{query}")["data"]["result"]
    name = series[0]["metric"].get("model_name", "") if series else ""
    # An offline cache makes vLLM report a local path: keep the model, drop the home folder.
    cached = re.search(r"models--(.+?)--(.+?)/", name)
    return "/".join(cached.groups()) if cached else name or None


def main() -> None:
    board = json.loads(BOARD.read_text())
    shown = get(f"{GRAFANA}/api/dashboards/uid/{board['uid']}")["dashboard"]
    found = {
        f"{panel['title']}: {target['legendFormat']}": value(target["expr"])
        for panel in shown["panels"] for target in panel["targets"]
    }
    versions = {
        "prometheus": get(f"{PROMETHEUS}/api/v1/status/buildinfo")["data"]["version"],
        "grafana": get(f"{GRAFANA}/api/health")["version"],
        "server": "no vLLM" if value("vllm:cache_config_info") is None else "vLLM", "model": model(),
    }
    same = [p["targets"] for p in shown["panels"]] == [p["targets"] for p in board["panels"]]
    result = {
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"), "versions": versions,
        "grafana_shows_the_file": same, "last_values": found,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    empty = [name for name, number in found.items() if number is None]
    sys.exit(f"no data: {empty}" if empty or not same else 0)


if __name__ == "__main__":
    main()
