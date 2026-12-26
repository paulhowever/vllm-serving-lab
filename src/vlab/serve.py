"""Start the engine of a plan and watch it while another project sends the load.

`/metrics` is saved once a second with the wall clock, so that the samples can be laid over a foreign log.
"""

from __future__ import annotations

import argparse
import gzip
import json
import signal
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

from vlab.environment import collect
from vlab.launcher import Server
from vlab.runner import POINT_ERRORS, fetch_metrics, say, server_arguments, write_json


def serve(plan: dict, config: str, out: Path) -> None:
    out.mkdir(parents=True)  # refuses to mix two runs in one folder
    server = Server(plan["engine"], plan["model"], out / "logs")
    try:
        server.start(server_arguments(plan, config))
        write_json(out / "environment.json", collect(plan, server.base_url))
        write_json(out / "serve.json", {"config": config, "arguments": server_arguments(plan, config)})
        say(f"{plan['model']} is ready at {server.base_url}")
        with gzip.open(out / "metrics.jsonl.gz", "wt") as file:
            for number in range(1, sys.maxsize):
                started = time.monotonic()
                try:
                    sample = {"at": datetime.now(UTC).isoformat(), "metrics": fetch_metrics(server.base_url)}
                except POINT_ERRORS as error:
                    sample = {"at": datetime.now(UTC).isoformat(), "error": repr(error)}
                file.write(json.dumps(sample) + "\n")
                if number % 60 == 1:
                    say(f"{number} samples of /metrics saved")
                time.sleep(max(0.0, 1 - (time.monotonic() - started)))
    except KeyboardInterrupt:
        say("stopping")
    finally:
        server.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--config", default="base")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    serve(yaml.safe_load(args.plan.read_text()), args.config, args.out)


if __name__ == "__main__":
    main()
