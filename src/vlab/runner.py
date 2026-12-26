"""Run a measurement plan: one program for the stub, the Mac, Kaggle and a rented machine.

It saves raw records only. Every number of a report is recounted from them by `vlab.report`.
A started run continues where it stopped: a point with a `point.json` is not measured again.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import http.client
import itertools
import json
import random
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import aiohttp
import yaml

from vlab import crosscheck, selfcheck
from vlab.contract import load_requests
from vlab.environment import collect, same_place
from vlab.launcher import Server, ServerError
from vlab.load import closed_loop, open_loop
from vlab.prompts import SETS, ChatTokenizer, build_set
from vlab.schedule import exact_offsets, load_schedule, save_schedule

CALIBRATION_REQUESTS = 500


def write_gz(path: Path, text: str) -> None:
    path.write_bytes(gzip.compress(text.encode(), mtime=0))


def read_gz(path: Path) -> str:
    return gzip.decompress(path.read_bytes()).decode()


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


# What a dead or refusing server looks like from here.
POINT_ERRORS = (OSError, http.client.HTTPException, aiohttp.ClientError, RuntimeError)


def say(text: str) -> None:
    print(f"{datetime.now().strftime('%H:%M:%S')} {text}", flush=True)


def make_order(plan: dict) -> list[dict]:
    """Repeat by repeat; inside a repeat the configurations and their points are shuffled with the seed.

    Points of one configuration stay together, because every change of configuration restarts the server.
    """
    rng = random.Random(plan["seed"])
    order = []
    for repeat in range(1, max(b["repeats"] for b in plan["blocks"]) + 1):
        by_config: dict[str, list[dict]] = {}
        for block in plan["blocks"]:
            if repeat > block["repeats"]:
                continue
            for config in block["configs"]:
                for name in block["sets"]:
                    for level in block["levels"]:
                        point = {
                            "id": f"r{repeat}-{config}-{name}-{level:g}", "block": block["name"],
                            "config": config, "set": name, "level": level, "repeat": repeat,
                        }
                        by_config.setdefault(config, []).append(point)
        configs = sorted(by_config)
        rng.shuffle(configs)
        for config in configs:
            rng.shuffle(by_config[config])
            order += by_config[config]
    return order


class Requests:
    """Requests of a set, the same ones for every configuration, level and repeat."""

    def __init__(self, plan: dict) -> None:
        self.seed = plan["seed"]
        self.model = plan["model"]
        self.tokenizer = ChatTokenizer.load()
        self.export = Path(plan.get("dialog_export", "contract/sample.requests.jsonl"))
        self.skip: dict[str, str] = plan.get("dialog_skip", {})  # request_id -> why it is not sent
        self._built: dict[tuple[str, int], list[dict]] = {}

    def take(self, name: str, count: int, salt: str, seed_shift: int = 0) -> list[dict]:
        """`salt` separates the prefix cache of one point from every other point."""
        if name not in SETS:
            return self._dialogs(count, salt)
        key = (name, seed_shift)
        if len(self._built.get(key, [])) < count:
            self._built[key] = build_set(name, count, self.seed + seed_shift, self.tokenizer)
        return [self._with_extra(r, salt) for r in self._built[key][:count]]

    def endless(self, name: str, count: int, salt: str, seed_shift: int) -> Iterator[dict]:
        """The same `count` requests round after round, every round with its own cache."""
        for turn in itertools.count():
            yield from self.take(name, count, f"{salt}-{turn}", seed_shift)

    def _dialogs(self, count: int, salt: str) -> list[dict]:
        source = load_requests(self.export)
        if unknown := set(self.skip) - {r["request_id"] for r in source}:
            raise ValueError(f"dialog_skip names requests that {self.export} does not have: {sorted(unknown)}")
        source = [r for r in source if r["request_id"] not in self.skip]
        # The export is shorter than a point. Each pass over it gets its own salt, so a full request
        # is never answered from the cache of its own earlier copy.
        return [
            self._with_extra(
                {**source[i % len(source)], "request_id": f"{source[i % len(source)]['request_id']}#{i}"},
                f"{salt}-{i // len(source)}",
            )
            for i in range(count)
        ]

    def _with_extra(self, request: dict, salt: str) -> dict:
        return {**request, "extra": {"model": self.model, "cache_salt": salt}}


class GpuSampler:
    """nvidia-smi once a second in its own process. Without the program there is simply no file."""

    FIELDS = ("utilization.gpu", "memory.used", "power.draw", "clocks.sm", "temperature.gpu")

    def __init__(self, path: Path) -> None:
        self.path = path
        self._process: subprocess.Popen | None = None

    def __enter__(self) -> None:
        query = f"--query-gpu={','.join(self.FIELDS)}"
        command = ["nvidia-smi", "-i", "0", query, "--format=csv,noheader,nounits", "-l", "1"]
        try:
            with self.path.open("wb") as out:
                self._process = subprocess.Popen(command, stdout=out, stderr=subprocess.DEVNULL)
        except OSError:
            self.path.unlink(missing_ok=True)

    def __exit__(self, *_) -> None:
        if self._process is not None:
            self._process.terminate()
            self._process.wait()


def fetch_metrics(base_url: str) -> str:
    with urllib.request.urlopen(base_url.removesuffix("/v1") + "/metrics", timeout=30) as response:
        return response.read().decode()


class Run:
    def __init__(self, plan: dict, out: Path) -> None:
        self.plan, self.out = plan, out
        self.started = time.monotonic()
        self.requests = Requests(plan)
        self.server = Server(plan["engine"], plan["model"], out / "logs")
        self.current: str | None = None
        self.failed_starts: dict[str, int] = {}
        self.uncalibrated: dict[str, str] = {}

    def use(self, config: str) -> None:
        """Have the server running with this configuration."""
        if self.current == config:
            return
        self.server.stop()
        self.current = None
        say(f"starting the server: {config}")
        self.server.start(server_arguments(self.plan, config))
        self.current = config
        path, found = self.out / "environment.json", collect(self.plan, self.server.base_url)
        if not path.exists():
            write_json(path, found)
        elif changed := same_place(json.loads(path.read_text()), found):
            raise ValueError(f"{self.out} was measured with another {', '.join(changed)}. Take a new folder")

    def selfcheck(self) -> float:
        path = self.out / "selfcheck.json"
        if not path.exists():
            settings = self.plan["selfcheck"]
            say(f"self-check of the client at {3 * self.plan['max_rate_per_s']} requests/s")
            write_json(
                path, selfcheck.check(self.plan["max_rate_per_s"], settings["duration_s"], settings["limit_ms"])
            )
        return json.loads(path.read_text())["verified_rate_per_s"]

    def calibrate(self) -> dict:
        path = self.out / "calibration.json"
        settings = self.plan["calibration"]
        found = json.loads(path.read_text())["sets"] if path.exists() else {}
        for name in sorted({s for b in self.plan["blocks"] for s in b["sets"]} - set(found)):
            for attempt in (1, 2):
                try:
                    found[name] = {"capacity_per_s": self.capacity(name), "concurrency": settings["concurrency"]}
                    break
                except POINT_ERRORS as error:
                    # A capacity counted over failures would make every level of the set wrong: never saved.
                    reason = f"{type(error).__name__}: {error}".splitlines()[0][:200]
                    say(f"calibration of {name}, attempt {attempt}, failed: {reason}")
                    self.uncalibrated[name] = f"no calibration: {reason}"
                    self.server.stop()
                    self.current = None
            write_json(path, {"config": settings["config"], "sets": found})
        return found

    def capacity(self, name: str) -> float:
        settings = self.plan["calibration"]
        self.use(settings["config"])
        # Its own seed: a calibration request never comes back in a measured point.
        count = settings.get("requests", CALIBRATION_REQUESTS)
        requests = self.requests.endless(name, count, f"calibration-{name}", 1000)
        result = asyncio.run(
            closed_loop(
                self.server.base_url, requests, settings["concurrency"], settings["warmup_s"] + settings["measure_s"],
                warmup_s=settings["warmup_s"], timeout_s=self.plan["point"]["timeout_s"],
            )
        )
        failed = [r for r in result.records if r.status != "ok"]
        if failed or not result.completed_per_s:
            first = f", the first: {failed[0].status} {failed[0].error or ''}" if failed else ""
            raise RuntimeError(f"{len(failed)} of {len(result.records)} calibration requests failed{first}")
        say(f"capacity of {name}: {result.completed_per_s:.2f} requests/s")
        return result.completed_per_s

    def schedule(self, point: dict, rate: float) -> tuple[Path, list[float]]:
        """One saved schedule for a set and a level, shared by configurations and repeats."""
        path = self.out / "schedules" / f"{point['set']}-{point['level']:g}.json"
        if not path.exists():
            warmup, window = self.plan["point"]["warmup_s"], self.plan["point"]["measure_s"]
            seed = int(hashlib.sha256(f"{self.plan['seed']}:{path.stem}".encode()).hexdigest()[:8], 16)
            offsets = exact_offsets(rate, warmup, window, seed)
            save_schedule(path, offsets, rate=rate, warmup_s=warmup, measure_s=window, seed=seed)
        return path, load_schedule(path)["offsets_s"]

    def measure(self, point: dict, rate: float) -> None:
        settings = self.plan["point"]
        path, offsets = self.schedule(point, rate)
        requests = self.requests.take(point["set"], len(offsets) + 1, point["id"])
        url = self.server.base_url
        folder = self.out / "points" / point["id"]
        folder.mkdir(parents=True, exist_ok=True)
        if point["set"] == "long_shared":
            # Puts the common document into the cache before the clock starts.
            warm = asyncio.run(open_loop(url, requests[-1:], [0.0], extra_body={"max_tokens": 1}))
            if warm.records[0].status != "ok":
                raise RuntimeError(f"the common document did not get into the cache: {warm.records[0].error}")
        before = fetch_metrics(url)
        with GpuSampler(folder / "gpu.csv"):
            result = asyncio.run(
                open_loop(
                    url, requests[: len(offsets)], offsets, warmup_s=settings["warmup_s"],
                    duration_s=settings["warmup_s"] + settings["measure_s"], timeout_s=settings["timeout_s"],
                    count_tokens=self.requests.tokenizer.count_text,
                )
            )
        # Saved before the next question to the server: if it died, the records show how.
        write_gz(folder / "records.jsonl.gz", "".join(json.dumps(r.to_dict()) + "\n" for r in result.records))
        write_gz(folder / "samples.jsonl.gz", "".join(json.dumps(s) + "\n" for s in result.samples))
        after = fetch_metrics(url)
        write_gz(folder / "metrics_before.txt.gz", before)
        write_gz(folder / "metrics_after.txt.gz", after)
        # Written last: its presence means that the point is complete.
        write_json(
            folder / "point.json",
            {
                **point, "offered_per_s": rate, "scheduled": len(offsets), "sent": result.sent,
                "schedule_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "window_s": [result.measured_from_s - result.started_s, result.measured_to_s - result.started_s],
                "completed_per_s": result.completed_per_s,
                "server_start": self.server.starts,
                "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
            },
        )

    def run(self) -> None:
        order = make_order(self.plan)
        write_json(self.out / "order.json", order)
        done, not_done = [], []
        try:
            verified = self.selfcheck()
            capacity = self.calibrate() if self._pending(order) else {}
            longest = sum(self.plan["point"][k] for k in ("warmup_s", "measure_s", "timeout_s"))
            for number, point in enumerate(order, 1):
                if (self.out / "points" / point["id"] / "point.json").exists():
                    done.append(point["id"])
                    continue
                if time.monotonic() - self.started + longest > self.plan["budget_s"]:
                    not_done.append({"id": point["id"], "reason": "time budget"})
                    continue
                if point["set"] not in capacity:
                    not_done.append({"id": point["id"], "reason": self.uncalibrated[point["set"]]})
                    continue
                rate = point["level"] * capacity[point["set"]]["capacity_per_s"]
                if rate > verified:
                    not_done.append({"id": point["id"], "reason": f"{rate:.1f}/s is above the client's {verified:g}/s"})
                    continue
                if self.failed_starts.get(point["config"], 0) >= 2:
                    not_done.append({"id": point["id"], "reason": f"the server does not start with {point['config']}"})
                    continue
                say(f"[{number}/{len(order)}] {point['id']} at {rate:.2f} requests/s")
                try:
                    self.use(point["config"])
                    self.measure(point, rate)
                except POINT_ERRORS as error:
                    # One bad point must not cost the rest of a paid hour: restart the server and go on.
                    reason = f"{type(error).__name__}: {error}".splitlines()[0][:200]
                    say(f"failed: {reason}")
                    not_done.append({"id": point["id"], "reason": reason})
                    self.failed_starts[point["config"]] = self.failed_starts.get(point["config"], 0) + isinstance(
                        error, ServerError
                    )
                    self.server.stop()
                    self.current = None
                    continue
                done.append(point["id"])
            self.crosscheck(capacity)
        finally:
            self.server.stop()
            write_json(
                self.out / "run.json",
                {"finished_at": datetime.now(UTC).isoformat(timespec="seconds"), "done": done, "not_done": not_done},
            )
            say(f"done {len(done)}, not done {len(not_done)}")

    def crosscheck(self, capacity: dict) -> None:
        """One comparable load through this client and through `vllm bench serve`."""
        settings, path = self.plan.get("crosscheck"), self.out / "crosscheck.json"
        if not settings or path.exists() or settings["set"] not in capacity:
            return
        if time.monotonic() - self.started > self.plan["budget_s"]:
            say("no time left for the comparison with vllm bench serve")
            return
        self.use(settings["config"])
        rate = settings["level"] * capacity[settings["set"]]["capacity_per_s"]
        requests = self.requests.take(settings["set"], settings["requests"], "crosscheck", seed_shift=2000)
        try:
            found = crosscheck.compare(self.plan, self.server.base_url, requests, rate, self.out / "bench")
        except (*POINT_ERRORS, subprocess.SubprocessError, KeyError) as error:
            found = {"failed": f"{type(error).__name__}: {error}".splitlines()[0][:200]}
        write_json(path, found)

    def _pending(self, order: list[dict]) -> bool:
        return self.plan["budget_s"] > 0 and any(
            not (self.out / "points" / p["id"] / "point.json").exists() for p in order
        )


MOCK_ENGINE = {
    "launcher": "process", "port": 18096, "ready_timeout_s": 20,
    "command": ["{python}", "-m", "vlab.mock_server", "--port", "{port}", "--ttft-ms", "50", "--tpot-ms", "1",
                "--slots", "4"],
}


def choose_engine(plan: dict, engine: str | None) -> dict:
    """A plan with several ways to start the server gets the chosen one; the rest is dropped."""
    if "engines" not in plan:
        return plan
    if engine not in plan["engines"]:
        raise ValueError(f"choose --engine from {sorted(plan['engines'])}")
    return {**{k: v for k, v in plan.items() if k != "engines"}, "engine": plan["engines"][engine]}


def server_arguments(plan: dict, config: str) -> list[str]:
    """What the server is started with. A plan names its model once; the stub has no revision and no model."""
    named = ["--model", plan["model"], "--revision", plan["revision"]] if "revision" in plan else []
    return [*named, *plan.get("common", []), *plan["configs"][config]]


def dry(plan: dict) -> dict:
    """The same sets, blocks, levels and order on the stub, short and with one repeat.

    The result is labelled as the stub, so it can never be shown as a result of the real platform.
    """
    left_out = ("engines", "common", "revision", "crosscheck", "environment_commands")
    return {
        **{k: v for k, v in plan.items() if k not in left_out},
        "platform": "mock", "label": f"SSE-заглушка, сухой прогон плана {plan['name']}", "model": "mock",
        "engine": MOCK_ENGINE,
        "point": {"warmup_s": 0.5, "measure_s": 1.5, "timeout_s": 30},
        "selfcheck": {"duration_s": 2, "limit_ms": 20},
        "max_rate_per_s": 40,
        "calibration": {**plan["calibration"], "concurrency": 8, "warmup_s": 0.5, "measure_s": 2, "requests": 150},
        "budget_s": 900,
        "configs": {name: [] for name in plan["configs"]},
        "blocks": [{**block, "repeats": 1} for block in plan["blocks"]],
    }


def run_plan(plan: dict, out: Path, spent_s: float = 0.0) -> None:
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "plan.yaml"
    if saved.exists() and yaml.safe_load(saved.read_text()) != plan:
        raise ValueError(f"{out} holds results of another plan. Take a new folder")
    saved.write_text(yaml.safe_dump(plan, allow_unicode=True, sort_keys=False))
    run = Run(plan, out)
    run.started -= spent_s
    run.run()


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped by a signal"))  # `finally` then stops the server
    parser = argparse.ArgumentParser(description="Run a measurement plan and save raw results.")
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", help="which entry of `engines` starts the server")
    parser.add_argument("--dry-run", action="store_true", help="the same plan, short, on the local stub")
    parser.add_argument("--spent-s", type=float, default=0.0, help="seconds of the time budget already used")
    args = parser.parse_args()
    plan = yaml.safe_load(args.plan.read_text())
    run_plan(dry(plan) if args.dry_run else choose_engine(plan, args.engine), args.out, args.spent_s)


if __name__ == "__main__":
    main()
