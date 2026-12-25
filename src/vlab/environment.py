"""What the numbers were measured on. No user name, host name or address gets into the file."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import urllib.request
from datetime import UTC, datetime
from importlib.metadata import version

GPU_QUERY = "name,memory.total,driver_version,compute_cap"


def _run(*command: str) -> str | None:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None


def _get(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return json.loads(response.read())
    except (OSError, ValueError):
        return None


def same_place(old: dict, new: dict) -> list[str]:
    """What changed between two starts of one run. A resumed run must not mix machines, engines or models."""
    return [key for key in ("engine", "model", "revision", "gpu", "chip") if old.get(key) != new.get(key)]


def collect(plan: dict, base_url: str) -> dict:
    root = base_url.removesuffix("/v1")
    served = (_get(f"{base_url}/models") or {}).get("data") or [{}]
    engine_version = (_get(f"{root}/version") or {}).get("version")
    served_model = served[0].get("id")
    name = "sse-mock" if served_model == "mock" else "vllm" if engine_version else "unknown"
    return {
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "platform": plan["platform"],
        "engine": {
            "name": name, "version": engine_version, "served_model": served_model,
            "max_model_len": served[0].get("max_model_len"),
        },
        "model": plan["model"],
        "revision": plan.get("revision"),
        "nvidia_smi": _run("nvidia-smi"),
        "gpu": _run("nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader"),
        "chip": _run("sysctl", "-n", "machdep.cpu.brand_string"),
        "memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        "cpu_count": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("aiohttp", "tokenizers")},
        "commands": {name: _run(*command) for name, command in plan.get("environment_commands", {}).items()},
    }
