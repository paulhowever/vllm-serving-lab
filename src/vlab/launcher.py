"""Start and stop the server under test. Only what this class started is ever stopped."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


class ServerError(RuntimeError):
    pass


class Server:
    """launcher: process   a local command, stopped by SIGTERM to its own process group
    launcher: compose   one service of a compose file, arguments through an environment variable
    launcher: external  somebody else's server: never started or stopped here"""

    def __init__(self, engine: dict, model: str, log_dir: Path) -> None:
        self.engine = engine
        self.port = engine.get("port", 8000)
        self.base_url = engine.get("base_url", f"http://127.0.0.1:{self.port}/v1")
        self.model = model
        self.log_dir = log_dir
        self.starts = len(list(log_dir.glob("server-*.log")))  # a resumed run keeps the earlier logs
        self._process: subprocess.Popen | None = None
        self._container = False

    def command(self, args: list[str]) -> list[str]:
        values = {"{python}": sys.executable, "{port}": str(self.port), "{model}": self.model}
        full = [*self.engine.get("command", []), *args]
        return [os.path.expandvars(values.get(str(part), str(part))) for part in full]

    def start(self, args: list[str]) -> None:
        kind = self.engine["launcher"]
        self.starts += 1
        if kind == "external":
            pass
        elif self._answers():
            raise ServerError(f"port {self.port} is taken by another server, refusing to measure it")
        elif kind == "process":
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log = self._log_path().open("wb")
            env = {**os.environ, **self.engine.get("env", {})}
            self._process = subprocess.Popen(
                self.command(args), stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env
            )
            log.close()
        elif kind == "compose":
            self._container = True
            self._compose("up", "-d", self.engine["service"], args=args)
        else:
            raise ValueError(f"unknown launcher {kind!r}")
        self._wait_ready()

    def stop(self) -> None:
        if self._process is not None:
            # The whole group, even when the server itself is gone: a child would keep the port and the card.
            if not self._end_group(signal.SIGTERM, 60):
                self._end_group(signal.SIGKILL, 30)
            self._process = None
        elif self.engine["launcher"] == "compose":
            if self._container:  # a second stop must not replace the saved log with an empty one
                self.log_dir.mkdir(parents=True, exist_ok=True)
                self._log_path().write_text(self._compose("logs", "--no-color", self.engine["service"]))
                self._container = False
            self._compose("rm", "--stop", "--force", self.engine["service"])

    def _end_group(self, sign: signal.Signals, timeout_s: float) -> bool:
        """Signal every process the server started and wait until none is left."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self._process.poll()  # collects the exit code, a dead leader does not count as alive
            try:
                os.killpg(self._process.pid, sign)
            except ProcessLookupError:
                return True
            except PermissionError:  # macOS: only processes that are already ending are left
                pass
            sign = 0
            time.sleep(0.05)
        return False

    def _log_path(self) -> Path:
        return self.log_dir / f"server-{self.starts:02d}.log"

    def _compose(self, *action: str, args: list[str] | None = None) -> str:
        env = {**os.environ, "VLLM_MODEL": self.model, "VLLM_EXTRA_ARGS": " ".join(args or [])}
        base = ["docker", "compose", "-p", self.engine["project"], "-f", self.engine["file"]]
        return subprocess.run([*base, *action], check=True, env=env, stdout=subprocess.PIPE, text=True).stdout

    def _answers(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url.removesuffix("/v1") + "/health", timeout=2) as response:
                return response.status == 200
        except urllib.error.HTTPError:
            return False
        except OSError:
            return False

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.engine.get("ready_timeout_s", 600)
        while time.monotonic() < deadline:
            if self._process is not None and self._process.poll() is not None:
                raise ServerError(f"the server exited with code {self._process.returncode}\n{self._log_tail()}")
            if self.engine["launcher"] == "compose" and self._compose(
                "ps", "--all", "--status", "exited", "--quiet", self.engine["service"]
            ).strip():
                self.stop()
                raise ServerError(f"the container exited\n{self._log_tail()}")
            if self._answers():
                return
            time.sleep(2.0 if self.engine["launcher"] == "compose" else 0.2)
        self.stop()
        raise ServerError(f"the server was not ready in time\n{self._log_tail()}")

    def _log_tail(self) -> str:
        logs = sorted(self.log_dir.glob("server-*.log"))
        return logs[-1].read_text(errors="replace")[-3000:] if logs else ""
