"""Exercise the chart on a throwaway kind cluster with the SSE stub in place of vLLM.

Checked for real: startup and readiness probes, an answer in flight during a stop, a failed upgrade and
`helm rollback`. Not checked: anything about a GPU. The cluster is called vllm-lab, has its own kubeconfig
file and is deleted at the end, also after a failure. Other clusters are not touched.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLUSTER = "vllm-lab"
NODE = "kindest/node:v1.34.11@sha256:44e222ee2132dab25ff87301682f89eb82c7880ea3a1bf543bfe9708fd08d67d"
LOG = ROOT / "results" / "kind" / "kind-check.log"
STREAM = """
import json, time, urllib.request
body = json.dumps({"messages": [{"role": "user", "content": "x"}], "max_tokens": 150}).encode()
request = urllib.request.Request("http://lab:8000/v1/chat/completions", body, {"Content-Type": "application/json"})
start, events, done = time.time(), 0, False
with urllib.request.urlopen(request, timeout=60) as response:
    for line in response:
        if b"content" in line:
            events += 1
            if events == 1:
                print("first token", flush=True)
        done = done or b"[DONE]" in line
print(json.dumps({"events": events, "done": done, "seconds": round(time.time() - start, 1)}), flush=True)
"""


class Check:
    def __init__(self, env: dict) -> None:
        self.env = env
        self.lines: list[str] = []

    def say(self, text: str) -> None:
        line = f"{datetime.now(UTC).strftime('%H:%M:%SZ')} {text}"
        print(line, flush=True)
        self.lines.append(line)

    def run(self, *command: str, ok: bool = True, quiet: bool = False) -> str:
        if not quiet:
            self.say("$ " + " ".join(c if len(c) < 80 and "\n" not in c else "…" for c in command))
        done = subprocess.run(command, capture_output=True, text=True, env=self.env, cwd=ROOT)
        if ok and done.returncode:
            raise RuntimeError(f"{command[0]} {command[1]} failed: {done.stderr[-1500:]}")
        if not ok and not done.returncode:
            raise RuntimeError(f"{' '.join(command[:3])} was expected to fail")
        return done.stdout.strip() or done.stderr.strip()

    def expect(self, name: str, passed: bool, seen: object) -> None:
        self.say(f"{'PASS' if passed else 'FAIL'} {name}: {seen}")
        if not passed:
            raise RuntimeError(f"check failed: {name}")

    def ready_pods(self) -> int:
        found = self.run("kubectl", "get", "deployment", "lab", "-o", "jsonpath={.status.readyReplicas}", quiet=True)
        return int(found or 0)

    def pod(self) -> dict:
        """The one pod that is not being deleted."""
        pods = json.loads(self.run("kubectl", "get", "pods", "-l", "app.kubernetes.io/instance=lab", "-o", "json",
                                   quiet=True))["items"]
        return next(p for p in pods if "deletionTimestamp" not in p["metadata"])


def moment(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def scenario(c: Check) -> None:
    c.run("docker", "build", "-q", "-f", "docker/mock.Dockerfile", "-t", "vlab-mock:1", ".")
    c.run("kind", "create", "cluster", "--name", CLUSTER, "--image", NODE, "--wait", "120s")
    c.run("kind", "load", "docker-image", "vlab-mock:1", "--name", CLUSTER)

    values = ("-f", "chart/values-kind.yaml")
    c.run("helm", "install", "lab", "chart/vllm", *values, "--wait", "--timeout", "120s")
    status = c.pod()["status"]
    ready = next(x for x in status["conditions"] if x["type"] == "Ready")
    started = status["containerStatuses"][0]["state"]["running"]["startedAt"]
    waited = moment(ready["lastTransitionTime"]) - moment(started)
    c.expect("startup probe held the pod back while /health said 503 for 6 s", waited >= 5, f"{waited:.0f} s to Ready")
    c.expect("no restart during the start", status["containerStatuses"][0]["restartCount"] == 0, "0 restarts")

    c.run("kubectl", "run", "caller", "--image=vlab-mock:1", "--image-pull-policy=Never", "--restart=Never",
          "--command", "--", "python", "-c", STREAM)
    c.run("kubectl", "wait", "--for=condition=Ready", "pod/caller", "--timeout=60s")
    for _ in range(60):
        if "first token" in c.run("kubectl", "logs", "caller", quiet=True):
            break
        time.sleep(0.2)
    else:
        raise RuntimeError("the caller got no first token")
    old = c.pod()["metadata"]["name"]
    c.run("helm", "upgrade", "lab", "chart/vllm", *values, "--set", "resources.requests.cpu=60m", "--wait",
          "--timeout", "120s")
    new = c.pod()["metadata"]["name"]
    c.expect("the upgrade replaced the pod while an answer was being streamed", old != new, f"{old} -> {new}")
    c.run("kubectl", "wait", "--for=jsonpath={.status.phase}=Succeeded", "pod/caller", "--timeout=60s")
    answer = json.loads(c.run("kubectl", "logs", "caller", quiet=True).splitlines()[-1])
    finished = answer["done"] and answer["events"] == 150
    c.expect("the answer in flight was finished by the stopping pod", finished, answer)

    # As on one GPU: the old pod leaves before the new one starts, so a bad upgrade stops the service.
    c.run("helm", "upgrade", "lab", "chart/vllm", *values, "--set", "image.tag=missing", "--wait", "--timeout", "20s",
          ok=False)
    down = c.ready_pods()
    c.expect("a broken upgrade failed and, as with one card, nobody serves", down == 0, f"{down} ready")
    began = time.time()
    c.run("helm", "rollback", "lab", "--wait", "--timeout", "120s")
    c.run("kubectl", "rollout", "status", "deployment/lab", "--timeout=60s")
    while not c.ready_pods() and time.time() - began < 60:
        time.sleep(0.5)
    took = time.time() - began
    history = json.loads(c.run("helm", "history", "lab", "-o", "json", quiet=True))
    c.say("history: " + "; ".join(f"{h['revision']} {h['status']}: {h['description']}" for h in history))
    image = c.pod()["spec"]["containers"][0]["image"]
    c.expect("rollback brought the working image back", c.ready_pods() == 1 and image == "vlab-mock:1",
             f"{image}, revision {history[-1]['revision']}, ready again after {took:.0f} s")
    c.run("helm", "uninstall", "lab", "--wait")


def main() -> None:
    existing = subprocess.run(["kind", "get", "clusters"], capture_output=True, text=True).stdout.split()
    if CLUSTER in existing:
        sys.exit(f"a cluster named {CLUSTER} already exists; this script deletes only what it created")
    with tempfile.TemporaryDirectory() as folder:
        check = Check({**os.environ, "KUBECONFIG": str(Path(folder) / "kubeconfig")})
        result = "PASS"
        try:
            scenario(check)
        except (RuntimeError, StopIteration, KeyError, ValueError) as error:
            result = f"FAIL: {error}"
        finally:
            check.run("kind", "delete", "cluster", "--name", CLUSTER)
            check.say(f"cluster deleted, result: {result}")
            LOG.parent.mkdir(parents=True, exist_ok=True)
            LOG.write_text("\n".join(check.lines) + "\n")
    sys.exit(0 if result == "PASS" else 1)


if __name__ == "__main__":
    main()
