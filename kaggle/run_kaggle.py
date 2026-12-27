"""One Kaggle script: unpack the project, install the pinned vLLM, run plans/t4.yaml, save the results.

`make kaggle-bundle` puts the project into PAYLOAD and writes kaggle/build/. This template has no payload
and refuses to run by itself.
"""

import base64
import io
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

PAYLOAD = ""

WORK = Path(os.environ.get("VLAB_WORK", "/tmp/vlab"))
OUT = Path(os.environ.get("VLAB_OUT", "/kaggle/working"))

STARTED = time.monotonic()
# Everything together stays inside what is left of 4.5 hours of the card after three failed starts:
# installing, measuring, the report and the archive. SESSION_S is also the --timeout of the push.
SESSION_S = 15500
INSTALL_S = 1800  # one installation step
PAUSE_S = 20  # before a step is tried again
HARD_STOP_S = 14800  # from the start of this script: the measurement is cut here
GRACE_S = 90  # to stop the server and write what is left
REPORT_S = 300

# vLLM 0.35.0 is built for CUDA 13 and needs driver R580 or newer. 0.32.0 is the last release with
# CUDA 12.9 binaries (docs/getting_started/installation/gpu.cuda.inc.md of the 0.35.0 tag).
# The new one is taken from PyPI, where vLLM and PyTorch are the CUDA 13.0 builds too: the cu130 index
# of PyTorch stops at torchaudio 2.11.0, and vLLM 0.35.0 needs 2.11.1.
NEW = {"vllm": "0.35.0", "backend": None, "min_driver": 580}
OLD = {"vllm": "0.32.0", "backend": "cu129", "min_driver": 525}
BENCH = "[bench]"  # without this extra `vllm bench serve` stops: it reads its requests with pandas


SMI_PLACES = ["/opt/bin", "/usr/bin", "/usr/local/nvidia/bin", "/usr/lib/wsl/lib"]  # besides PATH
HOSTS = [
    "https://pypi.org/simple/", "https://files.pythonhosted.org/", "https://wheels.vllm.ai/",
    "https://download.pytorch.org/whl/", "https://huggingface.co/",
]


def choose_build(nvidia_smi: str) -> dict:
    match = re.search(r"Driver Version:\s*(\d+)", nvidia_smi)
    if not match:
        raise SystemExit("nvidia-smi shows no driver: turn on the T4 accelerator")
    driver = int(match[1])
    for build in (NEW, OLD):
        if driver >= build["min_driver"]:
            return build
    raise SystemExit(f"driver {driver} is too old for both vLLM builds")


def packages(build: dict, extra: str = "") -> list[str]:
    """What `uv pip` is asked for."""
    wanted = [f"vllm{extra}=={build['vllm']}"]
    if build["backend"]:
        index = f"https://wheels.vllm.ai/{build['vllm']}/{build['backend']}"
        wanted += ["--extra-index-url", index, f"--torch-backend={build['backend']}"]
    return wanted


def check_packages(uv: list[str]) -> None:
    """Both builds can be put together for the machine with the card. Only descriptions are downloaded."""
    for build in (NEW, OLD):
        name, *options = packages(build, BENCH)
        target = ["--python-version", "3.12", "--python-platform", "x86_64-manylinux_2_28"]
        subprocess.run([*uv, "pip", "compile", "--quiet", "-", *target, *options],
                       input=name, text=True, check=True, stdout=subprocess.DEVNULL)
        print(f"can be installed: {name}", flush=True)


def run(*command: str, timeout: float | None = None, **env: str) -> None:
    print("+", " ".join(command), flush=True)
    limit = timeout or INSTALL_S
    process = subprocess.Popen(command, env={**os.environ, **env})
    try:
        code = process.wait(limit)
    except subprocess.TimeoutExpired:
        process.terminate()  # the runner stops its server on this signal
        try:
            process.wait(GRACE_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    if code:
        raise subprocess.CalledProcessError(code, command)


def install(*command: str, attempts: int = 4) -> None:
    """A step that downloads: one lost connection must not end the session."""
    for attempt in range(1, attempts + 1):
        try:
            # Few connections at once and patient ones.
            return run(*command, UV_CONCURRENT_DOWNLOADS="8", UV_HTTP_TIMEOUT="120", UV_HTTP_RETRIES="8")
        except subprocess.CalledProcessError:
            if attempt == attempts:
                raise
            print(f"attempt {attempt} failed, again in {PAUSE_S} s", flush=True)
            time.sleep(PAUSE_S)


def install_vllm(uv: list[str], python: str, build: dict) -> None:
    install(*uv, "pip", "install", "--quiet", "--python", python, *packages(build, BENCH))


def card() -> str:
    """What nvidia-smi says, or nothing. It does not stop the session: the network is still to be checked."""
    print("/dev/nvidia*:", ", ".join(sorted(map(str, Path("/dev").glob("nvidia*")))) or "none", flush=True)
    program = shutil.which("nvidia-smi", path=os.pathsep.join([os.environ.get("PATH", ""), *SMI_PLACES]))
    if not program:
        print("nvidia-smi: not found", flush=True)
        return ""
    os.environ["PATH"] = os.pathsep.join([os.environ.get("PATH", ""), str(Path(program).parent)])  # for the report
    done = subprocess.run([program], capture_output=True, text=True)
    return done.stdout + done.stderr


def check_network(urls: list[str], attempts: int = 3) -> None:
    """Every host of the installation answers, or the session ends here instead of using up the card."""
    for url in urls:
        for attempt in range(attempts):
            try:
                urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=15).close()
            except urllib.error.HTTPError:
                pass  # any answer will do
            except OSError as error:
                print(f"no answer from {url}: {error}", flush=True)
                if attempt == attempts - 1:
                    raise SystemExit(f"no network: {url} does not answer") from error
                time.sleep(PAUSE_S)
                continue
            print(f"reachable: {url}", flush=True)
            break


def finish(out: Path, python: str, *arguments: str, stop_after_s: float = HARD_STOP_S, **env: str) -> None:
    """Measure, then pack whatever was saved, also after a failure: the hour of the card is already spent."""
    failed = []
    steps = (
        (["vlab.runner", *arguments, "--out", str(out)], max(1.0, stop_after_s)),
        (["vlab.report", str(out)], REPORT_S),
    )
    for step, limit in steps:
        try:
            run(python, "-m", *step, timeout=limit, **env)
        except subprocess.TimeoutExpired:
            failed.append(f"{step[0]} was stopped at the time limit")
        except subprocess.CalledProcessError as error:
            failed.append(f"{step[0]} ended with code {error.returncode}")
    shutil.make_archive(str(out), "zip", out)
    print(f"results: {out}.zip", flush=True)
    if failed:
        raise SystemExit("; ".join(failed))


def main() -> None:
    if not PAYLOAD:
        raise SystemExit("no project inside: build the script with `make kaggle-bundle`")
    lab = WORK / "lab"
    lab.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(lab)
    os.chdir(lab)

    dry = os.environ.get("VLAB_DRY_RUN") == "1"
    if not dry:
        smi = card()  # first of all: even a session that fails later shows its card
        print(smi, flush=True)
        check_network(HOSTS)
        build = choose_build(smi)  # after the network, so that one failed start tells about both
    uv = [shutil.which("uv") or ""]
    if not uv[0]:
        install(sys.executable, "-m", "pip", "install", "--quiet", "uv==0.12.17")
        uv = [sys.executable, "-m", "uv"]
    install(*uv, "sync", "--quiet", "--frozen", "--no-dev", "--python", "3.12")
    python = str(lab / ".venv/bin/python")
    install(python, "-m", "vlab.fetch_tokenizer")
    out = OUT / ("dry-run" if dry else "nvidia-t4")

    if dry:
        check_packages(uv)
        finish(out, python, "plans/t4.yaml", "--dry-run")
    else:
        venv = WORK / "vllm"
        run(*uv, "venv", "--quiet", "--python", "3.12", str(venv))
        install_vllm(uv, str(venv / "bin/python"), build)
        out.mkdir(parents=True, exist_ok=True)
        freeze = subprocess.run(
            [*uv, "pip", "freeze", "--python", str(venv / "bin/python")], capture_output=True, text=True, check=True
        )
        (out / "vllm-packages.txt").write_text(freeze.stdout)
        # Kaggle gives two T4 cards, the plan is for one.
        env = {"VLAB_VLLM": str(venv / "bin/vllm"), "CUDA_VISIBLE_DEVICES": "0", "HF_HOME": str(WORK / "hf")}
        spent = time.monotonic() - STARTED
        finish(
            out, python, "plans/t4.yaml", "--engine", "kaggle", "--spent-s", f"{spent:.0f}",
            stop_after_s=HARD_STOP_S - spent, **env,
        )


if __name__ == "__main__":
    main()
