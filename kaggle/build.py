"""Pack the project into one script for Kaggle and a notebook for Colab. Nothing is sent anywhere."""

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["pyproject.toml", "uv.lock", "src/vlab/*.py", "plans/t4.yaml", "contract/sample.requests.jsonl"]

# The notebook runs the same script as Kaggle, in the background: its cells only start it, show its log
# and pack what is ready. Colab deletes the machine with its files, so the results are packed at any moment.
WRITE = """import os
from pathlib import Path

BASE = Path(os.environ.get("VLAB_BASE", "/content/vlab"))
BASE.mkdir(parents=True, exist_ok=True)
SCRIPT = {script!r}
(BASE / "vllm-serving-lab-t4.py").write_text(SCRIPT)
print("written:", len(SCRIPT), "characters")
"""
START = """import subprocess
import sys

if "process" in globals() and process.poll() is None:
    print("already running, process", process.pid)
else:
    # MPLBACKEND and PYTHONPATH belong to the Colab kernel, the project has its own environment.
    env = {k: v for k, v in os.environ.items() if k not in ("MPLBACKEND", "PYTHONPATH")}
    env |= {"VLAB_WORK": str(BASE / "work"), "VLAB_OUT": str(BASE / "out")}
    (BASE / "out").mkdir(exist_ok=True)
    log = open(BASE / "run.log", "wb")
    command = [sys.executable, "-u", str(BASE / "vllm-serving-lab-t4.py")]
    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print("started, process", process.pid)
"""
FOLLOW = """import time

with open(BASE / "run.log", errors="replace") as shown:
    while True:
        ended = process.poll() is not None  # asked before reading, so that the last lines are not lost
        print(shown.read(), end="", flush=True)
        if ended:
            break
        time.sleep(1)
print("exit code", process.returncode)
"""
PACK = """import shutil

archive = shutil.make_archive(str(BASE / "nvidia-t4-partial"), "zip", BASE / "out", "nvidia-t4")
print(archive, os.path.getsize(archive), "bytes")
try:
    from google.colab import files
except ImportError:
    print("not on Colab: nothing to download")
else:
    files.download(archive)
"""


def notebook(script: str) -> dict:
    sources = [WRITE.format(script=script), START, FOLLOW, PACK]
    return {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {
            "accelerator": "GPU", "colab": {"name": "vllm-serving-lab-t4.ipynb", "gpuType": "T4", "provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
        },
        "cells": [
            {
                "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": source.splitlines(keepends=True),
            }
            for source in sources
        ],
    }


def payload() -> str:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for pattern in FILES:
            for path in sorted(ROOT.glob(pattern)):
                info = zipfile.ZipInfo(str(path.relative_to(ROOT)))  # a fixed date: the same files, the same bytes
                archive.writestr(info, path.read_bytes(), zipfile.ZIP_DEFLATED)
    return base64.b64encode(buffer.getvalue()).decode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default="KAGGLE_USER", help="Kaggle user name for the kernel id")
    parser.add_argument("--out", type=Path, default=ROOT / "kaggle" / "build")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    template = (ROOT / "kaggle" / "run_kaggle.py").read_text()
    script = template.replace('PAYLOAD = ""', f'PAYLOAD = "{payload()}"', 1)
    (args.out / "vllm-serving-lab-t4.py").write_text(script)
    (args.out / "vllm-serving-lab-t4.ipynb").write_text(json.dumps(notebook(script), indent=1) + "\n")
    metadata = {
        "id": f"{args.user}/vllm-serving-lab-t4", "title": "vllm-serving-lab-t4",
        "code_file": "vllm-serving-lab-t4.py", "language": "python", "kernel_type": "script",
        "is_private": "true", "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }
    (args.out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"{args.out}: {len(script) / 2**20:.1f} MB, nothing sent")


if __name__ == "__main__":
    main()
