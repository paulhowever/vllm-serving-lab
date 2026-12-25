"""Pack the project into one Kaggle script. Nothing is sent anywhere."""

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["pyproject.toml", "uv.lock", "src/vlab/*.py", "plans/t4.yaml", "contract/sample.requests.jsonl"]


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
