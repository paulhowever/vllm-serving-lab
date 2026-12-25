"""Download the tokenizer files of the pinned model revision and check their sums."""

from __future__ import annotations

import hashlib
import urllib.request

from vlab.prompts import TOKENIZER_DIR

REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
URL = f"https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/{REVISION}/"
SHA256 = {
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
}


def main() -> None:
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    for name, want in SHA256.items():
        path = TOKENIZER_DIR / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == want:
            continue
        with urllib.request.urlopen(URL + name, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != want:
            raise SystemExit(f"{name}: the sum differs from the pinned one, the file is not saved")
        path.write_bytes(data)
    print(f"tokenizer is ready in {TOKENIZER_DIR}")


if __name__ == "__main__":
    main()
