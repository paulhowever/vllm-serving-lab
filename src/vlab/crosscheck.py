"""The same requests at the same rate through this client and through `vllm bench serve`.

Both count TPOT the same way. `vllm bench serve` starts its TTFT clock at the send, so it is compared
with `ttft_from_send_s`. Each tool draws its own Poisson arrivals, so the two runs agree in
distribution, not request by request.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from vlab import stop
from vlab.load import open_loop
from vlab.metrics import Limits, summarize
from vlab.schedule import poisson_offsets


def one_message(request: dict) -> str:
    """`vllm bench serve` sends one user message, so both tools get the chat flattened into it."""
    return "\n".join(m["content"] for m in request["body"]["messages"])


def bench_command(plan: dict, base_url: str, folder: str, rate: float, count: int, output_tokens: int) -> list[str]:
    return [
        *(os.path.expandvars(part) for part in plan["engine"]["bench"]),
        "bench", "serve", "--backend", "openai-chat", "--base-url", base_url.removesuffix("/v1"),
        "--endpoint", "/v1/chat/completions", "--model", plan["model"],
        "--dataset-name", "custom", "--dataset-path", f"{folder}/prompts.jsonl",
        "--custom-output-len", str(output_tokens), "--skip-chat-template", "--disable-shuffle",
        "--num-prompts", str(count), "--request-rate", f"{rate:.4f}", "--seed", str(plan["seed"]),
        "--ignore-eos", "--temperature", "0", "--percentile-metrics", "ttft,tpot,e2el",
        "--metric-percentiles", "50,95", "--save-result", "--result-dir", folder,
        "--result-filename", "bench.json", "--disable-tqdm",
    ]


def compare(plan: dict, base_url: str, requests: list[dict], rate: float, folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    texts = [one_message(r) for r in requests]
    (folder / "prompts.jsonl").write_text(
        "".join(json.dumps({"prompt": text}, ensure_ascii=False) + "\n" for text in texts)
    )
    output_tokens = requests[0]["body"]["max_tokens"]
    inside = plan["engine"].get("bench_dir", str(folder.resolve()))
    command = bench_command(plan, base_url, inside, rate, len(requests), output_tokens)
    done = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    (folder / "bench.log").write_text(done.stdout + done.stderr)
    if done.returncode:
        return {"failed": f"vllm bench serve ended with code {done.returncode}, see bench/bench.log"}
    theirs = json.loads((folder / "bench.json").read_text())

    own = [
        {**r, "body": {**r["body"], "messages": [{"role": "user", "content": text}]}}
        for r, text in zip(requests, texts, strict=True)
    ]
    offsets: list[float] = []
    shift = 0
    while len(offsets) < len(own):  # a seed that gives at least as many arrivals as requests
        offsets = poisson_offsets(rate, len(own) / rate * 1.5, plan["seed"] + shift)
        shift += 1
    result = stop.run(open_loop(base_url, own, offsets[: len(own)], timeout_s=plan["point"]["timeout_s"]))
    ours = summarize(result.records, Limits(**plan["limits"]))
    pairs = {
        "TTFT от отправки, мс": ("ttft_from_send_s", "ttft"), "TPOT, мс": ("tpot_s", "tpot"),
    }
    return {
        "rate_per_s": rate, "requests": len(own),
        "completed": {"vlab": ours["ok"], "bench": theirs["completed"]},
        "metrics": {
            name: {
                f"p{q}": {"vlab": ours[key][f"p{q}"] * 1000, "bench": theirs[f"p{q}_{other}_ms"]} for q in (50, 95)
            }
            for name, (key, other) in pairs.items()
        },
    }
