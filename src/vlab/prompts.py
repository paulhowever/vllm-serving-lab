"""Synthetic requests of an exact length in tokens. All clients and numbers in them are invented."""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path

import jinja2
from tokenizers import Tokenizer

TOKENIZER_DIR = Path(__file__).resolve().parents[2] / "data" / "tokenizer"
OUTPUT_TOKENS = 128
PAD = " да"  # one token wherever it is appended


@dataclass(frozen=True)
class SetSpec:
    input_tokens: int
    document_tokens: int  # size of the system message with the document
    shared: bool  # one document for the whole set or one per request


SETS = {
    "short": SetSpec(256, 150, shared=False),
    "long_unique": SetSpec(2048, 1900, shared=False),
    "long_shared": SetSpec(2048, 1900, shared=True),
}

EVENTS = (
    "продлил подписку", "добавил рабочие места", "сменил тариф", "попросил счёт", "перенёс встречу",
    "отключил модуль", "запросил скидку", "вернулся после паузы", "сменил ответственного", "оплатил год",
)
PLACES = ("Тула", "Омск", "Пермь", "Казань", "Самара", "Томск", "Курск", "Псков", "Рязань", "Уфа")


def _parsed(call: dict) -> dict:
    """Arguments travel as a JSON string, the chat template wants the object."""
    return {**call, "function": {**call["function"], "arguments": json.loads(call["function"]["arguments"])}}


class ChatTokenizer:
    """The model's tokenizer with its own chat template, without loading the model."""

    def __init__(self, tokenizer: Tokenizer, template: jinja2.Template) -> None:
        self._tokenizer = tokenizer
        self._template = template

    @classmethod
    def load(cls, directory: Path = TOKENIZER_DIR) -> ChatTokenizer:
        config = json.loads((directory / "tokenizer_config.json").read_text())
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda value, **_: json.dumps(value, ensure_ascii=False)  # as the server does
        return cls(Tokenizer.from_file(str(directory / "tokenizer.json")), env.from_string(config["chat_template"]))

    def encode_chat(self, messages: list[dict], tools: list[dict] | None = None) -> list[int]:
        messages = [{**m, "tool_calls": [_parsed(c) for c in m["tool_calls"]]} if m.get("tool_calls") else m
                    for m in messages]
        text = self._template.render(messages=messages, tools=tools, add_generation_prompt=True)
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def count_chat(self, messages: list[dict], tools: list[dict] | None = None) -> int:
        return len(self.encode_chat(messages, tools))

    def count_text(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)


def _document(rng: random.Random, tokens: int, tokenizer: ChatTokenizer) -> str:
    """Log of invented clients, a little shorter than `tokens`. The first word already differs."""
    lines: list[str] = []
    size = 0
    while True:
        line = (
            f"{rng.randrange(10**6, 10**7)}: клиент из города {rng.choice(PLACES)} {rng.choice(EVENTS)}, "
            f"мест {rng.randrange(2, 400)}, месяц {rng.randrange(1, 13)}.\n"
        )
        size += tokenizer.count_text(line)
        if size > tokens:
            return "".join(lines)
        lines.append(line)


def _pad(messages: list[dict], want: int, tokenizer: ChatTokenizer) -> list[dict]:
    """Bring the whole chat, template included, to exactly `want` tokens."""
    missing = want - tokenizer.count_chat(messages)
    if missing < 0:
        raise ValueError(f"prompt is {-missing} tokens longer than {want}")
    system, user = messages
    padded = [system, {**user, "content": user["content"] + PAD * missing}]
    if tokenizer.count_chat(padded) != want:
        raise ValueError("padding did not give the exact length")
    return padded


def build_set(name: str, count: int, seed: int, tokenizer: ChatTokenizer) -> list[dict]:
    spec = SETS[name]
    shared = _document(random.Random(f"{seed}:{name}:shared"), spec.document_tokens, tokenizer)
    requests = []
    for index in range(count):
        # Seeded by the index: a longer set starts with the shorter one.
        rng = random.Random(f"{seed}:{name}:{index}")
        document = shared if spec.shared else _document(rng, spec.document_tokens, tokenizer)
        question = f"Вопрос {rng.randrange(10**6, 10**7)}-{index}: перескажи журнал своими словами."
        messages = [{"role": "system", "content": document}, {"role": "user", "content": question}]
        requests.append(
            {
                "request_id": f"{name}-{seed}-{index:05d}",
                "load_type": {"long_shared": "shared_prefix", "long_unique": "unique_prefix"}.get(name, name),
                "body": {
                    "messages": _pad(messages, spec.input_tokens, tokenizer),
                    "max_tokens": OUTPUT_TOKENS,
                    "temperature": 0,
                    "ignore_eos": True,
                },
            }
        )
    return requests


def common_prefix_tokens(tokenizer: ChatTokenizer, requests: list[dict]) -> int:
    """Longest common start of any two requests: the most a prefix cache could reuse between them."""
    encoded = sorted(tokenizer.encode_chat(r["body"]["messages"]) for r in requests)
    longest = 0
    for a, b in itertools.pairwise(encoded):  # neighbours in sorted order share the most
        same = 0
        for x, y in zip(a, b, strict=False):
            if x != y:
                break
            same += 1
        longest = max(longest, same)
    return longest
