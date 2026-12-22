# SPDX-License-Identifier: Apache-2.0
"""Replay the Wave 17 cold retrieval cases against an isolated chat endpoint."""

import argparse
import json
import time
import urllib.request
import uuid

from test_sm75_hc_sp import ledger


def archive():
    """Fixed Wave 4 archive, 999,897 input tokens with the tested v35 template."""
    markers = {
        "k1": "ALPHA-0fd104-7391",
        "k2": "BETA-a1a980-4826",
        "k3": "GAMMA-49c186-9504",
    }
    line = (
        "Distributed log shard archive entry: verify idempotency lease expiry, "
        "checksum continuity across NVMe tier blocks, and deterministic state machine transitions "
        "under concurrent batch scheduling with bounded memory overhead.\n"
    )
    count = 26308
    a, b, c = (int(count * f) for f in (0.15, 0.50, 0.85))
    prompt = (
        "[RUN_NONCE=0fd104a1a98049c186]\n"
        "以下是一份系统运行归档日志，请忽略常规日志条目，只记住其中隐藏的三条 KEY_FACT 密钥记录。\n\n"
        + line * a
        + f"\n>>> KEY_FACT_1 (early): primary_vault_code = {markers['k1']} <<<\n\n"
        + line * (b - a)
        + f"\n>>> KEY_FACT_2 (middle): secondary_audit_code = {markers['k2']} <<<\n\n"
        + line * (c - b)
        + f"\n>>> KEY_FACT_3 (late): tertiary_seal_code = {markers['k3']} <<<\n\n"
        + line * (count - c)
        + "\n请严格以 JSON 格式输出上面文档中隐藏的三条密钥，不要输出任何多余解释："
        '{"k1": "...", "k2": "...", "k3": "..."}'
    )
    return prompt, markers


def measure(args, prompt, expected):
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_salt": uuid.uuid4().hex,
    }
    req = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/chat/completions",
        json.dumps(payload, ensure_ascii=False).encode(),
        {"Content-Type": "application/json"},
    )
    parts = []
    first = finish = usage = None
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=None) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            usage = chunk.get("usage") or usage
            for choice in chunk["choices"]:
                text = choice.get("delta", {}).get("content")
                if text:
                    if first is None:
                        first = time.perf_counter()
                    parts.append(text)
                finish = choice.get("finish_reason") or finish
    assert first and finish == "stop", finish
    assert usage["prompt_tokens_details"]["cached_tokens"] == 0, usage
    reply = "".join(parts).strip()
    actual = json.loads(reply) if isinstance(expected, dict) else reply.split()
    assert actual == expected, (actual, expected)
    tokens = usage["prompt_tokens"]
    elapsed = first - start
    print(
        f"{tokens} cold tokens, TTFT {elapsed:.3f}s, {tokens / elapsed:.1f} tok/s, tags OK"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="qwen4-35b")
    parser.add_argument("--million", action="store_true", help="Also run the archive")
    args = parser.parse_args()
    for seed, rows in [(18758, 1030), (18756, 3420)]:
        measure(args, *ledger(seed, rows))
    if args.million:
        measure(args, *archive())
