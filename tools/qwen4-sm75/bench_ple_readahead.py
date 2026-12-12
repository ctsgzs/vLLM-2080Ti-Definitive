#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare external NF4 page hints with direct 16K Qwen4 requests on the same host."""

import argparse
import base64
import itertools
import json
import mmap
import random
import statistics
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# Qwen4ExpNGramEmbedding._make_vocab_layout and _make_layer_multipliers for
# Qwen4-35B-A3B (dense PLE layer 0, vocab 248320, seed 1234, 8 heads/order).
SIZES = (
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
)
OFFSETS = tuple(itertools.accumulate(SIZES, initial=0))
MULTIPLIERS = (23703573157769, 20109073645365, 8052911324071)
EOS = 248044
HEADER = struct.Struct("<16sQIIIQ20s")
ROW_BYTES = 72
TARGET = 16384


def prefetch(table, tokens):
    """Submit each page once, in prompt order, including rows crossing a page."""
    prev = prev2 = EOS
    pages, bigrams, trigrams = set(), set(), set()
    for cur in tokens:
        pair = (cur * MULTIPLIERS[0]) ^ (prev * MULTIPLIERS[1])
        triple = pair ^ (prev2 * MULTIPLIERS[2])
        for mixed, heads, seen in ((pair, range(8), bigrams), (triple, range(8, 16), trigrams)):
            if mixed in seen:
                continue
            seen.add(mixed)
            for h in heads:
                offset = HEADER.size + (OFFSETS[h] + mixed % SIZES[h]) * ROW_BYTES
                first = offset // mmap.PAGESIZE
                last = (offset + ROW_BYTES - 1) // mmap.PAGESIZE
                for page in range(first, last + 1):
                    if page not in pages:
                        pages.add(page)
                        start = page * mmap.PAGESIZE
                        table.madvise(mmap.MADV_WILLNEED, start, min(mmap.PAGESIZE, len(table) - start))
        prev2, prev = (EOS, EOS) if cur == EOS else (prev, cur)
    return len(pages), time.perf_counter()


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=None)


def message(model, text):
    return dict(model=model, messages=[dict(role="user", content=text)],
                chat_template_kwargs={"enable_thinking": False})


def tokenize(url, payload):
    with post(url + "/tokenize", payload) as response:
        return json.load(response)["tokens"]


def make_prompt(url, model, seed):
    rng = random.Random(seed)
    routes = ("events", "lookup", "notifications", "messages", "query", "products", "batches", "exports")

    def row(i):
        req = base64.urlsafe_b64encode(rng.randbytes(18)).decode()
        return (f"2026-12-11T16:{(i // 60) % 60:02d}:{i % 60:02d}Z INFO request={req} "
                f"worker=api-{rng.randrange(48):02d} route=/v1/{rng.choice(routes)} "
                f"status=200 duration_ms={rng.randrange(1000)} size={rng.randrange(90000)}\n")

    row(0)  # The original fixture drew its repeated-line control first.
    logs = "".join(row(i) for i in range(400))
    ids = tokenize(url, dict(model=model, prompt=logs, add_special_tokens=False))
    # Fit the complete serialized chat, including the server's template.
    keep = TARGET
    tried = set()
    while 0 < keep <= len(ids) and keep not in tried:
        tried.add(keep)
        with post(url + "/detokenize", dict(model=model, tokens=ids[:keep])) as response:
            text = json.load(response)["prompt"] + "\nEnd of logs. Reply only OK."
        payload = message(model, text)
        tokens = tokenize(url, payload)
        if len(tokens) == TARGET:
            return payload, tokens
        keep += TARGET - len(tokens)
    raise ValueError("Cannot fit the 16K fixture using this tokenizer and chat template")


def stream(url, payload, salt):
    first = finish = usage = None
    text = []
    data = dict(payload, stream=True, stream_options={"include_usage": True},
                max_tokens=8, temperature=0.0, cache_salt=salt)
    with post(url + "/v1/chat/completions", data) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            event = json.loads(raw)
            if event.get("error"):
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                if first is None and any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
                    first = time.perf_counter()
                text.append(delta.get("content") or "")
        else:
            raise RuntimeError("Incomplete stream")
    if first is None or not usage or finish != "stop" or "".join(text).strip() != "OK":
        raise RuntimeError((finish, usage, text))
    return first, usage


def run(args, table):
    url = args.base_url.rstrip("/")
    tag = f"ple-{time.time_ns()}"
    stream(url, message(args.model, "Reply only OK."), tag)
    samples = {(phase, hint): [] for phase in ("first", "replay") for hint in (False, True)}
    with ThreadPoolExecutor(max_workers=1) as pool:
        for seed, arm in enumerate("ABBABAAB", args.seed):
            payload, ids = make_prompt(url, args.model, seed)
            for index, hint in enumerate((arm == "B", arm == "A", arm == "B")):
                phase = "first" if index == 0 else "replay"
                row = dict(seed=seed, phase=phase, hint=hint)
                start = time.perf_counter()
                if hint:
                    actual = tokenize(url, payload)
                    if actual != ids:
                        raise RuntimeError("Chat tokenization changed between calls")
                    future = pool.submit(prefetch, table, actual)
                first, usage = stream(url, payload, f"{tag}-{seed}-{index}")
                if hint:
                    pages, end = future.result()
                    row.update(pages=pages, hint_done_s=end - start)
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                if usage.get("prompt_tokens") != TARGET or cached != 0:
                    raise RuntimeError(f"Expected {TARGET} input and explicit zero prefix hits: {usage}")
                samples[phase, hint].append(first - start)
                print(json.dumps(dict(row, ttft_s=first - start, usage=usage)), flush=True)
    for (phase, hint), times in samples.items():
        ttft = statistics.median(times)
        print(f"{phase} hint={hint} n={len(times)} median_ttft={ttft:.4f}s "
              f"input_tok_s={TARGET / ttft:.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", required=True, help="Same NF4-g32 file used by the local workers")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen4-35b")
    parser.add_argument("--seed", type=int, default=400, help="First document seed, change for fresh inputs")
    args = parser.parse_args()
    with open(args.table, "rb") as fp, mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as table:
        magic, rows, dim, group, width, _, _ = HEADER.unpack_from(table)
        if (magic != b"PLE_NF4G32_V1\0\0\0" or (dim, group, width) != (128, 32, ROW_BYTES)
                or rows < OFFSETS[-1] or len(table) != HEADER.size + rows * width):
            parser.error("Expected a Qwen4-35B-A3B NF4-g32 table")
        table.madvise(mmap.MADV_RANDOM)
        run(args, table)


if __name__ == "__main__":
    main()
