# SPDX-License-Identifier: Apache-2.0
"""Exercise full chunks, tails and DFlash2 verification on a running Wave 8 server."""

import argparse
import json
import random
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor


def ledger(seed, rows):
    """Use the same synthetic three-tag prompt as the 34k cold comparison."""
    rng = random.Random(seed)
    records = [
        (
            f"{seed} Run of heterogeneous data. Copy only the three exact tags from "
            "priority records in order, separated by spaces.\n"
        )
    ]
    tags = []
    for i in range(rows):
        records.append(
            f"{i} node={rng.randrange(5000)} latency={rng.randrange(1000)} "
            f"file={rng.getrandbits(64):016x} "
            f"mode={rng.choice(['append', 'read', 'truncate', 'create'])}\n"
        )
        if i in (12, rows // 2, rows - 17):
            tags.append(str(rng.getrandbits(32)))
            records.append(f"priority tag {tags[-1]}\n")
    records.append("Return only the three priority tags, separated by spaces.")
    return "".join(records), tags


def check(args, seed, rows):
    prompt, tags = ledger(seed, rows)
    data = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "cache_salt": uuid.uuid4().hex,
    }
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/chat/completions",
        json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=None) as response:
        result = json.load(response)
    choice = result["choices"][0]
    usage = result["usage"]
    assert choice["finish_reason"] == "stop", choice
    assert choice["message"]["content"].split() == tags, (tags, choice)
    assert usage["prompt_tokens_details"]["cached_tokens"] == 0, usage
    print(
        seed,
        usage["prompt_tokens"],
        usage["completion_tokens"],
        time.monotonic() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="Server root, without /v1")
    parser.add_argument("--model", default="qwen4-35b")
    args = parser.parse_args()
    check(args, 3030, 1030)
    check(args, 830, 90)
    with ThreadPoolExecutor(max_workers=2) as pool:
        long_request = pool.submit(check, args, 3031, 1030)
        short_request = pool.submit(check, args, 831, 187)
        long_request.result()
        short_request.result()
