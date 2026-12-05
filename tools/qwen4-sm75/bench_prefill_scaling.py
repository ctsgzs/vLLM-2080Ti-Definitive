#!/usr/bin/env python3
"""Prefill scaling benchmark (4K..64K) for Qwen4-35B-A3B on dual RTX 2080 Ti (SM75)."""
import argparse
import json
import time
import urllib.request


def run_point(base_url: str, model: str, target_tokens: int) -> dict:
    # Deterministic unique nonce per context length to guarantee cold prefill (cached_tokens == 0)
    nonce = f"PREFILL-{target_tokens}-{int(time.time())}"
    unit = (
        f"[{nonce}] telemetry host=node-01 iface=eth0.vlan10 "
        "src=10.0.10.21:44312 dst=10.0.20.8:443 proto=TCP rtt_ms=14 rx=12840 tx=8420 status=OK\n"
    )
    # ~42 tokens per line -> estimate count conservatively
    n_lines = max(20, int(target_tokens / 42))
    prompt = f"Benchmark context ({nonce}).\n" + "".join(
        f"line={i:05d} " + unit for i in range(n_lines)
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": "Reply with ONLY the word OK."},
        ],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    usage = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices and (choices[0].get("delta") or {}).get("content"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    if ttft is None:
        ttft = total
    pt = usage.get("prompt_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    tps = pt / ttft if ttft > 0 else 0.0
    return {
        "target": target_tokens,
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "ttft_s": round(ttft, 3),
        "prefill_tok_s": round(tps, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Qwen4 prefill scaling.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="OpenAI-compatible base URL")
    parser.add_argument("--model", default="qwen4-35b", help="Served model name")
    parser.add_argument(
        "--lengths",
        default="4096,8192,16384,32768,65536",
        help="Comma-separated target prompt token counts",
    )
    args = parser.parse_args()

    print(f"{'Target':>8s} | {'PromptTok':>10s} | {'Cached':>8s} | {'TTFT (s)':>9s} | {'Prefill tok/s':>13s}")
    print("-" * 60)
    for raw in args.lengths.split(","):
        target = int(raw.strip())
        res = run_point(args.base_url, args.model, target)
        print(
            f"{res['target']:8d} | {res['prompt_tokens']:10d} | {res['cached_tokens']:8d} | "
            f"{res['ttft_s']:9.3f} | {res['prefill_tok_s']:13.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
