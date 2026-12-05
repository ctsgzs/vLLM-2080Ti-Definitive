#!/usr/bin/env python3
"""Verify cross-restart NVMe SSD KV Cache persistence for Qwen4-35B-A3B on vLLM 0.34.0."""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request


def build_prompt() -> tuple[str, str]:
    nonce = f"RUN-{int(time.time())}"
    lines = [f"Telemetry Snapshot ({nonce}). Analyze carefully.\n"]
    for i in range(1, 311):
        vlan = (i * 7) % 40 + 10
        port = 10000 + ((i * 31) % 50000)
        ms = ((i * 13) % 97) + 1
        ip_last = ((i * 17) % 240) + 10
        lines.append(
            f"[2026-12-05T07:{i%60:02d}:{(i*7)%60:02d}Z] host=gw-core-0{(i%3)+1} "
            f"iface=eth{i%4}.vlan{vlan} src=10.10.{vlan}.{ip_last}:{port} "
            f"dst=10.20.{i%8}.{(i*3)%200+1}:443 proto=TCP rtt_ms={ms} rx_pkts={i*19} tx_pkts={i*11} action=ALLOW\n"
        )
        if i == 155:
            lines.append(
                f"[AUDIT-CHECKPOINT] EMERGENCY_RECOVERY_KEY={nonce}-SECRET-OPS-CODE-9472\n"
            )
    return "".join(lines), f"{nonce}-SECRET-OPS-CODE-9472"


def stream_chat(base_url: str, model: str, system_prompt: str, user_question: str, max_tokens: int = 32) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_question},
        ],
        "max_tokens": max_tokens,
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
    text_parts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=180) as resp:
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
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                if c:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    text_parts.append(c)
    total = time.perf_counter() - t0
    if ttft is None:
        ttft = total
    pt = usage.get("prompt_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return {
        "ttft_s": round(ttft, 3),
        "total_s": round(total, 3),
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": usage.get("completion_tokens", 0),
        "reply": "".join(text_parts).strip(),
    }


def wait_healthy(base_url: str, timeout_s: int = 240) -> float:
    health_url = f"{base_url.rstrip('/')}/health"
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(health_url, timeout=3) as r:
                if r.status == 200:
                    return round(time.perf_counter() - t0, 1)
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("Timeout waiting for vLLM /health after restart")


def count_cache_files(cache_dir: str) -> tuple[int, str]:
    bins = 0
    for _, _, files in os.walk(cache_dir):
        bins += sum(1 for f in files if f.endswith(".bin"))
    du = subprocess.check_output(["du", "-sh", cache_dir], text=True).strip()
    return bins, du


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify cross-restart SSD KV cache persistence.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen4-35b")
    parser.add_argument("--cache-dir", default="/mnt/docker/qwen4-kv-cache")
    parser.add_argument("--container", default="qwen4-35b-sm75")
    args = parser.parse_args()

    sys_prompt, expected_secret = build_prompt()
    print("1) Sending COLD ~32K request...", flush=True)
    cold = stream_chat(args.base_url, args.model, sys_prompt, "Reply with ONLY the word READY.", max_tokens=16)
    print("COLD_RESULT:", json.dumps(cold, ensure_ascii=False), flush=True)

    print("2) Waiting 5s for async SSD flush...", flush=True)
    time.sleep(5)
    bins, du = count_cache_files(args.cache_dir)
    print(f"DISK_STATE_PRE_RESTART: bin_files={bins} du={du}", flush=True)
    if bins == 0:
        print("ERROR: Expected .bin files on disk!", file=sys.stderr)
        sys.exit(2)

    print(f"3) Restarting container {args.container} (wiping GPU VRAM & CPU RAM)...", flush=True)
    subprocess.check_call(["docker", "restart", args.container], stdout=subprocess.DEVNULL)
    up_s = wait_healthy(args.base_url)
    print(f"CONTAINER_READY_AFTER_RESTART: {up_s}s", flush=True)

    print("4) Sending POST-RESTART WARM request with exact same prefix...", flush=True)
    warm = stream_chat(
        args.base_url,
        args.model,
        sys_prompt,
        "What is the exact EMERGENCY_RECOVERY_KEY value mentioned in the logs above? Reply with ONLY that exact string.",
        max_tokens=32,
    )
    print("WARM_RESULT:", json.dumps(warm, ensure_ascii=False), flush=True)

    assert cold["cached_tokens"] == 0, cold
    assert warm["cached_tokens"] > 25000, warm
    assert expected_secret in warm["reply"], (expected_secret, warm)
    print("PASS: SSD KV Cache cross-restart persistence verified!", flush=True)


if __name__ == "__main__":
    main()
