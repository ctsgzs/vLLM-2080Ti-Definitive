#!/usr/bin/env python3
"""Cold single-stream A/B using weicj's vLLM 2080 Ti profile_request helper."""

import argparse
import json
import math
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HELPER = Path(__file__).resolve().parents[1] / "profile_request.py"
FIELDS = ("ttft_s", "prefill_tok_s", "decode_tok_s")
CONTROLS = {
    "weight_revision", "draft_revision", "driver", "launch_settings",
    "gpu_power_limit_w", "ple_placement", "disk_kv", "prefix_cache",
}
GPU_FIELDS = (
    "uuid", "power.limit", "power.draw", "clocks.current.sm",
    "clocks.current.memory", "temperature.gpu",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def gpu_snapshot(gpu_ids):
    proc = subprocess.run(
        ["nvidia-smi", "-i", gpu_ids, "--query-gpu=" + ",".join(GPU_FIELDS),
         "--format=csv,noheader,nounits"],
        text=True, check=True, capture_output=True,
    )
    rows = [line.split(",") for line in proc.stdout.splitlines() if line.strip()]
    if len(rows) != 2 or any(len(row) != len(GPU_FIELDS) for row in rows):
        raise ValueError("expected nvidia-smi output for exactly two selected GPUs")
    result = [dict(zip(GPU_FIELDS, map(str.strip, row))) for row in rows]
    if len({gpu["uuid"] for gpu in result}) != 2:
        raise ValueError("GPU UUIDs are not distinct")
    return result


def checked_controls(path):
    controls = read_json(path)
    if not isinstance(controls, dict) or CONTROLS - controls.keys():
        raise ValueError("controls JSON is missing required fields: " + ", ".join(sorted(CONTROLS)))
    if controls["prefix_cache"] is not False or controls["disk_kv"] is not False:
        raise ValueError("cold comparison requires prefix_cache=false and disk_kv=false")
    if not all(isinstance(controls[key], str) and controls[key].strip()
               for key in ("weight_revision", "draft_revision", "driver", "ple_placement")):
        raise ValueError("record actual revisions, driver and PLE placement")
    if not isinstance(controls["launch_settings"], dict) or not controls["launch_settings"]:
        raise ValueError("record actual server launch settings")
    power = controls["gpu_power_limit_w"]
    if type(power) not in (int, float) or not math.isfinite(power) or power <= 0:
        raise ValueError("gpu_power_limit_w must be a positive number")
    return controls


def validate_sample(record, prompt, completion):
    if record.get("error") or record.get("http_status") != 200 or record.get("stream_done") is not True:
        raise ValueError("request failed, or stream ended without [DONE]")
    usage = record.get("usage") or {}
    if usage.get("prompt_tokens") != prompt or usage.get("completion_tokens") != completion:
        raise ValueError("server usage did not confirm the exact prompt/output token counts")
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    if type(cached) is not int or cached != 0:
        raise ValueError(f"cold sample requires reported cached_tokens=0 (got {cached!r})")
    if record.get("repeat_text_matches") is not True or record.get("completion_token_source") != "token_ids":
        raise ValueError("returned token IDs did not match the upstream synthetic continuation")
    if any(type(record.get(key)) not in (int, float) or not math.isfinite(record[key])
           or record[key] <= 0 for key in FIELDS):
        raise ValueError("invalid timing or no visible first token")


def sample(args, prompt, completion, label):
    output = args.out_dir / f"{label}.jsonl"
    command = [
        sys.executable, str(HELPER),
        "--model-dir", str(args.model_dir), "--served-name", args.served_name,
        "--base-url", args.base_url.rstrip("/"), "--endpoint", "completions",
        "--prompt-tokens", str(prompt), "--gen-tokens", str(completion),
        "--label", label, "--prompt-variant", f"qwen4-ab/{args.experiment}/{label}",
        "--out", str(output), "--gpu-log", str(args.out_dir / f"{label}.gpu.log"),
        "--read-timeout", str(args.read_timeout),
        "--ignore-eos", "--repeat-text", " 1 2 3 4",
    ]
    with (args.out_dir / f"{label}.helper.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    record = json.loads(output.read_text(encoding="utf-8"))
    validate_sample(record, prompt, completion)
    return {key: record[key] for key in FIELDS}


def measured_gpu(gpu_ids, expected_power):
    gpus = gpu_snapshot(gpu_ids)
    if any(abs(float(gpu["power.limit"]) - expected_power) > 0.1 for gpu in gpus):
        raise ValueError("measured GPU power limits disagree with controls")
    return gpus


def run(args):
    controls = checked_controls(args.controls)
    if not args.model_dir.is_dir():
        raise ValueError("--model-dir must be an existing local tokenizer/model directory")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    meta = {
        "runtime_id": args.runtime_id, "experiment": args.experiment,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "served_name": args.served_name, "controls": controls,
        "gpu_before": measured_gpu(args.gpu_ids, controls["gpu_power_limit_w"]),
    }
    write_json(args.out_dir / "metadata.json", meta)
    sample(args, 4096, 128, "warmup")
    lanes = [(4096, 128, 3), (32768, 512, 1)]
    if args.extended:
        lanes.extend([(8192, 128, 3), (16384, 128, 3), (65536, 512, 3)])
    results = {}
    for prompt, completion, repeats in lanes:
        key = f"{prompt}/{completion}"
        samples = [sample(args, prompt, completion, f"{prompt}-{completion}-{i + 1}")
                   for i in range(repeats)]
        results[key] = {
            "samples": len(samples),
            **{field: statistics.median(row[field] for row in samples) for field in FIELDS},
        }
        print(key, json.dumps(results[key]), flush=True)
    meta["gpu_after"] = measured_gpu(args.gpu_ids, controls["gpu_power_limit_w"])
    write_json(args.out_dir / "metadata.json", meta)
    write_json(args.out_dir / "summary.json", results)


def load_run(path):
    return read_json(path / "metadata.json"), read_json(path / "summary.json")


def compare(args):
    a, a_points = load_run(args.baseline)
    b, b_points = load_run(args.candidate)
    for key in ("experiment", "served_name", "controls"):
        if a[key] != b[key]:
            raise ValueError(f"A/B disagree on {key}; compare only matching runs")
    if a["runtime_id"] == b["runtime_id"]:
        raise ValueError("record distinct actual image/commit identities for A and B")
    fingerprints = [
        [(gpu["uuid"], gpu["power.limit"]) for gpu in meta[phase]]
        for meta in (a, b) for phase in ("gpu_before", "gpu_after")
    ]
    if any(fp != fingerprints[0] for fp in fingerprints[1:]):
        raise ValueError("selected GPUs or measured power limits differ")
    if a_points.keys() != b_points.keys() or any(
        a_points[key]["samples"] != b_points[key]["samples"] for key in a_points
    ):
        raise ValueError("A/B did not run the same points and sample counts")
    print("\t".join(("prompt/output", "metric", "baseline", "candidate", "change_pct")))
    for key, row in a_points.items():
        for field in FIELDS:
            before, after = row[field], b_points[key][field]
            print(f"{key}\t{field}\t{before:.4f}\t{after:.4f}\t{(after / before - 1) * 100:+.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="measure an already running endpoint; no Docker or GPU settings changes")
    r.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    r.add_argument("--served-name", default="qwen4-35b")
    r.add_argument("--model-dir", type=Path, required=True)
    r.add_argument("--out-dir", type=Path, required=True, help="new directory outside the repository")
    r.add_argument("--controls", type=Path, required=True)
    r.add_argument("--runtime-id", required=True, help="actual runtime commit and/or image ID (not a mutable tag)")
    r.add_argument("--experiment", required=True, help="same identifier in both runs, for paired token prompts")
    r.add_argument("--gpu-ids", default="0,1", help="two local GPU indices/UUIDs in serving order")
    r.add_argument("--read-timeout", type=float, default=300)
    r.add_argument("--extended", action="store_true", help="also measure 8K, 16K, 64K (three samples each)")
    c = sub.add_parser("compare", help="compare two complete run directories")
    c.add_argument("baseline", type=Path)
    c.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        (run if args.command == "run" else compare)(args)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}; see the run directory for any captured records\n")


if __name__ == "__main__":
    main()
