"""CPU-only regression tests for the cold A/B benchmark contract."""

import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[2] / "tools/qwen4-sm75/bench_ab.py"
spec = importlib.util.spec_from_file_location("bench_ab", PATH)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def ok(prompt=4096, completion=128):
    return {
        "http_status": 200, "stream_done": True,
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                  "prompt_tokens_details": {"cached_tokens": 0}},
        "repeat_text_matches": True, "completion_token_source": "token_ids",
        "ttft_s": 1.0, "prefill_tok_s": 4096.0, "decode_tok_s": 99.0,
    }


class BenchAB(unittest.TestCase):
    def test_rejects_cache_hits_and_missing_evidence(self):
        for details in ({"cached_tokens": 15}, {}, {"cached_tokens": False}):
            record = ok()
            record["usage"]["prompt_tokens_details"] = details
            with self.subTest(details=details), self.assertRaisesRegex(ValueError, "cached_tokens"):
                bench.validate_sample(record, 4096, 128)

    def test_rejects_incomplete_or_wrong_tokens(self):
        for overrides in ({"stream_done": False}, {"ttft_s": None},
                          {"repeat_text_matches": False}, {"usage": {"prompt_tokens": 4095}}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                bench.validate_sample(ok() | overrides, 4096, 128)
        bench.validate_sample(ok(), 4096, 128)

    def test_full_run_and_compare_with_stub_helper_and_two_gpus(self):
        gpu_csv = "GPU-A,250.00,100,1400,7000,58\nGPU-B,250.00,101,1395,7000,59\n"

        def fake_run(cmd, **kwargs):
            if cmd[0] == "nvidia-smi":
                return subprocess.CompletedProcess(cmd, 0, stdout=gpu_csv)

            def arg(flag):
                return cmd[cmd.index(flag) + 1]

            assert arg("--endpoint") == "completions"
            assert arg("--repeat-text") == " 1 2 3 4"
            assert "--ignore-eos" in cmd
            Path(arg("--out")).write_text(
                json.dumps(ok(int(arg("--prompt-tokens")), int(arg("--gen-tokens")))),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as folder, patch.object(bench.subprocess, "run", side_effect=fake_run):
            root = Path(folder)
            controls = root / "controls.json"
            conf = {
                "weight_revision": "weights", "draft_revision": "draft", "driver": "driver",
                "launch_settings": {"tp": 2}, "gpu_power_limit_w": 250,
                "ple_placement": "ssd", "prefix_cache": False, "disk_kv": False,
            }
            bench.write_json(controls, conf)
            for name in ("A", "B"):
                bench.run(SimpleNamespace(
                    runtime_id=name, controls=controls, model_dir=root, out_dir=root / name,
                    gpu_ids="0,1", experiment="paired-test", served_name="model",
                    base_url="http://fixture.invalid/v1", read_timeout=10, extended=False,
                ))
            args = SimpleNamespace(baseline=root / "A", candidate=root / "B")
            self.assertEqual(len(list((root / "A").glob("*.jsonl"))), 5)
            points = bench.read_json(root / "A" / "summary.json")
            self.assertEqual([p["samples"] for p in points.values()], [3, 1])
            bench.compare(args)
            meta = bench.read_json(root / "B" / "metadata.json")
            meta["controls"]["gpu_power_limit_w"] = 220
            bench.write_json(root / "B" / "metadata.json", meta)
            with self.assertRaisesRegex(ValueError, "controls"):
                bench.compare(args)


if __name__ == "__main__":
    unittest.main()
