# Qwen4 SM75: controlled A/B benchmark / 控制变量测速

This harness wraps [weicj's upstream v0.3.4 launcher](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/886c43d674142981ba15d7b40add1d83ac680053/launcher.sh#L5644-L5816)
and the existing `tools/profile_request.py`. It does not start or restart Docker, alter GPU settings, or run against production by default. Use an otherwise idle test endpoint.

## What it measures / 测速口径

- **Synthetic single-stream**, not tools, image workloads, or concurrent throughput. Exact input token IDs, repeat continuation of `1 2 3 4`, temperature 0, ignore EOS. The upstream launcher excludes warm-up, takes the median of three 4,096 input / 128 output runs, and runs 32,768 / 512 once. `--extended` adds 8K/128, 16K/128 and 64K/512 (three each); keep the same option on both sides.
- **严格冷前缀**：A/B 启动均关 Prefix Cache 和 SSD KV，均启用 `--enable-prompt-tokens-details`。每条必须有 HTTP 200、SSE `[DONE]`、服务端精确 token 数、明确的 `cached_tokens=0` 和正确续写 token IDs，否则判失败；不把缺字段猜成 0。冷前缀不等于宿主机冷磁盘：预热后测，PLE OS 页缓存及温度仍需控制。
- `prefill_tok_s` is input tokens / client TTFT, **not isolated GPU prefill**. Decode uses the existing helper's token delivery window excluding the first batch. The official [dual-2080-Ti community rows](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/886c43d674142981ba15d7b40add1d83ac680053/profiles/2x2080Ti/README.zh-CN.md#L13-L23) have separate conditions; cached concurrent results aren't the baseline for this harness.

## Run it / 怎么跑

1. 固定同一台机器、选中的两张卡和顺序、功耗上限、风扇/温度策略，同一模型/草稿权重及 tokenizer 版本、TP、量化、FP8 KV、KV layout、PLE 放置、DFlash2 步长、GDN 和 CUDA Graph 等；**只换待比较的镜像代码**。A/B 一次只启动一个。先用 A/B 测一轮；要写进 README 再换启动顺序 B/A 复一次，单独记录时钟/温度与原始样本。
2. 如果上游原版无法启动 W4A16 + DFlash2，不要靠换权重或关 DFlash2 来凑可比成绩。用双方共同支持的一档，或给 A 只加必要的兼容接线，并明确标成「兼容基线」而非原版。要归因到 WMMA、索引或 PLE 某一项，逐项做消融，不拿整个优化包的增幅代替。
3. Save the **actual** common configuration outside the repo as `controls.json`. Replace example values, including immutable revision pointers and the effective launch settings (no credentials). The script checks this declaration across runs and samples both cards' actual power limits at each run boundary; it cannot independently validate server flags, clocks throughout the run or weight digests.

```json
{
  "weight_revision": "REPLACE-with-actual-weight-and-tokenizer-revision",
  "draft_revision": "REPLACE-with-actual-draft-revision-or-off",
  "driver": "REPLACE-with-actual-driver",
  "launch_settings": {
    "tp": 2,
    "quantization": "compressed-tensors",
    "kv_dtype": "fp8",
    "kv_layout": "BLNHC",
    "dflash_steps": 7,
    "gpu_memory_utilization": 0.96,
    "max_model_len": 262144,
    "max_num_seqs": 3,
    "max_num_batched_tokens": 4096,
    "gdn_prefill_backend": "flashqla_legacy",
    "cudagraph_mode": "FULL_DECODE_ONLY"
  },
  "gpu_power_limit_w": 250,
  "ple_placement": "ssd",
  "disk_kv": false,
  "prefix_cache": false
}
```

From the checkout containing this harness, use a Python environment with the existing helper's `requests` and `transformers` (compatible with the local tokenizer). Run on the GPU host so `nvidia-smi` identifies the correct cards. The model directory should be the same local, trusted tokenizer directory for both runs.

```bash
# Start the baseline test server first (cache off, cache reporting on), then:
python3 tools/qwen4-sm75/bench_ab.py run \
  --experiment dual2080-w4a16 --controls /tmp/controls.json \
  --model-dir /path/to/local-model --runtime-id BASELINE_IMAGE_ID \
  --out-dir /tmp/qwen4-ab-A

# Stop A and start B with the same settings, then:
python3 tools/qwen4-sm75/bench_ab.py run \
  --experiment dual2080-w4a16 --controls /tmp/controls.json \
  --model-dir /path/to/local-model --runtime-id CANDIDATE_IMAGE_ID \
  --out-dir /tmp/qwen4-ab-B

python3 tools/qwen4-sm75/bench_ab.py compare /tmp/qwen4-ab-A /tmp/qwen4-ab-B
```

Each new output directory receives run metadata, raw helper JSONL and logs (including the excluded warm-up), GPU samples and a summary only on success. Keep the raw files with any published deltas; do not add local outputs to Git. For NVMe cross-restart KV persistence, use the existing dedicated test separately; it is not part of this cold A/B. Thanks to upstream vLLM and [github.com/weicj](https://github.com/weicj).
