#!/usr/bin/env bash
# Launch Qwen4-35B-A3B-W4A16-FP8PLE on dual RTX 2080 Ti (22GB SM75) with:
#   - SM75 WMMA QSA Sparse Attention + cuBLAS Indexer + 8-thread PLE SSD prefetch
#   - DFlash2 speculative decoding (7 draft tokens)
#   - 3x256K FP8 KV Cache (~889K tokens)
#   - Optional persistent NVMe SSD Disk KV Cache (OffloadingConnector + TieringOffloadingSpec)
set -euo pipefail

IMAGE="${IMAGE:-vllm-2080ti:0.3.4-vllm0.34.0}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-sm75}"
GPU_DEVICES="${GPU_DEVICES:-0,1}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b}"

MODELS_ROOT="${MODELS_ROOT:-/mnt/docker/models}"
W4A16_MODEL_DIR="${W4A16_MODEL_DIR:-$PWD/w4a16_model}"
DFLASH2_MODEL_DIR="${DFLASH2_MODEL_DIR:-/mnt/docker/models/Qwen4-35B-A3B-Dflash2}"
CACHE_ROOT="${CACHE_ROOT:-$PWD/.cache/vllm}"

# Set ENABLE_DISK_KV_CACHE=0 to disable NVMe SSD KV persistence
ENABLE_DISK_KV_CACHE="${ENABLE_DISK_KV_CACHE:-1}"
KV_CACHE_DIR="${KV_CACHE_DIR:-/mnt/docker/qwen4-kv-cache}"
# Keep CPU staging ring modest (2 GiB) so Linux page cache still accelerates the 20.5 GB FP8 PLE table
KV_CPU_STAGING_BYTES="${KV_CPU_STAGING_BYTES:-2147483648}"

mkdir -p "$CACHE_ROOT"
EXTRA_DOCKER_ARGS=()
EXTRA_VLLM_ARGS=()

if [[ "$ENABLE_DISK_KV_CACHE" == "1" ]]; then
  mkdir -p "$KV_CACHE_DIR"
  EXTRA_DOCKER_ARGS+=(
    -e PYTHONHASHSEED=0
    -v "$KV_CACHE_DIR:/kv-cache"
  )
  # Note: FileSystemTierManager creates <root_dir>/<model_hash>_r<rank>.
  # Placing root_dir under /kv-cache/tier0 keeps all rank dirs inside the mounted volume.
  EXTRA_VLLM_ARGS+=(
    --kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":${KV_CPU_STAGING_BYTES},\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"/kv-cache/tier0\",\"n_read_threads\":8,\"n_write_threads\":8}]}}"
  )
fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

docker run -d \
  --name "$CONTAINER_NAME" \
  --network host \
  --ipc host \
  --security-opt label=disable \
  --gpus "\"device=${GPU_DEVICES}\"" \
  -e HOME=/tmp \
  -e PYTHONUNBUFFERED=1 \
  -e VLLM_KV_CACHE_LAYOUT=BLNHC \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32 \
  -e XDG_CACHE_HOME=/vllm-cache \
  -e VLLM_CACHE_ROOT=/vllm-cache/vllm \
  -e TRITON_CACHE_DIR=/vllm-cache/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/vllm-cache/torchinductor \
  -e FLASHINFER_WORKSPACE_BASE=/vllm-cache \
  -v "$CACHE_ROOT:/vllm-cache" \
  -v "$MODELS_ROOT:/mnt/docker/models:ro" \
  -v "$W4A16_MODEL_DIR:/w4a16_model:ro" \
  "${EXTRA_DOCKER_ARGS[@]}" \
  "$IMAGE" \
  --host "$HOST" \
  --port "$PORT" \
  --model /w4a16_model \
  --served-model-name "$SERVED_MODEL_NAME" \
  --dtype half \
  --tensor-parallel-size 2 \
  --generation-config auto \
  --gpu-memory-utilization 0.96 \
  --max-model-len 262144 \
  --enable-chunked-prefill \
  --max-num-seqs 3 \
  --max-num-batched-tokens 4096 \
  --long-prefill-token-threshold 4096 \
  --trust-remote-code \
  --moe-backend marlin \
  --kernel-config.enable_jit_warmup=false \
  --engram-config '{"disk_offload":true}' \
  --no-enable-extensible-kv-cache \
  --pipeline-parallel-size 1 \
  --quantization compressed-tensors \
  --kv-cache-dtype fp8 \
  --mamba-cache-mode align \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --disable-log-stats \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --enable-auto-tool-choice \
  --limit-mm-per-prompt '{"image":64,"video":0,"audio":0}' \
  --mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":1048576}}' \
  --additional-config '{"gdn_prefill_backend":"flashqla_legacy"}' \
  --per-request-spec-decode-metrics detailed \
  --speculative-config "{\"method\":\"dflash\",\"num_speculative_tokens\":7,\"model\":\"${DFLASH2_MODEL_DIR}\",\"attention_backend\":\"TRITON_ATTN\",\"kv_cache_dtype\":\"float16\",\"draft_sample_method\":\"greedy\"}" \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  "${EXTRA_VLLM_ARGS[@]}"

echo "Started container $CONTAINER_NAME (ENABLE_DISK_KV_CACHE=$ENABLE_DISK_KV_CACHE)"
