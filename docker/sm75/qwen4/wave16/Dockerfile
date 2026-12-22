# Optional SM75 decode kernels for vLLM 2080 Ti Definitive Edition
# (github.com/weicj), based on upstream vLLM 0.35.0 with the v35 port.
ARG BASE_IMAGE=vllm-local:qwen4-035
FROM ${BASE_IMAGE}

RUN --mount=type=bind,source=docker/sm75/qwen4/wave7/qwen4_sm75_decode.cu,target=/src/wave7/qwen4_sm75_decode.cu \
    --mount=type=bind,source=docker/sm75/qwen4/qsa_sm75_sparse.cu,target=/src/qsa_sm75_sparse.cu \
    --mount=type=bind,source=docker/sm75/qwen4/wave13,target=/src/wave13 \
    --mount=type=bind,source=docker/sm75/qwen4/wave14/native,target=/native \
    --mount=type=tmpfs,target=/tmp/depth \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    cd /tmp/depth; \
    cp /src/wave7/qwen4_sm75_decode.cu /src/wave13/router_depth.patch .; \
    bash /src/wave13/build_depth.sh "$site"; \
    bash /native/build_tail.sh /src "$site"; \
    bash /native/build_w8.sh "$site"

RUN --mount=type=bind,source=docker/sm75/qwen4/wave13,target=/wave13 \
    --mount=type=bind,source=docker/sm75/qwen4/wave14,target=/wave14 \
    --mount=type=bind,source=docker/sm75/qwen4/wave16,target=/wave16 \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    gpu="$site/vllm/v1/worker/gpu"; \
    install -m 0644 /wave13/sm75_depth.py /wave14/sm75_tail.py /wave14/sm75_draft_w8.py "$gpu/spec_decode/"; \
    for diff in /wave13/depth /wave16/tail /wave14/runner /wave16/multislot; do \
        patch --directory="$site" --strip=1 --batch --forward --fuzz=0 --no-backup-if-mismatch < "$diff.patch"; \
    done; \
    bash /wave14/build_marlin.sh "$site"; \
    bash /wave14/build_dense.sh "$site"; \
    python3 -m py_compile "$gpu/model_runner.py" "$gpu/spec_decode/"*.py \
        "$site/vllm/model_executor/layers/fused_moe/runner/moe_runner.py" \
        "$site/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py" \
        "$site/vllm/models/qwen4_exp/nvidia"/qsa*.py "$site/vllm/models/qwen4_exp/nvidia/ops"/qsa*.py
