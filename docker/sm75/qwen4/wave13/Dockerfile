# Optional SM75 HC prefill and DFlash2 layer for vLLM 2080 Ti Definitive Edition
# (github.com/weicj), based on upstream vLLM. Build from the repository root.
ARG BASE_IMAGE=vllm-2080ti:0.3.4-vllm0.34.0-qwen4-wave9
FROM ${BASE_IMAGE}

RUN --mount=type=bind,source=docker/sm75/qwen4/wave13/hc_prepack.patch,target=/hc_prepack.patch \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /hc_prepack.patch; \
    python3 -m py_compile \
        "$site/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a16_fp8.py" \
        "$site/vllm/models/qwen4_exp/nvidia/hyperconnection.py"

RUN --mount=type=bind,source=docker/sm75/qwen4/wave7,target=/wave7 \
    --mount=type=bind,source=docker/sm75/qwen4/wave13/router_depth.patch,target=/router_depth.patch \
    --mount=type=bind,source=docker/sm75/qwen4/wave13/build_depth.sh,target=/build_depth.sh \
    --mount=type=tmpfs,target=/tmp/wave13-build \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    cd /tmp/wave13-build; \
    cp /wave7/qwen4_sm75_decode.cu /router_depth.patch .; \
    bash /build_depth.sh "$site"

RUN --mount=type=bind,source=docker/sm75/qwen4/wave13,target=/wave13 \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    install -m 0644 /wave13/sm75_depth.py "$site/vllm/v1/worker/gpu/spec_decode/"; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /wave13/depth.patch; \
    python3 -m py_compile "$site/vllm/model_executor/layers/fused_moe/runner/moe_runner.py" \
        "$site/vllm/v1/worker/gpu/model_runner.py" \
        "$site/vllm/v1/worker/gpu/spec_decode/sm75_depth.py" \
        "$site/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py"
