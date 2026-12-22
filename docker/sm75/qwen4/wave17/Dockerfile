# Wave 17 prefill for vLLM 2080 Ti Definitive Edition (github.com/weicj),
# based on upstream vLLM 0.35.0 and the SM75 Wave 16 image.
ARG BASE_IMAGE=vllm-local:qwen4-w16
FROM ${BASE_IMAGE}

RUN --mount=type=bind,source=docker/sm75/qwen4/wave13/hc_prepack.patch,target=/hc_prepack.patch \
    --mount=type=bind,source=docker/sm75/qwen4/wave17,target=/wave17 \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    dst="$site/vllm/model_executor/kernels/linear/scaled_mm"; \
    g++ -std=c++17 -fPIC -O3 -shared /wave17/prefill.cpp \
        -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcublas -o "$dst/_sm75_prefill.so"; \
    install -m 0644 /wave17/sm75_prefill.py "$dst/"; \
    for diff in /hc_prepack /wave17/hc /wave17/dense /wave17/overlap; do \
        patch --directory="$site" --strip=1 --batch --forward --fuzz=0 --no-backup-if-mismatch < "$diff.patch"; \
    done; \
    bash /wave17/build_moe_prefill.sh "$site"; \
    bash /wave17/build_topk.sh "$site"; \
    python3 -m py_compile "$dst/marlin.py" "$dst/sm75_prefill.py" \
        "$site/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py" \
        "$site/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a16_fp8.py" \
        "$site/vllm/models/qwen4_exp/nvidia/model.py" "$site/vllm/models/qwen4_exp/nvidia/hyperconnection.py" \
        "$site/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"
