# Optional Wave 9 host-assisted startup for vLLM 2080 Ti Definitive Edition
# (github.com/weicj), based on upstream vLLM. Build from this directory.
ARG BASE_IMAGE=vllm-2080ti:0.3.4-vllm0.34.0-qwen4-wave9
FROM ${BASE_IMAGE}

RUN --mount=type=bind,source=host-memory.patch,target=/tmp/host-memory.patch \
    set -eu; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /tmp/host-memory.patch; \
    python3 -m py_compile "$site/vllm/model_executor/model_loader/weight_utils.py" \
        "$site/vllm/models/qwen4_exp/nvidia/ngram_embedding.py" "$site/vllm/utils/gc_utils.py"
