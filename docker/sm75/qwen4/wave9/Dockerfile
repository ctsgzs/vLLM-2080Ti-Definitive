# Optional SM75 QSA prefill layer for vLLM 2080 Ti Definitive Edition
# (github.com/weicj), based on upstream vLLM. Build from the repository root.
ARG BASE_IMAGE=vllm-2080ti:0.3.4-vllm0.34.0-qwen4-wave8-pr5
FROM ${BASE_IMAGE}

RUN --mount=type=bind,source=docker/sm75/qwen4/wave9,target=/wave9 \
    --mount=type=tmpfs,target=/tmp/wave9-build \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    cp /wave9/build.sh /wave9/qwen4_sm75_index_logits.cu /tmp/wave9-build/; \
    bash /tmp/wave9-build/build.sh; \
    install -m 0644 /tmp/wave9-build/_qwen4_sm75_index_logits.so "$site/"; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /wave9/index_logits.patch; \
    python3 -c 'import torch, _qwen4_sm75_index_logits'
