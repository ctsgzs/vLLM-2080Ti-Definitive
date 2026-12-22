# SM75 Wave 14 for vLLM 2080 Ti Definitive Edition (github.com/weicj),
# based on upstream vLLM. Build from the repository root, on the Wave 13 image.
ARG BASE_IMAGE=vllm-local:wave13
FROM ${BASE_IMAGE}

RUN --mount=type=bind,source=docker/sm75/qwen4/wave7/qwen4_sm75_decode.cu,target=/src/wave7/qwen4_sm75_decode.cu \
    --mount=type=bind,source=docker/sm75/qwen4/qsa_sm75_sparse.cu,target=/src/qsa_sm75_sparse.cu \
    --mount=type=bind,source=docker/sm75/qwen4/wave14/native,target=/native \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    bash /native/build_tail.sh /src "$site"; \
    bash /native/build_w8.sh "$site"

RUN --mount=type=bind,source=docker/sm75/qwen4/wave14,target=/wave14 \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    gpu="$site/vllm/v1/worker/gpu"; \
    for diff in tail runner; do \
        patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < "/wave14/$diff.patch"; \
    done; \
    install -m 0644 /wave14/sm75_tail.py /wave14/sm75_draft_w8.py "$gpu/spec_decode/"; \
    python3 -m py_compile "$gpu/model_runner.py" "$gpu/spec_decode/sm75_tail.py" \
        "$gpu/spec_decode/sm75_draft_w8.py" \
        "$site/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py" \
        "$site/vllm/models/qwen4_exp/nvidia"/qsa*.py "$site/vllm/models/qwen4_exp/nvidia/ops"/qsa*.py; \
    bash /wave14/build_marlin.sh "$site"; \
    bash /wave14/build_dense.sh "$site"
