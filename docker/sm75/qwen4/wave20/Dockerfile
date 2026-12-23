# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
ARG BASE_IMAGE=vllm-local:qwen4-w19a
FROM ${BASE_IMAGE}

# Rebuild only the Wave 14 extensions. In particular keep Wave 19's separate
# router and hyperconnection extension, including its graph ABI.
RUN --mount=type=bind,source=docker/sm75/qwen4/wave14,target=/src/wave14 \
    --mount=type=bind,source=docker/sm75/qwen4/wave7/qwen4_sm75_decode.cu,target=/src/wave7/qwen4_sm75_decode.cu \
    --mount=type=bind,source=docker/sm75/qwen4/qsa_sm75_sparse.cu,target=/src/qsa_sm75_sparse.cu \
    --mount=type=bind,source=docker/sm75/qwen4/wave20/native,target=/patches \
    --mount=type=tmpfs,target=/tmp/w20 \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    cd /tmp/w20; \
    cp /src/wave14/native/build_tail.sh .; \
    for part in qsa gdn; do \
        cat "/src/wave14/native/$part.patch" "/patches/$part.patch" > "$part.patch"; \
    done; \
    bash build_tail.sh /src "$site"; \
    cp /src/wave14/m14.cu /src/wave14/dense14.cu .; \
    for part in moe dense; do \
        patch -p1 --batch --forward --fuzz=0 < "/patches/$part.patch"; \
    done; \
    layers="$site/vllm/model_executor/layers"; \
    nvcc -std=c++17 -O3 -arch=sm_75 -Xcompiler -fPIC --shared m14.cu \
        -o "$layers/fused_moe/experts/_sm75_marlin.so"; \
    nvcc -std=c++17 -O3 -arch=sm_75 -Xcompiler -fPIC --shared dense14.cu \
        -o "$layers/quantization/utils/_sm75_dense.so"

RUN --mount=type=bind,source=docker/sm75/qwen4/wave20/sampling.patch,target=/sampling.patch \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch -d "$site" -p1 --batch --forward --fuzz=0 < /sampling.patch; \
    python3 -m py_compile "$site/vllm/v1/sample/ops/topk_topp_triton.py"

RUN --mount=type=bind,source=docker/sm75/qwen4/wave20,target=/src \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    dir="$site/vllm/v1/worker/gpu/spec_decode"; \
    nvcc -std=c++17 -O3 -arch=sm_75 -Xcompiler -fPIC --shared /src/draft.cu \
        -o "$dir/_sm75_draft_int8.so"; \
    install -m 0644 /src/sm75_draft_int8.py "$dir/"; \
    patch -d "$site" -p1 --batch --forward --fuzz=0 < /src/draft.patch; \
    patch -d "$site" -p1 --batch --forward --fuzz=0 < /src/depth.patch; \
    python3 -m py_compile "$dir/sm75_draft_int8.py" "$dir/sm75_draft_w8.py" "$dir/sm75_depth.py"
