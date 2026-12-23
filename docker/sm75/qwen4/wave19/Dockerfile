# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on vLLM 0.35.0.
ARG BASE_IMAGE=vllm-local:qwen4-w18
FROM ${BASE_IMAGE}

# Keep the Wave 13 router's depth argument in the rebuilt decode extension.
RUN --mount=type=bind,source=docker/sm75/qwen4/wave7/qwen4_sm75_decode.cu,target=/decode.cu \
    --mount=type=bind,source=docker/sm75/qwen4/wave13,target=/depth \
    --mount=type=bind,source=docker/sm75/qwen4/wave19/hc.patch,target=/hc.patch \
    --mount=type=tmpfs,target=/tmp/hc \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    cd /tmp/hc; \
    cp /decode.cu qwen4_sm75_decode.cu; \
    cp /depth/router_depth.patch .; \
    patch --strip=1 --batch --forward --fuzz=0 < /hc.patch; \
    bash /depth/build_depth.sh "$site"

RUN --mount=type=bind,source=docker/sm75/qwen4/wave19,target=/src \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    dir="$site/vllm/models/qwen4_exp/nvidia"; \
    g++ -O3 -std=c++17 -shared -fPIC -I/usr/local/cuda/include \
        -L/usr/local/cuda/lib64 /src/ple.cpp -lcudart -o "$dir/_sm75_ple.so"; \
    patch -d "$site" --strip=1 --batch --forward --fuzz=0 --no-backup-if-mismatch < /src/ple.patch; \
    python3 -m py_compile "$dir/ngram_embedding.py"
