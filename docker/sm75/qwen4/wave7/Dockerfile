# Optional Wave 5 RC3 + Wave 7 layer for the Wave 4 build of
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
# Build with docker/sm75/qwen4/wave7 as the context. All fast paths are opt-in.
ARG BASE_IMAGE=vllm-2080ti:0.3.4-vllm0.34.0-qwen4-wave4
FROM ${BASE_IMAGE}

RUN --mount=type=bind,target=/wave7 \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /wave7/wave5.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /wave7/wave7.patch; \
    pyinc=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))'); \
    torchdir=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))'); \
    nvcc -O3 -std=c++20 --use_fast_math -gencode arch=compute_75,code=sm_75 \
        -Xcompiler -fPIC -shared -DTORCH_EXTENSION_NAME=_qwen4_sm75_decode \
        -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
        -I"$pyinc" -I"$torchdir/include" -I"$torchdir/include/torch/csrc/api/include" \
        -L"$torchdir/lib" -ltorch -ltorch_python -ltorch_cuda -lc10 -lc10_cuda \
        -Xlinker -rpath="$torchdir/lib" \
        /wave7/qwen4_sm75_decode.cu -o "$site/_qwen4_sm75_decode.so"; \
    python3 -c 'import torch, _qwen4_sm75_decode'
