#!/bin/bash
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
# Build Wave 7's decode extension with the optional Wave 13 router input.
set -euxo pipefail
site=${1:?expected installed site-packages directory}
patch --strip=1 --batch --forward --fuzz=0 < router_depth.patch
pyinc=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
torchdir=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')
nvcc -O3 -std=c++20 --use_fast_math -gencode arch=compute_75,code=sm_75 \
    -Xcompiler -fPIC -shared -DTORCH_EXTENSION_NAME=_qwen4_sm75_decode \
    -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
    -I"$pyinc" -I"$torchdir/include" -I"$torchdir/include/torch/csrc/api/include" \
    -L"$torchdir/lib" -ltorch -ltorch_python -ltorch_cuda -lc10 -lc10_cuda \
    -Xlinker -rpath="$torchdir/lib" \
    qwen4_sm75_decode.cu -o "$site/_qwen4_sm75_decode.so"
python3 -c 'import torch, _qwen4_sm75_decode'
