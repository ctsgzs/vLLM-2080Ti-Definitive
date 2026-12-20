#!/bin/bash
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
set -euo pipefail
site=${1:?expected installed site-packages directory}
pyinc=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
torchdir=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')
nvcc -O3 -std=c++20 -gencode arch=compute_75,code=sm_75 \
    -Xcompiler -fPIC -shared -DTORCH_EXTENSION_NAME=_sm75_draft_w8 \
    -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
    -I"$pyinc" -I"$torchdir/include" -I"$torchdir/include/torch/csrc/api/include" \
    -L"$torchdir/lib" -ltorch -ltorch_python -ltorch_cuda -lc10 -lc10_cuda \
    -Xlinker -rpath="$torchdir/lib" \
    "$(dirname "$0")/sm75_draft_w8.cu" -o "$site/_sm75_draft_w8.so"
PYTHONPATH="$site" python3 -c 'import torch, _sm75_draft_w8'
