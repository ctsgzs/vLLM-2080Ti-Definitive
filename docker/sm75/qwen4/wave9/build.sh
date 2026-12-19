#!/bin/bash
set -euxo pipefail
cd "$(dirname "$0")"
pyinc=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
torchdir=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')
name=_qwen4_sm75_index_logits
nvcc -O3 -std=c++20 -arch=sm_75 -Xcompiler -fPIC -shared -Xptxas=-v \
    -DTORCH_EXTENSION_NAME="$name" \
    -I"$pyinc" -I"$torchdir/include" -I"$torchdir/include/torch/csrc/api/include" \
    -L"$torchdir/lib" -ltorch -ltorch_python -ltorch_cuda -lc10 -lc10_cuda \
    -Xlinker -rpath="$torchdir/lib" qwen4_sm75_index_logits.cu -o "$name.so"
python3 -c 'import torch, _qwen4_sm75_index_logits; print(_qwen4_sm75_index_logits.index_logits)'
