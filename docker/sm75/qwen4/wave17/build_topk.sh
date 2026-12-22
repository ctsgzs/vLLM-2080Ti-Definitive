#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
set -euo pipefail
folder=$(dirname "$(readlink -f "$0")")
site=${1:?expected installed site-packages directory}
pyinc=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
torchdir=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')
name=_qwen4_sm75_topk
nvcc --cudart shared -O3 -std=c++20 -arch=sm_75 -Xcompiler -fPIC -shared -Xptxas=-v \
    -DTORCH_EXTENSION_NAME="$name" \
    -I"$pyinc" -I"$torchdir/include" -I"$torchdir/include/torch/csrc/api/include" \
    -L"$torchdir/lib" -ltorch -ltorch_python -ltorch_cuda -lc10 -lc10_cuda \
    -Xlinker -rpath="$torchdir/lib" "$folder/topk.cu" -o "$site/$name.so"
patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < "$folder/topk.patch"
python3 -m py_compile "$site/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"
