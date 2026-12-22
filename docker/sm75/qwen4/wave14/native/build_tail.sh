#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
# Wave 14 uses HHD-Qixuan/H-vLLM opt5's GPU-depth predicate on our SM75 kernels.
set -euo pipefail
src=$(realpath "${1:?expected docker/sm75/qwen4 directory}")
site=$(realpath "${2:?expected installed site-packages directory}")
here=$(dirname "$(realpath "$0")")
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
cd "$build"
cp "$src/wave7/qwen4_sm75_decode.cu" "$src/qsa_sm75_sparse.cu" .
for part in gdn qsa; do
    patch --strip=1 --batch --forward --fuzz=0 < "$here/$part.patch"
done

pyinc=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
torchdir=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')
build_sm75_tail() {
    local name=$1 source=$2
    shift 2
    nvcc -O3 -std=c++20 "$@" -gencode arch=compute_75,code=sm_75 \
        -Xcompiler -fPIC -shared -DTORCH_EXTENSION_NAME="$name" \
        -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
        -I"$pyinc" -I"$torchdir/include" -I"$torchdir/include/torch/csrc/api/include" \
        -L"$torchdir/lib" -ltorch -ltorch_python -ltorch_cuda -lc10 -lc10_cuda \
        -Xlinker -rpath="$torchdir/lib" \
        "$source" -o "$site/$name.so"
}

# Keep the original kernels' floating point settings.
build_sm75_tail _qwen4_sm75_gdn_tail qwen4_sm75_decode.cu --use_fast_math
build_sm75_tail _qwen4_sm75_qsa_tail qsa_sm75_sparse.cu
PYTHONPATH="$site" python3 -c 'import torch, _qwen4_sm75_gdn_tail, _qwen4_sm75_qsa_tail'
