#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
set -euo pipefail
src=${1:?expected docker/sm75/qwen4 directory}
site=${2:?expected site-packages directory}
here=$(dirname "$(realpath "$0")")
dest="$site/vllm/models/qwen4_exp/nvidia/ops"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# Share the exact Wave 4 RHT, NF4 and MMA device helpers without the
# original torch bindings. The Wave 17 module stays installed for fallback.
sed -n '/^#include <cuda_fp16.h>/,/^}  \/\/ namespace$/p' "$src/qsa_sm75_sparse.cu" >"$work/qsa_device.cuh"
nvcc --cudart shared -std=c++17 -O3 -arch=sm_75 -Xcompiler -fPIC --shared -I"$work" \
    "$here/qsa_prefill.cu" -o "$dest/_sm75_qsa_prefill.so"
install -m 0644 "$here/sm75_qsa_prefill.py" "$dest/"
patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
    --no-backup-if-mismatch < "$here/qsa_prefill.patch"
python3 -m py_compile "$dest/sm75_qsa_prefill.py" "$dest/qsa.py" "$dest/../qsa.py"
