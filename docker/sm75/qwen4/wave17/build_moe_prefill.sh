#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
set -euo pipefail
folder=$(dirname "$(readlink -f "$0")")
site=${1:?expected installed site-packages directory}
dest="$site/vllm/model_executor/layers/fused_moe/experts"
nvcc --cudart shared -std=c++17 -O3 -arch=sm_75 -Xcompiler -fPIC --shared \
    "$folder/moe_prefill.cu" -o "$dest/_sm75_moe_prefill.so"
install -m 0644 "$folder/sm75_moe_prefill.py" "$dest/"
patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
    --no-backup-if-mismatch < "$folder/moe_prefill.patch"
python3 -m py_compile "$dest/sm75_moe_prefill.py" "$dest/marlin_moe.py"
