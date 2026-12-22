#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
set -euo pipefail
folder=$(dirname "$(readlink -f "$0")")
site=${1:?expected installed site-packages directory}
nvcc --cudart shared -std=c++17 -O3 -arch=sm_75 -Xcompiler -fPIC --shared \
    "$folder/gdn_prefill.cu" -o "$site/_sm75_gdn_prefill.so"
patch --directory="$site" --strip=1 --batch --forward --fuzz=0 \
    --no-backup-if-mismatch < "$folder/gdn_prefill.patch"
python3 -m py_compile "$site/vllm_sm75_flashqla.py"
