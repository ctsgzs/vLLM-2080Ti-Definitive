#!/bin/bash
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on vLLM.
set -euo pipefail
folder=$(dirname "$(readlink -f "$0")")
site=${1:?expected installed site-packages directory}
dest="$site/vllm/model_executor/layers/fused_moe/experts"
nvcc -std=c++17 -O3 -arch=sm_75 -Xcompiler -fPIC --shared \
    "$folder/m14.cu" -o "$dest/_sm75_marlin.so"
install -m 0644 "$folder/sm75_marlin.py" "$dest/"
patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < "$folder/marlin.patch"
python3 -m py_compile "$dest/sm75_marlin.py" "$dest/marlin_moe.py"
