# Optional layer for vLLM 2080 Ti Definitive Edition (github.com/weicj),
# based on upstream vLLM. Build from the repository root on top of Wave 7.
ARG BASE_IMAGE=vllm-2080ti:0.3.4-vllm0.34.0-qwen4-wave7
FROM ${BASE_IMAGE}

RUN --mount=type=bind,source=tools/flashqla_sm75_patches/gdn_forward.cu,target=/tmp/gdn_forward.cu \
    --mount=type=bind,source=docker/sm75/qwen4/wave7/qwen4_sm75_decode.cu,target=/tmp/qwen4_sm75_decode.cu \
    --mount=type=bind,source=docker/sm75/qwen4/wave8/qwen4_sm75_hc_prefill.cu,target=/tmp/qwen4_sm75_hc_prefill.cu \
    --mount=type=tmpfs,target=/tmp/gdn-build \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=1 python3 -c 'from torch.utils.cpp_extension import load; load(name="flash_qla_legacy_gdn", sources=["/tmp/gdn_forward.cu"], build_directory="/tmp/gdn-build", extra_cuda_cflags=["-O3", "-DSM75_GDN_PREFETCH"], extra_cflags=["-O3"])'; \
    install -m 0644 /tmp/gdn-build/flash_qla_legacy_gdn.so "$site/flash_qla_legacy_gdn.so"; \
    pyinc=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))'); \
    torchdir=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))'); \
    build_extension() { \
        name="$1"; src="$2"; shift 2; \
        nvcc -O3 -std=c++20 -arch=sm_75 -Xcompiler -fPIC -shared \
            -DTORCH_EXTENSION_NAME="$name" \
            -I"$pyinc" -I"$torchdir/include" -I"$torchdir/include/torch/csrc/api/include" \
            -L"$torchdir/lib" -ltorch -ltorch_python -ltorch_cuda -lc10 -lc10_cuda \
            -Xlinker -rpath="$torchdir/lib" "$@" "$src" -o "$site/$name.so"; \
    }; \
    build_extension _qwen4_sm75_decode /tmp/qwen4_sm75_decode.cu --use_fast_math \
        -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__; \
    build_extension _qwen4_sm75_hc_prefill /tmp/qwen4_sm75_hc_prefill.cu \
        --expt-relaxed-constexpr -I"$site/flashinfer/data/cutlass/include"; \
    python3 -c 'import torch, _qwen4_sm75_decode, _qwen4_sm75_hc_prefill, flash_qla_legacy_gdn; from vllm_sm75_flashqla import _validate_extension; _validate_extension(flash_qla_legacy_gdn)'

RUN --mount=type=bind,source=docker/sm75/qwen4/wave8,target=/wave8 \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /wave8/hc_prefill.patch; \
    patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < /wave8/hc_sp.patch
