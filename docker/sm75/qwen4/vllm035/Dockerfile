# Qwen4 TP2 on SM75, based on upstream vLLM and
# vLLM 2080 Ti Definitive Edition (github.com/weicj).
ARG BASE_IMAGE=vllm/vllm-openai:v0.35.0@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56
FROM ${BASE_IMAGE} AS native
USER root
COPY docker/sm75/flashqla-LICENSE /usr/share/doc/vllm-sm75/flashqla-LICENSE
COPY LICENSE /usr/share/doc/vllm-sm75/LICENSE
RUN --mount=type=bind,source=tools/flashqla_sm75_patches,target=/src/flashqla \
    --mount=type=bind,source=docker/sm75/qwen4/qsa_sm75_sparse.cu,target=/src/qsa_sm75_sparse.cu \
    --mount=type=bind,source=docker/sm75/qwen4/wave7,target=/src/wave7 \
    --mount=type=bind,source=docker/sm75/qwen4/wave8,target=/src/wave8 \
    --mount=type=bind,source=docker/sm75/qwen4/wave9,target=/src/wave9 \
    --mount=type=bind,source=docker/sm75/qwen4/vllm035/native.py,target=/src/native.py \
    TORCH_CUDA_ARCH_LIST=7.5 python3 /src/native.py

FROM native AS runtime
RUN --mount=type=bind,source=docker/sm75/qwen4/vllm035,target=/port \
    --mount=type=bind,source=docker/sm75/patches,target=/patches \
    set -eu; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    for file in /patches/0001-*.patch /patches/0002-*.patch /port/*.patch; do \
        patch --directory="$site" --strip=1 --batch --forward --fuzz=0 --no-backup-if-mismatch < "$file"; \
    done; \
    python3 -m compileall -q "$site/vllm/models/qwen4_exp"; \
    python3 -c 'from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration; from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM'
