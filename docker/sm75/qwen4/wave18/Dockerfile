# Wave 18 prefill for vLLM 2080 Ti Definitive Edition (github.com/weicj).
# Based on upstream vLLM 0.35.0 and the SM75 Wave 17 image.
ARG BASE_IMAGE=vllm-local:qwen4-w17
FROM ${BASE_IMAGE}

RUN --mount=type=bind,source=docker/sm75/qwen4,target=/src \
    set -eux; \
    site=$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))'); \
    bash /src/wave18/build_gdn_prefill.sh "$site"; \
    bash /src/wave18/build_moe_down.sh "$site"; \
    bash /src/wave18/build_qsa_prefill.sh /src "$site"
