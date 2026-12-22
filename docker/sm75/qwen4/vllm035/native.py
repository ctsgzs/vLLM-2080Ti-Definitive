# SPDX-License-Identifier: Apache-2.0
"""Build the existing Wave kernels against the official image's CUDA and torch."""
from importlib import metadata
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from torch.utils.cpp_extension import load

if metadata.version("vllm").split("+")[0] != "0.35.0":
    raise RuntimeError("These SM75 patches require vLLM 0.35.0")

site = metadata.distribution("vllm").locate_file("")
root = Path(__file__).parent
copyfile(root / "flashqla/sm_legacy.py", site / "vllm_sm75_flashqla.py")
for name, source, flags in (
    ("flash_qla_legacy_gdn", "flashqla/gdn_forward.cu", ["-DSM75_GDN_PREFETCH"]),
    ("_qsa_sm75_sparse", "qsa_sm75_sparse.cu", []),
    ("_qwen4_sm75_decode", "wave7/qwen4_sm75_decode.cu", ["--use_fast_math"]),
    (
        "_qwen4_sm75_hc_prefill",
        "wave8/qwen4_sm75_hc_prefill.cu",
        ["--expt-relaxed-constexpr", f"-I{site}/flashinfer/data/cutlass/include"],
    ),
    ("_qwen4_sm75_index_logits", "wave9/qwen4_sm75_index_logits.cu", []),
):
    with TemporaryDirectory(prefix=name) as tmp:
        module = load(
            name=name,
            sources=[str(root / source)],
            build_directory=tmp,
            extra_cuda_cflags=["-O3", *flags],
            extra_cflags=["-O3"],
            verbose=True,
        )
        copyfile(module.__file__, site / f"{name}.so")
