# SPDX-License-Identifier: Apache-2.0
# vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
"""Compare Wave 14 K7 tail predicates with full Wave 13 on one SM75 GPU."""

import torch  # isort: skip  # Load libtorch before importing native extensions.
import _qsa_sm75_sparse as qsa
import _qwen4_sm75_decode as gdn
import _qwen4_sm75_gdn_tail as gdn_tail
import _qwen4_sm75_qsa_tail as qsa_tail


def rand(*shape):
    return torch.randn(*shape, dtype=torch.float16, device="cuda") * 0.25


def ints(data):
    return torch.tensor(data, dtype=torch.int32, device="cuda")


def check_gdn(state_dtype):
    h, hv = 2, 4
    width = (2 * h + hv) * 128
    qkv, z = rand(8, width + hv * 128).split([width, hv * 128], dim=1)
    a, b = rand(8, 2 * hv).chunk(2, dim=1)
    A_log, dt = rand(hv).float(), rand(hv).float()
    history = rand(9, width, 10)
    state = rand(9, hv, 128, 128).to(state_dtype)
    ref_history, ref_state = history.clone(), state.clone()
    out = rand(8, hv, 128)
    ref = torch.empty_like(out)
    slots, cu = ints([list(range(1, 9))]), ints([0, 8])
    previous, depth = ints([1]), ints([8])
    inputs = qkv, a, b, A_log, dt
    meta = cu, slots, previous, h, hv, 128**-0.5, 8
    weights = rand(width, 4), None, slots, z, rand(128), 1e-6, True

    def short():
        gdn_tail.sm75_gdn_verify(
            *inputs, state, out, *meta, history, *weights, active=depth
        )

    short()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        short()
    state.copy_(ref_state)
    history.copy_(ref_history)

    # A rejection may roll back to any valid output of the preceding step.
    for acc, m in [(1, 8), (8, 2), (2, 4), (3, 7), (1, 3), (3, 6), (4, 5), (5, 8)]:
        previous.fill_(acc)
        depth.fill_(m)
        for x in (qkv, z, a, b):
            x.normal_(0.0, 0.25)
        before = state.clone(), history.clone()
        gdn.sm75_gdn_verify(*inputs, ref_state, ref, *meta, ref_history, *weights)
        graph.replay()
        assert torch.equal(out[:m], ref[:m]), (acc, m, "GDN")
        assert torch.count_nonzero(out[m:]) == 0
        assert torch.equal(state[: m + 1], ref_state[: m + 1])
        assert torch.equal(state[m + 1 :], before[0][m + 1 :])
        # The next conv reads three values starting at previous_accept - 1.
        assert torch.equal(history[..., : m + 2], ref_history[..., : m + 2])
        assert torch.equal(history[..., m + 2 :], before[1][..., m + 2 :])


def check_qsa():
    depth = ints([8])
    page, topk = 4032, 2048
    table = ints([[1, 0]])
    keys, vals = rand(page * 2, 1, 256), rand(page * 2, 1, 256)
    cache = torch.zeros(2, page, 1, 288, device="cuda", dtype=torch.uint8)
    qsa.qsa_q4bms_encode_sm75(keys, vals, cache, torch.arange(page * 2, device="cuda"))
    idx = torch.randint(page * 2, (8, topk + 1), device="cuda", dtype=torch.int32)
    idx[:, -1] = ints([topk, 1, 15, 16, 17, 0, topk - 1, topk])
    q = rand(8, 8, 256)
    args = q, cache, idx, table, ints([0] * 8), rand(*q.shape)
    out, ref = torch.empty_like(q), torch.empty_like(q)
    scale = q.shape[2] ** -0.5
    qsa.qsa_sparse_paged_attention_decode_q4bms_sm75(*args, ref, scale)
    assert torch.isfinite(ref).all() and torch.count_nonzero(ref) > 0

    visible = ints([0, 15, 16, 17, page - 1, page, page + 1, page * 2])
    original = visible.clone()
    adjusted = torch.empty_like(visible)
    fp8 = rand(2, page, 1, 128).to(torch.float8_e4m3fn).view(torch.uint8)
    inputs = rand(8, 4, 128), fp8, table, visible
    ref_logits = torch.full((8, 2 * page), -torch.inf, device="cuda")
    logits = torch.empty_like(ref_logits)
    qsa.qsa_indexer_decode_fp8_sm75(*inputs, ref_logits, 8)

    def short():
        qsa_tail.qsa_sparse_paged_attention_decode_q4bms_sm75(*args, out, scale, depth)
        qsa_tail.qsa_indexer_decode_fp8_sm75(*inputs, logits, 8, depth, adjusted)

    short()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        short()

    for m in (8, 2, 4, 7, 3, 6, 5, 8):
        logits.fill_(-torch.inf)
        out.fill_(torch.nan)
        depth.fill_(m)
        graph.replay()
        assert torch.equal(out[:m], ref[:m]), (m, "attention")
        assert torch.count_nonzero(out[m:]) == 0
        assert torch.equal(logits[:m], ref_logits[:m]), (m, "indexer")
        assert torch.isneginf(logits[m:]).all()
        assert torch.equal(visible, original)
        assert torch.equal(adjusted[:m], original[:m])
        assert torch.count_nonzero(adjusted[m:]) == 0


if __name__ == "__main__":
    torch.manual_seed(14)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        check_gdn(torch.float32)
        check_gdn(torch.float16)
        print("PASS captured GDN outputs, SSM slots and conv rollback")
        check_qsa()
        print("PASS captured Q4-BMS split/merge and FP8 indexer, K7 depths 2..8")
