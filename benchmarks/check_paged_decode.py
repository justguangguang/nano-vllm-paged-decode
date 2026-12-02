"""Check paged decode on a GPU, or on CPU with TRITON_INTERPRET=1."""
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nanovllm" / "layers"))
from paged_decode import triton_decode


def check_case(device, dtype, heads, kv_heads, splits):
    batch, width, page_size, dim = 4, 3, 256, 128
    q = torch.randn(batch, heads + 2, dim, device=device, dtype=dtype)[:, :heads]
    shape = (batch * width, page_size, kv_heads, dim)
    k = torch.randn(shape, device=device, dtype=dtype)
    v = torch.randn_like(k)
    table = torch.randperm(batch * width, device=device, dtype=torch.int32).reshape(batch, width)
    lengths = torch.zeros(batch, device=device, dtype=torch.int32)
    scale = dim ** -0.5

    captured = []
    if device == "cuda":
        lengths.fill_(257)
        for reuse_kv in (False, True):
            triton_decode(q, k, v, table, lengths, scale, splits, reuse_kv=reuse_kv)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = triton_decode(q, k, v, table, lengths, scale, splits, reuse_kv=reuse_kv)
            captured.append((graph, out))

    for sequence_lengths in ([257, 1, 0, 255], [513, 256, 33, 0]):
        lengths.copy_(torch.tensor(sequence_lengths, device=device, dtype=torch.int32))
        expected = torch.zeros(batch, heads, dim, device=device, dtype=torch.float32)
        for row, length in enumerate(sequence_lengths):
            if length:
                ids = table[row, : (length + page_size - 1) // page_size].long()
                keys = k[ids].flatten(0, 1)[:length].float().repeat_interleave(heads // kv_heads, dim=1)
                values = v[ids].flatten(0, 1)[:length].float().repeat_interleave(heads // kv_heads, dim=1)
                scores = torch.einsum("hd,lhd->hl", q[row].float(), keys) * scale
                expected[row] = torch.einsum("hl,lhd->hd", scores.softmax(-1), values)
        for i, reuse_kv in enumerate((False, True)):
            if device == "cuda":
                graph, out = captured[i]
                graph.replay()
            else:
                out = triton_decode(q, k, v, table, lengths, scale, splits, reuse_kv=reuse_kv)
            torch.testing.assert_close(out[:, 0].float(), expected, rtol=.02,
                                       atol=.005 if dtype == torch.bfloat16 else .001)
            assert torch.isfinite(out).all()


if __name__ == "__main__":
    interpreting = os.environ.get("TRITON_INTERPRET") == "1"
    device = "cpu" if interpreting else "cuda"
    torch.manual_seed(19)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    for dtype in (torch.float16, torch.bfloat16):
        for heads, kv_heads in ((16, 8), (12, 2), (16, 2)):
            for splits in (1, 3, 8):
                check_case(device, dtype, heads, kv_heads, splits)
        print(f"PASS {device} {dtype}", flush=True)
