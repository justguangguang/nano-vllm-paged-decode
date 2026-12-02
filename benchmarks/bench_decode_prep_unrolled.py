"""Check Q and both caches, and time the QKV-to-cache path under CUDA Graph."""

import argparse
import csv
import os
import sys
from pathlib import Path
from statistics import median

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nanovllm/layers"))
from decode_prep import fused_decode_prep


def check_and_measure(batch, dtype, device, samples):
    hq, hkv, dim, page, eps = 16, 8, 128, 256, 1e-6
    pages = max(3, batch + 2)
    qkv = torch.randn(batch, (hq + 2 * hkv) * dim, device=device, dtype=dtype)
    weights = [torch.randn(dim, device=device, dtype=dtype) for _ in range(2)]
    # Use the engine's full-dimensional NeoX cos||sin table format.
    inv = 10000 ** (-torch.arange(0, dim, 2, device=device).float() / dim)
    angles = torch.arange(4096, device=device)[:, None] * inv
    table = torch.cat((angles.cos(), angles.sin()), -1).unsqueeze(1)
    positions = torch.arange(batch, device=device, dtype=torch.long) + 511
    slots = torch.arange(batch, device=device, dtype=torch.int32) * page + 255
    shape = (pages, page, hkv, dim)
    kc = torch.full(shape, -7, device=device, dtype=dtype)
    vc = torch.full_like(kc, 9)

    def fused():
        return fused_decode_prep(qkv, positions, table, *weights, eps, slots, kc, vc)

    def reference():
        q, k, v = [
            x.reshape(batch, -1, dim) for x in qkv.split([hq * dim, hkv * dim, hkv * dim], -1)
        ]
        cos, sin = table[positions].chunk(2, -1)

        def transform(x, w):
            x = x.float()
            norm = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).to(dtype)
            a, b = (norm * w).float().chunk(2, -1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(dtype)

        return transform(q, weights[0]), transform(k, weights[1]), v

    def capture(call, copies=1):
        call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(copies):
                out = call()
        return graph, out

    cuda = device == "cuda"
    graph, out = capture(fused) if cuda else (None, None)
    for shifted in (False, True):
        if shifted:
            positions.add_(1)
            slots.add_(1)
            if batch > 1:
                slots[-1] = -1
        kc.fill_(-7)
        vc.fill_(9)
        if cuda:
            graph.replay()
        else:
            out = fused()
        eq, ek, ev = reference()
        valid = slots >= 0
        indices = slots[valid].long()
        refk, refv = torch.full_like(kc, -7), torch.full_like(vc, 9)
        refk.view(-1, hkv, dim)[indices] = ek[valid]
        refv.view(-1, hkv, dim)[indices] = ev[valid]
        # Check untouched slots exactly; compare transformed values at dtype precision.
        untouched = torch.ones(pages * page, device=device, dtype=torch.bool)
        untouched[indices] = False
        assert (kc.view(-1, hkv, dim)[untouched] == -7).all()
        tol = 0.035 if dtype == torch.bfloat16 else 0.004
        torch.testing.assert_close(out, eq, rtol=tol, atol=tol)
        torch.testing.assert_close(kc, refk, rtol=tol, atol=tol)
        torch.testing.assert_close(vc, refv, rtol=0, atol=0)
    print(f"PASS {device} {dtype} B={batch}", flush=True)
    if not cuda:
        return
    # Time all-active decode with the same slots, QKV, RoPE table and weights.
    sys.path.insert(0, str(ROOT))
    from nanovllm.layers.attention import store_kvcache
    from nanovllm.layers.layernorm import RMSNorm
    from nanovllm.layers.rotary_embedding import RotaryEmbedding

    slots.copy_(torch.arange(batch, device=device, dtype=torch.int32) * page + 256)
    norms = [RMSNorm(dim, eps).to(device=device, dtype=dtype) for _ in weights]
    for n, w in zip(norms, weights):
        n.weight.copy_(w)
    rope = RotaryEmbedding(dim, dim, 4096, 10000).to(device)
    rope.cos_sin_cache = table

    def original():
        q, k, v = [
            x.reshape(batch, -1, dim) for x in qkv.split([hq * dim, hkv * dim, hkv * dim], -1)
        ]
        q, k = rope(positions, norms[0](q), norms[1](k))
        store_kvcache(k, v, kc, vc, slots)
        return q

    original_graph, original_q = capture(original)
    original_graph.replay()
    base_q, base_k, base_v = original_q.clone(), kc.clone(), vc.clone()
    graph.replay()
    torch.testing.assert_close(out, base_q, rtol=tol, atol=tol)
    torch.testing.assert_close(kc, base_k, rtol=tol, atol=tol)
    torch.testing.assert_close(vc, base_v, rtol=0, atol=0)
    graphs = {name: capture(fn, 100)[0] for name, fn in (("original", original), ("fused", fused))}
    times = {name: [] for name in graphs}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i in range(samples):
        for name in list(graphs) if i % 2 == 0 else list(reversed(graphs)):
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end) * 10)
    a, b = (median(times[name]) for name in ("original", "fused"))
    print(f"B={batch} {dtype} original={a:.3f} us fused={b:.3f} us speedup={a / b:.3f}x")
    return dict(
        batch=batch,
        dtype=str(dtype),
        gpu=torch.cuda.get_device_name(),
        original_us=a,
        fused_us=b,
        speedup=a / b,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--out", type=Path, default=Path("results/decode_prep.csv"))
    args = parser.parse_args()
    if min(*args.batch_sizes, args.samples) < 1:
        parser.error("batch sizes and samples must be positive")
    device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
    torch.manual_seed(19)
    torch.set_num_threads(1)
    rows = []
    with torch.inference_mode():
        for dtype in (torch.float16, torch.bfloat16):
            for batch in args.batch_sizes:
                rows.append(check_and_measure(batch, dtype, device, args.samples))
    if device == "cuda":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
