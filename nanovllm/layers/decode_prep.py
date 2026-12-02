"""Qwen3 decode Q/K head norm, NeoX RoPE and paged cache append."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare(
    QKV,
    POS,
    COS_SIN,
    WQ,
    WK,
    SLOTS,
    OUT,
    KC,
    VC,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    ROW: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    half = tl.arange(0, D // 2)
    src = QKV + row * ROW + head * D
    x = tl.load(src + half).to(tl.float32)
    y = tl.load(src + half + D // 2).to(tl.float32)
    inv = tl.rsqrt((tl.sum(x * x, 0) + tl.sum(y * y, 0)) / D + EPS)
    if head < HQ:
        weight = WQ
    else:
        weight = WK
    dtype: tl.constexpr = QKV.dtype.element_ty
    # Match the dtype boundaries between RMSNorm and RoPE.
    a = (
        ((x * inv).to(dtype).to(tl.float32) * tl.load(weight + half).to(tl.float32))
        .to(dtype)
        .to(tl.float32)
    )
    b = (
        ((y * inv).to(dtype).to(tl.float32) * tl.load(weight + half + D // 2).to(tl.float32))
        .to(dtype)
        .to(tl.float32)
    )
    pos = tl.load(POS + row)
    cos = tl.load(COS_SIN + pos * D + half).to(tl.float32)
    sin = tl.load(COS_SIN + pos * D + half + D // 2).to(tl.float32)
    low = a * cos - b * sin
    high = b * cos + a * sin
    if head < HQ:
        dst = OUT + (row * HQ + head) * D
        tl.store(dst + half, low)
        tl.store(dst + half + D // 2, high)
    else:
        slot = tl.load(SLOTS + row).to(tl.int64)
        if slot >= 0:
            offset = (slot * HKV + head - HQ) * D
            tl.store(KC + offset + half, low)
            tl.store(KC + offset + half + D // 2, high)
            v = src + HKV * D
            tl.store(VC + offset + half, tl.load(v + half))
            tl.store(VC + offset + half + D // 2, tl.load(v + half + D // 2))


def fused_decode_prep(qkv, positions, cos_sin, wq, wk, eps, slots, kc, vc):
    rows = qkv.size(0)
    _, _, kv_heads, dim = kc.shape
    heads = qkv.size(1) // dim - 2 * kv_heads
    if dim != 128 or heads <= 0 or qkv.size(1) != (heads + 2 * kv_heads) * dim:
        raise ValueError("Expected packed Qwen3 QKV with head dimension 128")
    if qkv.dtype not in (torch.bfloat16, torch.float16) or qkv.stride(-1) != 1:
        raise ValueError("Expected FP16/BF16 QKV with contiguous head dimensions")
    if (
        kc.shape != vc.shape
        or kc.dtype != qkv.dtype
        or vc.dtype != qkv.dtype
        or not kc.is_contiguous()
        or not vc.is_contiguous()
    ):
        raise ValueError("Expected matching contiguous [page, token, head, dim] caches")
    if (
        cos_sin.shape[1:] != (1, dim)
        or not cos_sin.is_contiguous()
        or positions.numel() != rows
        or slots.numel() != rows
        or not positions.is_contiguous()
        or not slots.is_contiguous()
        or any(w.numel() != dim or not w.is_contiguous() for w in (wq, wk))
    ):
        raise ValueError("Unexpected Q/K norm, RoPE or slot metadata layout")
    out = torch.empty((rows, heads, dim), device=qkv.device, dtype=qkv.dtype)
    _prepare[(rows, heads + kv_heads)](
        qkv,
        positions,
        cos_sin,
        wq,
        wk,
        slots,
        out,
        kc,
        vc,
        heads,
        kv_heads,
        dim,
        qkv.stride(0),
        eps,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out
