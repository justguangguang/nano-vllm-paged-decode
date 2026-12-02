"""Single-token attention over nano-vLLM's [page, slot, KV head, D] cache."""

import triton
import triton.language as tl


@triton.jit
def _update_attention(q, k, v, valid, scale, maximum, mass, accum):
    scores = tl.where(valid, tl.sum(k * q[None, :], axis=1) * scale, -float("inf"))
    new_max = tl.maximum(maximum, tl.max(scores, axis=0))
    old_weight = tl.exp(maximum - new_max)
    weights = tl.exp(scores - new_max)
    accum = accum * old_weight + tl.sum(weights[:, None] * v, axis=0)
    mass = mass * old_weight + tl.sum(weights, axis=0)
    return new_max, mass, accum


@triton.jit
def _store_attention(PART, LSE, index, dims, maximum, mass, accum,
                     D: tl.constexpr, SPLITS: tl.constexpr):
    safe_mass = tl.where(mass > 0, mass, 1.)
    tl.store(PART + index * D + dims, accum / safe_mass, dims < D)
    if SPLITS > 1:
        tl.store(LSE + index, maximum + tl.log(safe_mass))


@triton.jit
def _decode(Q, K, V, TABLE, LENGTHS, PART, LSE, scale,
            Q_ROW: tl.constexpr, Q_HEAD: tl.constexpr, TABLE_ROW: tl.constexpr,
            HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
            PAGE: tl.constexpr, SPLITS: tl.constexpr, TILE: tl.constexpr,
            BD: tl.constexpr, HEADS_PER_PROGRAM: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1) * HEADS_PER_PROGRAM
    split = tl.program_id(2)
    length = tl.load(LENGTHS + row)
    tiles = tl.cdiv(length, TILE)
    # Divide the actual sequence length, including during CUDA Graph replay.
    first = tiles * split // SPLITS
    last = tiles * (split + 1) // SPLITS
    dims = tl.arange(0, BD)
    lanes = tl.arange(0, TILE)
    q = tl.load(Q + row * Q_ROW + head * Q_HEAD + dims, dims < D, 0).to(tl.float32)
    kv_head = head // (HQ // HKV)
    maximum = -float("inf")
    mass = 0.0
    accum = tl.full((BD,), 0, tl.float32)
    if HEADS_PER_PROGRAM == 2:
        q_next = tl.load(Q + row * Q_ROW + (head + 1) * Q_HEAD + dims, dims < D, 0).to(tl.float32)
        next_maximum = -float("inf")
        next_mass = 0.0
        next_accum = tl.full((BD,), 0, tl.float32)
    for tile in range(first, last):
        begin = tile * TILE
        # PAGE is divisible by TILE, so the entire tile uses one physical page.
        page = tl.load(TABLE + row * TABLE_ROW + begin // PAGE).to(tl.int64)
        slot = begin % PAGE + lanes
        offsets = ((page * PAGE + slot) * HKV + kv_head)[:, None] * D + dims[None, :]
        valid = begin + lanes < length
        mask = valid[:, None] & (dims[None, :] < D)
        k = tl.load(K + offsets, mask, 0).to(tl.float32)
        v = tl.load(V + offsets, mask, 0).to(tl.float32)
        if HEADS_PER_PROGRAM == 2:
            # Both query heads belong to the same group and consume these same K/V tiles.
            maximum, mass, accum = _update_attention(q, k, v, valid, scale, maximum, mass, accum)
            next_maximum, next_mass, next_accum = _update_attention(
                q_next, k, v, valid, scale, next_maximum, next_mass, next_accum,
            )
        else:
            # Keep the per-head arithmetic as the reference for the benchmark.
            scores = tl.where(valid, tl.sum(k * q[None, :], axis=1) * scale, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(scores, axis=0))
            old_weight = tl.exp(maximum - new_max)
            weights = tl.exp(scores - new_max)
            accum = accum * old_weight + tl.sum(weights[:, None] * v, axis=0)
            mass = mass * old_weight + tl.sum(weights, axis=0)
            maximum = new_max
    index = (row * HQ + head) * SPLITS + split
    if HEADS_PER_PROGRAM == 2:
        _store_attention(PART, LSE, index, dims, maximum, mass, accum, D, SPLITS)
        _store_attention(PART, LSE, index + SPLITS, dims,
                         next_maximum, next_mass, next_accum, D, SPLITS)
    else:
        output = accum / tl.where(mass > 0, mass, 1.)
        tl.store(PART + index * D + dims, output, dims < D)
        if SPLITS > 1:
            tl.store(LSE + index, maximum + tl.log(tl.where(mass > 0, mass, 1.)))


@triton.jit
def _combine(PART, LSE, OUT, D: tl.constexpr, SPLITS: tl.constexpr,
             BS: tl.constexpr, BD: tl.constexpr):
    row_head = tl.program_id(0)
    splits = tl.arange(0, BS)
    dims = tl.arange(0, BD)
    indices = row_head * SPLITS + splits
    lse = tl.load(LSE + indices, splits < SPLITS, -float("inf"))
    maximum = tl.max(lse, axis=0)
    # Empty splits contribute zero, including when an entire graph row is padding.
    safe_max = tl.where(maximum == -float("inf"), 0., maximum)
    weights = tl.exp(lse - safe_max)
    parts = tl.load(PART + indices[:, None] * D + dims[None, :],
                    (splits[:, None] < SPLITS) & (dims[None, :] < D), 0.)
    mass = tl.sum(weights, axis=0)
    out = tl.sum(parts * weights[:, None], axis=0) / tl.where(mass > 0, mass, 1.)
    tl.store(OUT + row_head * D + dims, out, dims < D)


def triton_decode(q, k_cache, v_cache, table, lengths, scale, splits, *, reuse_kv=False):
    """Return [batch, 1, Q heads, D]. K/V already include this decode token."""
    import torch

    batch, heads, dim = q.shape
    _, page_size, kv_heads, _ = k_cache.shape
    tile = 32
    if page_size % tile or heads % kv_heads or not 1 <= dim <= 256:
        raise ValueError("Unsupported page size, head grouping or head dimension")
    if reuse_kv and (heads // kv_heads) % 2:
        raise ValueError("KV reuse requires an even number of Q heads per KV head")
    if q.stride(-1) != 1 or not k_cache.is_contiguous() or not v_cache.is_contiguous():
        raise ValueError("Expected contiguous KV caches and contiguous query head dimensions")
    if table.stride(-1) != 1 or not lengths.is_contiguous() or not 1 <= splits <= 128:
        raise ValueError("Invalid page metadata layout or split count")
    out = torch.empty((batch, 1, heads, dim), device=q.device, dtype=q.dtype)
    part = out
    lse = out
    if splits > 1:
        shape = (batch, heads, splits)
        part = torch.empty((*shape, dim), device=q.device, dtype=torch.float32)
        lse = torch.empty(shape, device=q.device, dtype=torch.float32)
    bd = triton.next_power_of_2(dim)
    heads_per_program = 2 if reuse_kv else 1
    _decode[(batch, heads // heads_per_program, splits)](
        q, k_cache, v_cache, table, lengths, part, lse, scale,
        q.stride(0), q.stride(1), table.stride(0), heads, kv_heads, dim,
        page_size, splits, tile, bd, heads_per_program, num_warps=4,
    )
    if splits > 1:
        _combine[(batch * heads,)](part, lse, out, dim, splits,
                                   triton.next_power_of_2(splits), bd, num_warps=4)
    return out
