"""Compare the nano-vLLM FlashAttention and Triton paged decode backends.

Run in the existing nano-vLLM Python environment. The script generates one
layer's inputs and uses the same read-only attention call as Attention.forward
after the engine has appended the current K/V. No model weights are required.
Timing quantiles are across sample means. Each sample repeats the same inputs.
"""

import argparse
import csv
import math
import random
import statistics
import sys
from functools import partial
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--context-lengths", type=int, nargs="+", default=[512, 2048, 4096])
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--mode", choices=("graph", "eager"), default="graph")
    parser.add_argument(
        "--table-layouts",
        nargs="+",
        choices=("nano", "fixed", "tight"),
        default=["nano"],
        help="nano uses fixed in graph mode and tight in eager mode",
    )
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8, 16],
                        help="requested split counts to compare with the default call")
    parser.add_argument("--mixed", action="store_true",
                        help="give one request the target context and the others one eighth")
    parser.add_argument("--gqa-reuse", action="store_true",
                        help="also benchmark two query heads sharing each loaded KV tile")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("nano_paged_decode_ab.csv"))
    args = parser.parse_args()

    if any(not 1 <= size <= 512 for size in args.batch_sizes):
        parser.error("batch sizes must be between 1 and 512")
    if any(not 1 <= length <= args.max_model_len for length in args.context_lengths):
        parser.error("context lengths must be positive and no greater than --max-model-len")
    if args.block_size <= 0 or args.block_size % 256:
        parser.error("--block-size must be a positive multiple of 256")
    if args.num_kv_heads <= 0 or args.num_heads <= 0 or args.num_heads % args.num_kv_heads:
        parser.error("--num-kv-heads must divide --num-heads")
    if args.gqa_reuse and (args.num_heads // args.num_kv_heads) % 2:
        parser.error("--gqa-reuse requires an even number of Q heads per KV head")
    if not 8 <= args.head_dim <= 256 or args.head_dim % 8:
        parser.error("--head-dim must be a multiple of 8 between 8 and 256")
    if any(not 0 <= splits <= 128 for splits in args.splits):
        parser.error("split counts must be between 0 and 128")
    if min(args.warmup, args.iters, args.samples) < 1:
        parser.error("--warmup, --iters and --samples must be positive")
    return args


def graph_batch_size(size):
    for bucket in (1, 2, 4, 8):
        if size <= bucket:
            return bucket
    return (size + 15) // 16 * 16


def make_page_table(lengths, block_size, width, seed):
    counts = [(length + block_size - 1) // block_size for length in lengths]
    if any(count > width for count in counts):
        raise ValueError("page table is too narrow for the context lengths")
    # Reserve block 0 for unused entries and shuffle the physical data pages.
    pages = list(range(1, sum(counts) + 1))
    random.Random(seed).shuffle(pages)
    offsets = 0
    rows = []
    for count in counts:
        rows.append(pages[offsets:offsets + count] + [0] * (width - count))
        offsets += count
    return rows, len(pages) + 1


def reference_output(torch, q, k_cache, v_cache, table, lengths, block_size, scale):
    """Gather logical KV and compute independent FP32 grouped-query attention."""
    outputs = []
    num_kv_heads = k_cache.size(2)
    for row, length in enumerate(lengths):
        tokens = torch.arange(length, device=q.device)
        pages = table[row, tokens // block_size].long()
        slots = tokens % block_size
        keys = k_cache[pages, slots].float().transpose(0, 1)
        values = v_cache[pages, slots].float().transpose(0, 1)
        query = q[row, 0].float().reshape(num_kv_heads, -1, q.size(-1))
        scores = (query @ keys.transpose(-1, -2)) * scale
        outputs.append((scores.softmax(dim=-1) @ values).reshape_as(q[row, 0]))
    return torch.stack(outputs)


def prepare_operation(torch, operation, warmup, mode):
    if mode == "eager":
        for _ in range(warmup - 1):
            operation()
        return operation, operation()

    stream = torch.cuda.Stream()
    current = torch.cuda.current_stream()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            operation()
    current.wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = operation()

    def replay():
        graph.replay()
        return output

    return replay, replay()


def benchmark_case(torch, flash_decode, args, batch, context_length):
    from nanovllm.layers.paged_decode import triton_decode

    launch_batch = graph_batch_size(batch) if args.mode == "graph" else batch
    shorter = max(1, context_length // 8) if args.mixed else context_length
    active_lengths = [context_length] + [shorter] * (batch - 1)
    lengths = active_lengths + [0] * (launch_batch - batch)
    full_width = (args.max_model_len + args.block_size - 1) // args.block_size
    tight_width = (context_length + args.block_size - 1) // args.block_size
    rows, num_blocks = make_page_table(lengths, args.block_size, full_width, args.seed)
    device = torch.device("cuda")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    generator = torch.Generator(device=device).manual_seed(args.seed)
    q = torch.randn((launch_batch, 1, args.num_heads, args.head_dim),
                    device=device, dtype=dtype, generator=generator)
    cache_shape = (num_blocks, args.block_size, args.num_kv_heads, args.head_dim)
    k_cache = torch.randn(cache_shape, device=device, dtype=dtype, generator=generator)
    v_cache = torch.randn(cache_shape, device=device, dtype=dtype, generator=generator)
    full_table = torch.tensor(rows, device=device, dtype=torch.int32)
    context_lens = torch.tensor(lengths, device=device, dtype=torch.int32)
    scale = 1.0 / math.sqrt(args.head_dim)
    reference = reference_output(
        torch, q, k_cache, v_cache, full_table, active_lengths, args.block_size, scale
    )

    nano_layout = "fixed" if args.mode == "graph" else "tight"
    layouts = dict.fromkeys(nano_layout if name == "nano" else name for name in args.table_layouts)
    split_counts = dict.fromkeys([0, *args.splits])
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    results = []
    for layout in layouts:
        width = full_width if layout == "fixed" else tight_width
        table = full_table[:, :width].contiguous()
        variants = []
        operations = {}
        for splits in split_counts:
            kwargs = {"num_splits": splits} if splits else {}
            operations[f"fa_{splits or 'auto'}"] = partial(
                flash_decode, q, k_cache, v_cache, cache_seqlens=context_lens,
                block_table=table, softmax_scale=scale, causal=True, **kwargs,
            )
            if splits:
                operations[f"triton_{splits}"] = partial(
                    triton_decode, q[:, 0], k_cache, v_cache, table, context_lens, scale, splits,
                )
                if args.gqa_reuse:
                    operations[f"triton_gqa_{splits}"] = partial(
                        operations[f"triton_{splits}"], reuse_kv=True,
                    )
        for name, operation in operations.items():
            measured, output = prepare_operation(torch, operation, args.warmup, args.mode)
            actual = output[:batch, 0].float()
            atol = 5e-3 if args.dtype == "bf16" else 1e-3
            try:
                torch.testing.assert_close(actual, reference, rtol=2e-2, atol=atol)
            except AssertionError as error:
                raise AssertionError(
                    f"FP32 check failed for batch={batch}, context={context_length}, "
                    f"layout={layout}, implementation={name}"
                ) from error
            error = (actual - reference).abs().max().item()
            variants.append((name, measured, error, []))

        for sample in range(args.samples):
            # Rotate the measurement order so that auto does not always run first.
            order = sample % len(variants)
            for _, measured, _, samples in variants[order:] + variants[:order]:
                start.record()
                for _ in range(args.iters):
                    measured()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) * 1000 / args.iters)

        medians = {name: statistics.median(samples) for name, _, _, samples in variants}
        auto_median = medians["fa_auto"]
        for name, _, error, samples in variants:
            median = medians[name]
            same_split_speedup = None
            if name.startswith("triton_gqa_"):
                same_split_speedup = round(medians[name.replace("triton_gqa_", "triton_", 1)] / median, 5)
            results.append({
                "mode": args.mode,
                "dtype": args.dtype,
                "active_batch": batch,
                "launch_batch": launch_batch,
                "context_lens": ",".join(map(str, active_lengths)),
                "min_context": min(active_lengths),
                "max_context": context_length,
                "table_layout": layout,
                "table_pages": width,
                "block_size": args.block_size,
                "num_heads": args.num_heads,
                "num_kv_heads": args.num_kv_heads,
                "head_dim": args.head_dim,
                "implementation": name,
                "median_us": round(median, 4),
                "p95_us": round(sorted(samples)[math.ceil(0.95 * len(samples)) - 1], 4),
                "speedup_vs_auto": round(auto_median / median, 5),
                "speedup_vs_triton_same_splits": same_split_speedup,
                "max_abs_error_fp32": error,
            })
    return results


def main():
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        import torch
        import flash_attn
        from flash_attn import flash_attn_with_kvcache
    except (ImportError, OSError) as error:
        raise SystemExit(f"Run in the nano-vLLM environment with working PyTorch and FlashAttention: {error}")
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark needs a CUDA GPU.")
    torch.set_float32_matmul_precision("highest")
    metadata = {
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "flash_attn_version": getattr(flash_attn, "__version__", "unknown"),
        "cuda_version": torch.version.cuda,
        "max_model_len": args.max_model_len,
        "samples": args.samples,
        "iters": args.iters,
        "warmup": args.warmup,
        "seed": args.seed,
    }
    print(f"{metadata['gpu']} | torch {metadata['torch_version']} | flash-attn {metadata['flash_attn_version']}")
    rows = []
    with torch.inference_mode():
        for batch in args.batch_sizes:
            for context in args.context_lengths:
                case = benchmark_case(torch, flash_attn_with_kvcache, args, batch, context)
                for row in case:
                    print(
                        f"B={batch:<3} L={context:<5} {row['mode']:<5} "
                        f"{row['table_layout']:<5} pages={row['table_pages']:<3} "
                        f"impl={row['implementation']:<10} "
                        f"P50={row['median_us']:>8.3f} us "
                        f"vs auto={row['speedup_vs_auto']:.3f}x",
                        flush=True,
                    )
                    rows.append({**metadata, **row})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
