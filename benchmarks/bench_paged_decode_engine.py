"""Time offline, fixed-batch decode on the engine's normal add_request/step path."""
import argparse
import csv
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter


def trial(engine, prompts, params, synchronize):
    for prompt in prompts:
        engine.add_request(prompt, params)
    synchronize()
    outputs, count = engine.step()
    if count != sum(map(len, prompts)) or outputs:
        raise RuntimeError("Expected one full prefill step for fresh prompts")
    synchronize()
    start = perf_counter()
    for index in range(params.max_tokens - 1):
        outputs, count = engine.step()
        if count != -len(prompts) or (outputs and index < params.max_tokens - 2):
            raise RuntimeError("Batch changed during decode")
    synchronize()
    seconds = perf_counter() - start
    if (len(outputs) != len(prompts) or not engine.is_finished()
            or any(len(tokens) != params.max_tokens for _, tokens in outputs)):
        raise RuntimeError("Unexpected output count")
    return seconds * 1000 / (params.max_tokens - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", choices=("flash_attn", "triton", "triton_gqa"), required=True)
    parser.add_argument("--splits", type=int, default=1, help="Triton only")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--prompt-len", type=int, default=2048)
    parser.add_argument("--fuse-decode-prep", action="store_true")
    parser.add_argument("--output-len", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if (not 1 <= a.batch <= 512 or a.prompt_len < 1 or a.output_len < 2
            or a.prompt_len + a.output_len > a.max_model_len or a.repeats < 1):
        parser.error("Invalid batch, length or repeat count")
    if a.backend == "flash_attn" and a.splits != 1:
        parser.error("Use the default --splits with flash_attn (library automatic mode)")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from nanovllm import LLM, SamplingParams

    engine = LLM(a.model, max_model_len=a.max_model_len, fuse_decode_prep=a.fuse_decode_prep,
                 max_num_seqs=max(16, ((a.batch + 15) // 16) * 16),
                 max_num_batched_tokens=max(a.max_model_len, a.batch * a.prompt_len),
                 decode_attention_backend=a.backend, decode_kv_splits=a.splits)
    params = SamplingParams(max_tokens=a.output_len, ignore_eos=True)
    vocab = engine.model_runner.config.hf_config.vocab_size
    rows = []
    for run in range(a.repeats + 1):
        # Fresh inputs each trial avoid reusing previous prompts through prefix caching.
        rng = random.Random(a.seed + run)
        prompts = [rng.choices(range(vocab), k=a.prompt_len) for _ in range(a.batch)]
        torch.manual_seed(a.seed + run)
        tpot = trial(engine, prompts, params, torch.cuda.synchronize)
        if run:
            rows.append(dict(run=run, backend=a.backend, splits="auto" if a.backend == "flash_attn" else a.splits,
                             batch=a.batch, prompt_len=a.prompt_len, output_len=a.output_len,
                             tpot_ms=tpot, decode_tokens_per_s=1000 * a.batch / tpot,
                             fuse_decode_prep=a.fuse_decode_prep, gpu=torch.cuda.get_device_name(), model=a.model, seed=a.seed))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Median fixed-batch TPOT: {median(row['tpot_ms'] for row in rows):.4f} ms")


if __name__ == "__main__":
    main()
