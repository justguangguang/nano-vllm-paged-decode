"""Run from the patched nano-vLLM root, in the same environment as the original A/B."""
import argparse
import csv
import math
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_summary(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def checked_run(script, args):
    cmd = [sys.executable, str(script), *map(str, args)]
    print("Running", *cmd, flush=True)
    subprocess.run(cmd, check=True)


def confirm(script, out, model, batch, prompt, splits):
    results = []
    for order, names, seed in [
        ("AB", ("flash_attn", "triton"), 19),
        ("BA", ("triton", "flash_attn"), 1019),
    ]:
        medians = {}
        for backend in names:
            path = out / f"{order}_{backend}.csv"
            args = ["--model", model, "--backend", backend, "--batch", batch,
                    "--prompt-len", prompt, "--output-len", 64, "--seed", seed,
                    "--repeats", 9, "--out", path]
            if backend == "triton":
                args += ["--splits", splits]
            checked_run(script, args)
            rows = read_csv(path)
            if len(rows) != 9 or {int(r["run"]) for r in rows} != set(range(1, 10)):
                raise ValueError(f"Incomplete trials in {path}")
            values = [float(r["tpot_ms"]) for r in rows]
            if not all(math.isfinite(x) and x > 0 for x in values):
                raise ValueError(f"Invalid TPOT in {path}")
            medians[backend] = median(values)
        fa, triton = medians["flash_attn"], medians["triton"]
        gain = 100 * (1 - triton / fa)
        results.append(dict(order=order, seed=seed, batch=batch, prompt_len=prompt,
                            splits=splits, fa_ms=fa, triton_ms=triton, reduction_pct=gain))
        print(f"{order}: FA {fa:.4f} ms, Triton {triton:.4f} ms, reduction {gain:+.2f}%", flush=True)
        write_summary(out / "engine_summary.csv", results)


def sweep(script, out):
    path = out / "kernel_raw.csv"
    checked_run(script, ["--mode", "graph", "--table-layouts", "fixed",
                         "--batch-sizes", 1, 4, 16, "--context-lengths", 256, 512, 1024, 2048, 4096,
                         "--splits", 1, 2, 4, 8, 16, 32, "--out", path])
    groups = defaultdict(dict)
    for row in read_csv(path):
        key = int(row["active_batch"]), int(row["max_context"])
        groups[key][row["implementation"]] = float(row["median_us"])
    results = []
    for (batch, length), times in sorted(groups.items()):
        best = min((k for k in times if k.startswith("triton_")), key=times.get)
        best_fa = min((k for k in times if k.startswith("fa_")), key=times.get)
        results.append(dict(batch=batch, kv_len=length, best_triton=best, triton_us=times[best],
                            fa_auto_us=times["fa_auto"], speedup_vs_auto=times["fa_auto"]/times[best],
                            best_fa=best_fa, best_fa_us=times[best_fa]))
    write_summary(out / "kernel_summary.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["confirm", "sweep"])
    parser.add_argument("--model", default=os.environ.get("MODEL"))
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--splits", type=int, default=8)
    a = parser.parse_args()
    if a.stage == "confirm" and (not a.model or not Path(a.model).is_dir()):
        parser.error("Set MODEL or pass --model with a local model directory")
    name = "bench_paged_decode_engine.py" if a.stage == "confirm" else "bench_paged_decode_ab.py"
    script = Path("benchmarks") / name
    if not script.is_file():
        parser.error(f"Run from the patched nano-vLLM root (missing {script})")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = Path("results") / "paged_decode_phase2" / (a.stage + "_" + stamp)
    out.mkdir(parents=True)
    print("Results:", out, flush=True)
    if a.stage == "confirm":
        confirm(script, out, a.model, a.batch, a.prompt_len, a.splits)
    else:
        sweep(script, out)


if __name__ == "__main__":
    main()
