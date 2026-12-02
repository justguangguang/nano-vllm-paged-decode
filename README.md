# nano-vLLM 小批量 Decode 算子优化

基于 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)，在单卡 RTX 3090 上优化 Qwen3-0.6B 的解码路径。实现了 Triton Paged Split-KV Attention，以及 Q/K 逐头 RMSNorm、RoPE 和分页 KV 写入融合。

## 实现

- **Paged Split-KV Attention**：按历史 KV 序列分段并行计算，支持 GQA 和分页 KV Cache。各段执行 online softmax，再根据局部 log-sum-exp 合并输出。
- **Decode 预处理融合**：从打包的 QKV 投影结果出发，在一个 Triton kernel 内完成 Q/K 逐头 RMSNorm 和 RoPE，输出旋转后的 Q，并将旋转后的 K 与原始 V 直接写入目标缓存槽。

## 性能结果

实测环境为 RTX 3090 24 GB、PyTorch 2.5.1+cu124、FlashAttention 2.7.4.post1。整机测试使用 Qwen3-0.6B、固定四并发、每个请求输入 512 token、生成 64 token。TPOT 统计首 token 之后平均每生成一个 token 的耗时，再对每个配置的 9 轮结果取中位数。

| 对照 | 正序测量（ms/token） | 反序测量（ms/token） | TPOT 降幅 |
|---|---:|---:|---:|
| 默认 FlashAttention → Triton Split-KV 8 段 | 3.6005 → 3.2340 | 3.5595 → 3.2839 | **7.74%～10.18%** |
| 固定 Triton Split-KV 8 段，关闭 → 开启预处理融合 | 3.2149 → 3.1054 | 3.3020 → 3.1375 | **3.41%～4.98%** |

表中箭头统一表示基线到优化版。正反两次测量各自使用同一输入种子比较两个版本，并交换运行顺序。

单层微基准中，`B=1、KV 长度=512` 时，8 段 Split-KV 相比默认 FlashAttention 从 24.668 μs 降至 13.824 μs，约 **1.78×**。BF16、`B=4` 时，图内展开计时测得预处理链从 7.291 μs 降至 2.273 μs，约 **3.21×**。

[Split-KV 数据](benchmarks/results/split_kv/) · [预处理融合数据](benchmarks/results/decode_prep/) · [GQA 复用消融](benchmarks/results/gqa_ablation/)

GQA 组内 KV 复用在本次 12 组同分段数对照中未观察到稳定提速，作为消融实验保留。上述整机结果采用原 Split-KV 实现。

## 复现

在已有 CUDA 版 PyTorch、Triton 和匹配的 FlashAttention 环境里，从仓库根目录运行。项目依赖见 [pyproject.toml](pyproject.toml)。

```bash
export CUDA_VISIBLE_DEVICES=0

python benchmarks/check_paged_decode.py

python benchmarks/bench_paged_decode_ab.py \
  --mode graph --table-layouts fixed --gqa-reuse \
  --batch-sizes 1 4 --context-lengths 512 4096 \
  --splits 8 16 32 --out results/paged_decode_ab.csv

python benchmarks/bench_decode_prep_unrolled.py \
  --batch-sizes 1 4 16 --samples 15 \
  --out results/decode_prep_unrolled.csv
```

整机对照使用本地 Qwen3-0.6B 权重。复测时交换同一组对照的运行顺序，并使用新的输出文件名。

```bash
export MODEL=/path/to/Qwen3-0.6B

common=(--model "$MODEL" --batch 4 --prompt-len 512 --output-len 64 --repeats 9 --seed 19)

python benchmarks/bench_paged_decode_engine.py "${common[@]}" \
  --backend flash_attn --out results/engine_fa.csv

python benchmarks/bench_paged_decode_engine.py "${common[@]}" \
  --backend triton --splits 8 --out results/engine_split_kv.csv

python benchmarks/bench_paged_decode_engine.py "${common[@]}" \
  --backend triton --splits 8 --fuse-decode-prep \
  --out results/engine_split_kv_fused.csv
```

## 上游与许可证

项目基于 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)，保留上游 Git 历史和 [MIT 许可证](LICENSE)。
