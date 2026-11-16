# AirVLN microbatch comparison

Run two isolated short training jobs from the **same** saved native8 LoRA
checkpoint. The runner refuses busy GPUs and never pauses or resumes an existing
training job. Both cases use the full collected-data manifest, seed/data seed 42,
LoRA rank 16/alpha 32, BF16 with FP32 trainable weights, recent4 history, gradient
checkpointing, zero data workers and step-level numerical checks.

```bash
conda activate navila
cd /mnt/sdc/weiguanzhao/Navila-W-Codex
python scripts/train/benchmark_airvln_batches.py \
  --checkpoint /mnt/sdb/weiguanzhao/navila-airvln-collected-lora-fresh/checkpoint-31000 \
  --output /mnt/sdb/weiguanzhao/airvln_benchmarks/my-new-comparison \
  --devices 0 --steps 40 --warmup 10
```

Use a new output directory for every comparison. The two cases are batch 1 /
accumulation 8 and batch 2 / accumulation 4. Each processes 320 sample positions
per GPU, including timing warmup, with the same seeded sample order. Optimizer
and scheduler states are new in each case; source adapters/navigation weights
are loaded read-only. These are throughput probes, not continuation checkpoints
or accuracy/convergence experiments. Intermediate evaluation and saving are
disabled; the existing final compact model export remains outside the measured
window. AirVLN final evaluation now also respects `--do_eval False`.

The first 10 optimizer updates warm up execution. Updates 11–40 are timed using
the memory recorder's monotonic timestamps, with a CUDA synchronization fence at
each milestone. Setup, loading, warmup and final export are excluded. Results
include seconds/update, samples/second, and CUDA peak allocated/reserved GiB
through the training milestones. Memory peaks include initialization and warmup,
so they describe the process envelope rather than only the timed window.
The synchronization fence is opt-in (`OPENFLY_BENCHMARK_SYNC=1`) and is not
enabled in ordinary training. Both cases include the same diagnostic overhead.

Each case saves `benchmark_config.json`, `benchmark_result.json`, `console.log`,
dataset manifest hashes and per-rank memory JSONL files. The comparison root
contains `summary.json` and `batch2_speedup` (baseline time / batch-2 time).
An OOM or incomplete run is marked failed and never assigned successful
throughput. Timeout/interruption terminates only the benchmark's process group.
The default timeout is 900 seconds per case.

With one idle GPU, the global batch is **8** in both cases. A three-GPU rerun
(`--devices 1,2,3`) has global batch **24** and requires all three GPUs idle.
Single-GPU results compare local computation and memory; they do not measure
three-GPU communication or predict an identical DDP speedup. Concurrent work on
other GPUs may still contend for host CPU, storage and PCIe bandwidth. Repeat a
close comparison under stable conditions before changing a long-running job.

## Observed run: November 16, 2026

Output: `/mnt/sdb/weiguanzhao/airvln_benchmarks/batch-comparison-20261116-01/`.
GPU 0 was an idle RTX A6000 (49140 MiB reported); the existing production job
continued on GPUs 1,2,3. Both cases completed 40 updates from checkpoint-31000,
with 30 measured updates after warmup. Dataset manifest hashes matched.

| Configuration | Seconds/update | Samples/second | Peak allocated GiB | Peak reserved GiB |
| --- | ---: | ---: | ---: | ---: |
| Batch 1, accumulation 8 | 6.7801 | 1.1799 | 18.69 | 30.77 |
| Batch 2, accumulation 4 | 6.5544 | 1.2206 | 19.53 | 30.58 |

Batch 2 increased measured throughput by 3.44% (1.0344x) and reduced update time
by 3.33%. Neither case encountered OOM. The measured benefit is small and does
not establish an equal improvement under three-GPU DDP. These 320 sample
positions per case also do not establish full-dataset peak memory safety for
long instructions. The observed allocated-memory peaks provide a better basis
for another controlled checkpointing-memory tradeoff experiment than reserved
memory alone; that experiment has not been run.

The runner also supports `--comparison history --history-grid-size 6`, fixing
batch/accumulation at 1/8 and comparing unpooled history against per-frame spatial
pooling. See [history pooling](airvln_history_pooling.md) for configuration,
checkpoint inheritance, and a controlled adaptation experiment.
