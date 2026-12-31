# Spatial pooling of history tokens

`history_output_grid_size` optionally compresses the history stream before the
LLM. All four 384×384 history frames still enter the original patch embedding and
causal HistoryMamba. After normalization/masking, each frame is spatially pooled
independently, then passed through the trainable history projector.

For the current 32-pixel patches:

| Setting | Tokens per history frame | Four-frame history | Current + history tokens |
| --- | ---: | ---: | ---: |
| `0` (disabled) | 12×12 = 144 | 576 | 772 |
| `6` | 6×6 = 36 | 144 | 340 |

The current-frame stream and text are unchanged. Invalid/padded frames remain
masked and are excluded from LLM input using the **output** patch count. Actual
history token counts are lower when fewer than four earlier frames are valid.
Pooling adds no parameters, retains the original positional-embedding/weight
shapes, and propagates gradients into HistoryMamba and its projector. It reduces
LLM/projector work; it does not shorten the causal scan inside HistoryMamba.

## Configuration and checkpoints

- `HISTORY_OUTPUT_GRID_SIZE=6` selects compression in the AirVLN training launcher.
- `HISTORY_OUTPUT_GRID_SIZE=0` disables compression.
- Unset the variable to inherit the saved checkpoint setting. Legacy checkpoints
  without the setting use the original unpooled output.
- The Python flag is `--history_output_grid_size`. Valid integer grids range
  from 1 through the input grid size; 0 disables pooling. Adaptive average pooling
  supports non-divisor grids; 6 divides the current input grid evenly.

The setting is saved in `config.json` and used by the standard evaluation builder,
including compact LoRA checkpoints. No inference override is necessary.
Changing the grid while restoring an optimizer is rejected. To try a new grid,
load existing weights as `MODEL_PATH` with a **new** output directory; optimizer,
scheduler and sample position start fresh. Resume that new experiment later with
its saved grid (or leave the variable unset).

## Controlled GPU throughput comparison

```bash
conda activate navila
cd /mnt/sdc/weiguanzhao/Navila-W-Codex
python scripts/train/benchmark_airvln_batches.py \
  --comparison history --history-grid-size 6 \
  --checkpoint /mnt/sdb/weiguanzhao/navila-airvln-collected-lora-fresh/checkpoint-31000 \
  --output /mnt/sdb/weiguanzhao/airvln_benchmarks/my-new-history-comparison \
  --devices 0 --steps 40 --warmup 10
```

Both cases use batch 1/accumulation 8, the same source weights, manifest and seed,
and gradient checkpointing. Only history pooling changes. An idle-device check
prevents starting on occupied GPUs; no existing training is paused. Each case
starts its own optimizer and saves into a separate directory. See
[the benchmark method](airvln_batch_benchmark.md) for timing and memory semantics.
`summary.json` reports `history_pool_speedup`, and each case reports its saved grid
and maximum history token count.

## Adaptation experiment after the throughput test

The following is a separate 10000-update experiment on available collected data,
for use when the selected GPUs are free. It does not continue the original
three-epoch optimizer schedule:

```bash
CUDA_VISIBLE_DEVICES=1,2,3 GPUS_PER_NODE=3 \
MODEL_PATH=/mnt/sdb/weiguanzhao/navila-airvln-collected-lora-fresh/checkpoint-31000 \
OUTPUT_DIR=/mnt/sdb/weiguanzhao/navila-airvln-history-grid6-lora \
HISTORY_OUTPUT_GRID_SIZE=6 \
TRAIN_BUDGET_MODE=steps MAX_STEPS=10000 WARMUP_STEPS=200 WARMUP_RATIO=0 \
PER_DEVICE_TRAIN_BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=8 \
bash scripts/train/airvln_full_instruction_formal.sh
```

Monitor dev balanced accuracy and STOP/lateral-action recalls, then run a fresh
full-instruction val_seen evaluation using a checkpoint from the new directory.
Do not import unpooled evaluation results into the pooled experiment. A 40-update
timing probe establishes neither convergence nor preserved navigation accuracy.

## Observed throughput: November 16, 2026

Output: `/mnt/sdb/weiguanzhao/airvln_benchmarks/history-pooling-20261116-01/`.
Both cases completed on the idle RTX A6000 GPU 0 while the original three-GPU
training continued. Same checkpoint-31000, batch 1/accumulation 8, seed, dataset
manifests and timing method; 40 updates each, with 10 excluded as warmup.

| History output | Seconds/update | Samples/second | Process peak allocated GiB | Process peak reserved GiB |
| --- | ---: | ---: | ---: | ---: |
| Original 12×12 per frame | 6.7800 | 1.1799 | 18.69 | 30.81 |
| Pooled 6×6 per frame | 4.3004 | 1.8603 | 18.42 | 30.77 |

Pooling reduced measured update time by 36.57%, increasing throughput by 1.5766x
(57.66%). Neither case encountered OOM or failed numerical checks. The saved
configs report four 384×384 frames in both cases, with output grids 0 and 6 and
history capacities of 576 and 144 tokens. Peaks include model loading and warmup;
the substantial fixed base weights limit process-memory reductions. These are
single-GPU throughput measurements, not a measured three-GPU speedup or evidence
that navigation accuracy is preserved.

## Full three-GPU training profile

`scripts/train/airvln_history_grid6_3gpu.sh` warm-starts the original LoRA and
navigation branches from unpooled checkpoint-32000. Its default output is
`/mnt/sdb/weiguanzhao/navila-airvln-history-grid6-lora`. It uses the full collected
snapshot for three new epochs, GPU indices 1,2,3, global batch 24, learning rate
1e-5, 200 warmup updates, and evaluation/saving every 1000 updates with all
checkpoints retained. It starts a new optimizer, scheduler, step counter and
sample traversal; this is not resuming the original optimizer.

```bash
conda activate navila
cd /mnt/sdc/weiguanzhao/Navila-W-Codex
bash scripts/train/airvln_history_grid6_3gpu.sh
```

Only launch when the chosen GPUs are free. The profile does not stop other jobs.
To resume an interrupted **compressed** run, repeat the same command with
`ALLOW_AUTO_RESUME=1`. Keep the manifests and LoRA base unchanged. New training
logs and memory records are written beneath the new output's `logs/` directory.
