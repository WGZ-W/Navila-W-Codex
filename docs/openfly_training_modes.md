# OpenFly frozen and LoRA training

`scripts/train/openfly_action_head.sh` supports `TRAIN_MODE=frozen` (default)
and `TRAIN_MODE=lora`. Both modes use the same current/history streams, action
loss, IGKS options and RLDS data. The vision tower is frozen in both modes.
The current-frame projector, HistoryMamba, history projector and action head
remain trainable. LoRA mode additionally trains adapters inside LLaMA, not its
base weights. It does not insert adapters into the navigation branches.

## Start a new run

Run from the repository root in the `navila` environment:

```bash
conda activate navila
cd /mnt/sdc/weiguanzhao/Navila-W-Codex

CUDA_VISIBLE_DEVICES=0,1,2,3 \
TRAIN_MODE=lora \
MODEL_PATH=/mnt/sdc/weiguanzhao/navila-llama3-8b-8f \
OUTPUT_DIR=./checkpoints/navila-openfly-action-head-offline-lora \
OPENFLY_RLDS_ROOT=/mnt/sdc/weiguanzhao/OpenFly-rlds-my \
OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER=32 \
OPENFLY_RLDS_SHUFFLE_BUFFER=512 \
IGKS_MODE=offline \
IGKS_KEYFRAME_CACHE=/mnt/sdc/weiguanzhao/OpenFly-rlds-my/igks_train.jsonl \
GPUS_PER_NODE=4 \
PER_DEVICE_TRAIN_BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=16 \
LORA_R=16 \
LORA_ALPHA=32 \
LORA_DROPOUT=0.05 \
LEARNING_RATE=1e-5 \
bash scripts/train/openfly_action_head.sh
```

For a frozen baseline, change `TRAIN_MODE=frozen` and use a different
`OUTPUT_DIR`, e.g. `./checkpoints/navila-openfly-action-head-offline-frozen`.
The effective global batch in the command above is 64. LoRA defaults to all
seven LLaMA attention/MLP projections; to target only query/value projections,
set `LORA_TARGET_MODULES=q_proj,v_proj`.

To initialize LoRA from an existing frozen navigation checkpoint, use its
directory as `MODEL_PATH` and a **new** output directory. The navigation weights
are reused, but the adapters and optimizer are new. Never resume a frozen
optimizer into LoRA mode, or a LoRA optimizer into frozen mode.

The supported OpenFly LoRA path is standard LoRA with 16-bit base weights,
FP32 trainable master weights (default), DDP, `lora_bias=none`, and a frozen
vision tower. Quantized LoRA, DoRA, full LLM fine-tuning and DeepSpeed/FSDP are
not enabled by this mode. LoRA still requires LLM forward/backward computation;
it is not a promise of lower training time or a fix for RLDS CPU memory usage.

## Three-GPU fresh-run profile

For a fresh LoRA run on physical GPUs 1,2,3, use:

```bash
cd /mnt/sdc/weiguanzhao/Navila-W-Codex
CUDA_VISIBLE_DEVICES=1,2,3 bash scripts/train/openfly_action_head_3gpu.sh
```

This profile initializes from the local original NaVILA model, uses offline
IGKS, launches 3 DDP workers with per-device batch 1 and accumulation 21,
saves every 1000 optimizer steps and retains all checkpoints (`SAVE_TOTAL_LIMIT=0`).
Its default output is `checkpoints/navila-openfly-action-head-offline-lora-gpu123-fresh`,
with automatic resume disabled. The generic launcher's bounded CPU input
pipeline and memory logs also apply.

The effective batch is **63**, not the previous 64. A fixed equal microbatch
and integer accumulation with 3 workers cannot produce 64. Override accumulation
to 22 for batch 66 if desired; the learning rate is not automatically changed.
Within the job, CUDA devices 0,1,2 map to physical GPUs 1,2,3. Other triplets can
be selected via `CUDA_VISIBLE_DEVICES`; duplicate indices or a worker-count
mismatch are rejected. Environment settings and trailing CLI options otherwise
follow the generic launcher.

## Resume a LoRA run

Repeat the original LoRA command with the same base and LoRA settings and
output directory, adding `ALLOW_AUTO_RESUME=1`. The latest `checkpoint-*` is
selected and its adapters, navigation branches, optimizer, scheduler, global
step and per-rank RNG states are restored. An incomplete checkpoint or a
different LoRA rank/alpha/dropout/target or branch selection is rejected.

To avoid expensive RLDS replay, append `--ignore_data_skip True` after the
script name. This restores training state but restarts the data stream, so
some samples are repeated. It is not exact data-position continuation.
Changing shuffle buffers also changes sample order.

Shuffle caveat: this change preserves the existing launcher's `do_train` flag
behavior. The RLDS adapter enables shuffle only when `do_train=True`; the
observed existing run logged `shuffle=False`. In that case, both shuffle
buffers are configured but unused. To explicitly enable shuffling, append
`--do_train True` to the command. That changes the sampling order and may
increase CPU memory use; it is not enabled implicitly by selecting LoRA.
Buffer changes affect order only when shuffling is enabled.

## Checkpoint format and evaluation

LoRA model artifacts contain `config.json`, `adapter_config.json`,
`adapter_model.safetensors`, `non_lora_trainables.bin`, `openfly_lora.json`,
and tokenizer files. Trainer checkpoints additionally contain optimizer,
scheduler, trainer state and RNG files. The non-LoRA weight file contains
only trainable navigation branches. Frozen LLM/vision weights are **not copied**.
Keep the original base model/checkpoint intact at the path recorded in
`openfly_lora.json`; adapters are not standalone full models. In particular,
do not let another run prune a frozen checkpoint used as a LoRA base.

The evaluation builder recognizes this manifest even when the directory is
named `checkpoint-200`, restores navigation branches and merges the adapters
for inference. No manually supplied `model_base` is needed. With AirSim ready:

```bash
cd /mnt/sdc/weiguanzhao/Navila-W-Codex/OpenFly-Platform
CUDA_VISIBLE_DEVICES=0 \
NAVILA_MODEL_PATH=/mnt/sdc/weiguanzhao/Navila-W-Codex/checkpoints/navila-openfly-action-head-offline-lora/checkpoint-200 \
NAVILA_EVAL_DEVICE=cuda:0 \
OPENFLY_EVAL_INFO=configs/eval.json \
python train/eval.py
```

Logs continue to be saved under the training output directory's `logs/`.
Both modes now use the bounded RLDS input defaults and per-rank CPU memory
records documented in [the memory audit](openfly_memory_audit.md). This changes
input ordering but not episode/step identities or IGKS cache compatibility.
CPU unit tests cover adapter/branch gradients, frozen base weights, compact
save/reload/merge, Trainer resume and evaluation entry-point detection. They
do not replace a four-GPU or AirSim integration run.
