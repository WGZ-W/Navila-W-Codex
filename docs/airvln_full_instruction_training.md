# AerialVLN full-instruction baseline

For a formal run using all valid already-collected training trajectories, see
[the collected-data preparation and training guide](airvln_formal_training.md).
It reuses raw RGB in episode caches, excludes missing/invalid trajectories and
records actual coverage. No simulator or complete-source coverage is required.

This pipeline fine-tunes NaVILA on **train.json only**. It uses native eight-class
AirVLN actions, the original full instruction, one current RGB frame and the
last four earlier RGB frames. It does not use subgoal decomposition, its completion
classifier or IGKS. Training and inference share the same prompt and causal
history policy. Existing OpenFly ten-class checkpoints keep their original API.

## Data provenance and frame alignment

The inspected local train file contains 16386 episodes / 7326 trajectory IDs;
these local counts differ from the original paper's release statistics. Treat the
local file as the actual dataset version and report the generated coverage.
Its trajectory IDs do not overlap the local val_seen/val_unseen files.
Annotation validation additionally found two trajectories / six instructions
containing IDs 8/9 and motion semantics incompatible with the current native8
executor. Strict preparation rejects them with an explicit reason. With
`--allow-partial`, both trajectories and all their instructions are excluded
and listed in `coverage.json`; labels are never clipped or silently remapped.

`prepare_airvln_training.py` groups instructions sharing `trajectory_id`, validates
that their action/reference paths agree, and keeps all instructions together.
Each sample uses the image **before** action `a_t`; history indices are strictly
less than `t`. First actions and terminal STOP samples are retained. Train/dev are
split by a seeded trajectory hash from the training split, never by individual
instructions. Neither official validation split is used for training.

The existing trusted archive at
`/mnt/sdd/weiguanzhao/AirVLN_ws/DATA/img_features/collect/AerialVLN/train_rgb`
contains pickle-serialized uint8 images keyed `trajectory_id_step_rgb`. Key-only
inspection found 1039 local train trajectories with enough entries; actual
complete, nonblack coverage is determined during export. Other legacy caches
use a different serialization and some sampled records failed decoding.
Use only known local archives: the importer deserializes their pickle records.
It does not guess missing frames, repair damaged payloads, or relabel features
as raw images. Cache alignment follows the original collector's step-key contract;
to verify actual rendered pose provenance, collect anew instead.

## First prepare a small valid subset

Run from the repository root in the `navila` environment:

```bash
conda activate navila
cd /mnt/sdc/weiguanzhao/Navila-W-Codex

python scripts/navigation/prepare_airvln_training.py \
  --output ./data/airvln/smoke8 \
  --max-trajectories 8 --allow-partial
```

This selects the first eight successfully validated cached trajectories. The
explicit `--allow-partial` permits rejected annotations and rejected/missing cache
trajectories and records them in `coverage.json`; it is not a full-dataset claim.
Unsafe/duplicate IDs and official split leakage remain fatal in partial mode.
All-black, missing or
malformed frames reject the whole trajectory, rather than losing first/STOP
supervision. Frames are exported once per trajectory as RGB PNGs. The compact
`train.json` and `dev.json` reference those files and keep instructions/actions;
the loader never buffers decoded episodes or creates a TFDS pipeline.

Inspect `coverage.json`, `statistics.json` and representative PNGs first.
Use a **new output directory** for a different subset or collection source.
The preparation command resumes validated frame exports but refuses to replace
different existing train/dev manifests. Defaults preserve RGB; `--rgb-order BGR`
explicitly converts a known BGR source. This choice is saved for evaluation.

## Run the smoke training yourself

```bash
CUDA_VISIBLE_DEVICES=0 GPUS_PER_NODE=1 \
AIRVLN_TRAIN_MANIFEST=./data/airvln/smoke8/train.json \
AIRVLN_DEV_MANIFEST=./data/airvln/smoke8/dev.json \
OUTPUT_DIR=./checkpoints/navila-airvln-smoke8 \
MAX_STEPS=200 GRADIENT_ACCUMULATION_STEPS=1 \
EVAL_STEPS=50 SAVE_STEPS=100 \
bash scripts/train/airvln_full_instruction.sh
```

The default initialization is the local original
`/mnt/sdc/weiguanzhao/navila-llama3-8b-8f`, with a fresh eight-class action head.
The old checkpoint-7600 has a ten-class head and is rejected as an incompatible
initialization by this launcher. No training starts merely by importing modules
or preparing frames. No simulator or Qwen is needed for cached-RGB training.

LoRA is the default (`TRAIN_MODE=lora`); `frozen` trains only navigation branches.
The vision/LLM base is frozen, while projectors, HistoryMamba and the action head
remain trainable. FP32 trainable masters, finite checks, gradient clipping and
memory logging reuse the existing trainer. The launcher uses DDP, batch 1 per GPU,
and no DeepSpeed. Actual GPU memory/runtime must be checked on the machine.
If unset, `GPUS_PER_NODE` follows the number of entries in `CUDA_VISIBLE_DEVICES`
(the default device list is `0`). An inherited value larger than that list is
rejected before model loading. Set both explicitly to avoid carrying an old
four-worker setting into a single-GPU smoke run. Device IDs are checked as
configuration strings; the launcher does not probe installed GPUs during preflight.

Startup configuration, data preflight output and training stdout/stderr are saved
together in `${OUTPUT_DIR}/logs/train-<timestamp>-<pid>.log`. This includes failures
before `torchrun`; the log prints the device list and worker count. Metadata
preflight runs with CUDA hidden. Memory telemetry remains under `logs/memory-*`.

Teacher-forced dev evaluation reports accuracy, balanced accuracy, eight action
recalls/supports and the forward-only reference accuracy. It defaults to at most
2048 uniformly spaced dev samples (`DEV_MAX_SAMPLES=0` evaluates all). At the end,
`eval_results.json` evaluates the dev subset and `train_probe_results.json`
evaluates up to 256 training samples. These are not closed-loop navigation scores.
Standard map-style samplers shard through Accelerate and preserve eval tails,
including STOP; native AirVLN bypasses both the old forced-drop sampler and the
legacy entry point's patch that disables Accelerate batch sharding.

Check that losses/gradients are finite and the small model learns more than the
forward-only reference, including nonzero turn/vertical/STOP recalls. If needed,
increase the small-run budget before scaling up. Passing CPU tests alone does
not establish a reliable learned policy.

## Larger training and optional missing-frame collection

Export all valid cached trajectories into a separate directory:

```bash
python scripts/navigation/prepare_airvln_training.py \
  --output ./data/airvln/cached_train --allow-partial

CUDA_VISIBLE_DEVICES=1,2,3 GPUS_PER_NODE=3 \
AIRVLN_TRAIN_MANIFEST=./data/airvln/cached_train/train.json \
AIRVLN_DEV_MANIFEST=./data/airvln/cached_train/dev.json \
OUTPUT_DIR=./checkpoints/navila-airvln-full-lora \
bash scripts/train/airvln_full_instruction.sh
```

Default accumulation is 8, giving global batch 24 for three GPUs. It is
configurable. Checkpoints save every 1000 optimizer steps and retain all by
default. Do not compare different methods with unequal data coverage or budgets.

To render all compatible native8 trajectories afresh, keep the dedicated AirVLN
server running and collect expert train frames instead of reading old caches:

```bash
python scripts/navigation/prepare_airvln_training.py \
  --collect --allow-partial --output ./data/airvln/collected_train
```

The two incompatible annotation trajectories remain excluded and reported.
This does not load the navigation model. It checks native XYZ/yaw against the
reference before saving each pre-action frame, waits for nonblack frames, and
fails visibly on collection/alignment errors. As in native teacher-forced
collection, expert rendering ignores the evaluation collision termination rule;
closed-loop evaluation keeps that rule. This operation can be long; use
`--max-trajectories 8` with a separate directory for initial checks.

## Closed-loop validation after training

With the simulator service running, evaluate the new model using full instructions:

```bash
CUDA_VISIBLE_DEVICES=0 \
NAVILA_MODEL_PATH=./checkpoints/navila-airvln-smoke8/checkpoint-200 \
AIRVLN_SPLIT=val_seen \
bash scripts/navigation/eval_airvln_7600.sh \
  --episodes 1 --instruction-mode full --debug-images
```

The existing launcher accepts an overridden checkpoint path. It automatically
reads the saved recent-history/RGB policy; the native8 model cannot emit long
forward IDs 8/9. Success remains terminated XY distance <=20, with native depth
collision handling. Run more val_seen tasks after verifying image/action behavior;
one successful or failed task is not an effectiveness claim.

Saved base paths remain required by LoRA models. Resume only the same training
mode and identical manifests using `ALLOW_AUTO_RESUME=1`; a new dataset/output is
required when scaling a smoke test to a different subset. Training hashes both
manifests to reject accidental resume against changed data.
