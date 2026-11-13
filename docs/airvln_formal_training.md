# AerialVLN collected-data LoRA baseline

The formal baseline uses all valid already-collected trajectories from the local
AerialVLN training split. The source annotations have
7326 trajectories / 16386 instructions. Two trajectories / six instructions use
an incompatible action protocol and remain explicitly excluded. There are
7324 compatible source trajectories / 16380 instructions, but preparation and
training do not require full source coverage. Missing data are reported and
excluded. Official val_seen/val_unseen data are held out.

The architecture stays fixed: full instructions, current RGB, four strictly past
RGB frames, native eight-class actions, and LoRA. Vision and LLM base parameters
are frozen; LLM adapters and navigation branches are trainable. IGKS and subgoal
switching are disabled for this baseline.

## Reuse existing expert episode RGB

The trusted local archives under
`/mnt/sdd/weiguanzhao/AirVLN_ws/DATA/img_features/collect/AerialVLN` include `train`,
`train_2`, and nonempty `scene_*` LMDBs. Some contain raw `rgb` alongside features,
`pose`, previous actions and oracle actions. Preparation discovers these archives
and checks each candidate against the original annotation:

- Match oracle labels and previous-action alignment, including first and STOP samples.
- Require uint8 HWC RGB, one frame per label, and no all-black frames.
- Check every XYZ position and heading. Native cached `pose` uses XYZ + **WXYZ**;
  runtime trajectory lists use XYZ + XYZW.
- Try another instruction record/archive if a candidate is invalid.

Only trusted local pickle files are supported. Legacy TensorDict is read as a
plain dictionary without importing its trainer. Archives are opened read-only;
episodes are decoded individually without a full-dataset buffer.
Key-only inspection of these nine archives found candidate records for 6421 of
7324 compatible trajectories; 903 have no episode record in these archives.
Invalid RGB or alignment can reduce the usable count further. These gaps are
excluded without starting a simulator. The completed local export contains 6176
valid trajectories: 5558 train / 618 dev, with 2329218 train / 253805 dev step
samples. Check `statistics.json` for the counts in your own snapshot.

When no valid candidate exists, the whole trajectory is skipped and the reason
is recorded in `coverage.json`. Each exported trajectory gets a provenance marker
and can be reused on restart. Existing validated exports from the earlier
collect-missing workflow are reused when annotation/source provenance matches,
including frames collected before this policy changed. No new rendering occurs.

## Prepare all available collected training data

Run from the repository root in the `navila` environment:

```bash
conda activate navila
cd /mnt/sdc/weiguanzhao/Navila-W-Codex
bash scripts/navigation/prepare_airvln_full_training.sh
```

The wrapper runs with `--collected-only --allow-partial`. It scans all compatible
training trajectories against the existing caches and validated exports.
It saves preparation stdout/stderr under `logs/airvln/prepare/`. Output defaults
to `data/airvln/full_instruction/`, including frames, train/dev manifests,
`coverage.json` and `statistics.json`. This may be a large export; no dataset
copy or simulator job is started merely by adding these scripts.

Check the actual selected trajectory count, rejected reasons and statistics.
`complete_compatible_train: false` is valid when some source trajectories have
not been collected. Individual pixel decoding may reject caches that have
complete keys. Manifests record the `collected_only` policy, scanned source count,
selected count and selected trajectory-ID hash. No 7324-trajectory minimum is
imposed. Train/dev are split by trajectory within this collected-data snapshot.

Use the same command to resume an interrupted export. Existing validated frames
from the preceding collect-missing mode can be reused in the same directory.
Other changes to source paths/data require a new output directory; do not reuse
`smoke8`. Interruptions write partial coverage; no new manifests are produced until
the scan finishes. The equivalent low-level preparation command is:

```bash
python scripts/navigation/prepare_airvln_training.py \
  --episode-cache-root /mnt/sdd/weiguanzhao/AirVLN_ws/DATA/img_features/collect/AerialVLN \
  --output ./data/airvln/episode_cache_audit \
  --collected-only --allow-partial
```

This creates train/dev manifests from all valid collected trajectories, reports
missing/invalid ones and never contacts a simulator. `--collected-only` rejects
collection flags and `--max-trajectories` so the formal scan cannot silently stop
after a tiny smoke subset.

## Train the formal baseline

Once data preparation succeeds, start a fresh LoRA run:

```bash
CUDA_VISIBLE_DEVICES=1,2,3 GPUS_PER_NODE=3 \
MODEL_PATH=/mnt/sdc/weiguanzhao/navila-llama3-8b-8f \
OUTPUT_DIR=./checkpoints/navila-airvln-collected-lora-optimized \
TRAIN_BUDGET_MODE=epochs NUM_TRAIN_EPOCHS=3 MAX_STEPS=-1 \
bash scripts/train/airvln_full_instruction_formal.sh
```

This starts from the original base and a fresh native8 action head. Defaults are
batch 1 per GPU, accumulation 8 (global batch 24), learning rate 1e-5, three epochs,
and evaluation/checkpoint saving every 1000 optimizer steps. All checkpoints are
retained. Warmup is fixed at 200 updates (`WARMUP_STEPS=200 WARMUP_RATIO=0`),
instead of growing to roughly 14558 updates with the previous 5% policy.
Logs and memory records follow the generic AirVLN launcher.

The formal launcher accepts the audited collected-data snapshot even when source
coverage is incomplete. It rejects un-audited `smoke8` manifests, mismatched
selected-ID hashes and inherited positive `MAX_STEPS` in epoch mode. It explicitly
disables the previous complete-source requirement.
Use `AIRVLN_PREPARED_ROOT` on both preparation and training commands to change
the prepared data location. Generic `AIRVLN_TRAIN_MANIFEST`/`AIRVLN_DEV_MANIFEST`
overrides are still validated. Resume with `ALLOW_AUTO_RESUME=1` only for the
same dataset, output directory and LoRA configuration.

## Numerical checks and runtime controls

The formal profile defaults to `NONFINITE_CHECK_MODE=step`; the generic launcher
and Python training arguments keep `strict` as their default. Step mode supports
FP32/BF16 CPU or DDP training. It accumulates finite/non-finite status for input,
branch outputs, logits and loss across **all** accumulation microbatches, checks
all ranks together before an optimizer update, and reuses the norm computed by
gradient clipping. Without clipping it checks gradients in an optimizer pre-hook,
including epochs shorter than the accumulation interval. Updated trainable
parameters are still checked before saving; FP32 master weights remain enabled.
Evaluation checks fail immediately in either mode.

At accumulation 8 this reduces additional coordinated numerical checks from
about 25 to 2 per optimizer update, excluding initialization and evaluation.
An invalid microbatch is reported at the update boundary in step mode; use
`NONFINITE_CHECK_MODE=strict` to locate it before backward. This is separate
from the normal DDP gradient synchronization. GPU throughput gains have not been
measured; LLM forward/backward and checkpoint recomputation still dominate work.

`GRADIENT_CHECKPOINTING` (default `True`) and `DATALOADER_NUM_WORKERS` (default `0`)
are configurable. Keep these defaults initially: disabling checkpointing or
increasing per-GPU batch size increases GPU memory use; extra data workers
increase host memory. Batch 2 / accumulation 4 preserves global batch 24 on three
GPUs, but requires a measured memory/throughput comparison before a long run.

## Optional explicit step budget

Three complete epochs still require roughly 291150 optimizer updates at global
batch 24. The earlier log averaged around 15 seconds/update, so removing repeated
checks alone cannot make a full traversal a short job. To evaluate learning
progress on a smaller, explicitly declared budget:

```bash
CUDA_VISIBLE_DEVICES=1,2,3 GPUS_PER_NODE=3 \
TRAIN_BUDGET_MODE=steps MAX_STEPS=10000 WARMUP_STEPS=200 \
OUTPUT_DIR=./checkpoints/navila-airvln-collected-lora-10k \
bash scripts/train/airvln_full_instruction_formal.sh
```

This uses the same complete collected-data manifest and sampler, but processes
about 240000 step samples (0.103 train epochs) before stopping. It does **not**
represent a complete epoch or guarantee convergence. Choose subsequent budgets
using validation accuracy and per-action recall. For short timing trials set
warmup below the budget, e.g. `MAX_STEPS=100 WARMUP_STEPS=10` in step mode.

Use a new output directory when changing the schedule. Do not resume the old
291150-step optimizer/scheduler state and assume it becomes a fresh short-budget
schedule. These code changes affect newly started processes only; they do not
alter a running training job.

Track balanced accuracy and per-action recalls on the internal dev sample, not
training loss alone. STOP and lateral-motion support/recall remain important.
After formal training, select a checkpoint using held-out validation and then
run full-instruction val_seen closed-loop evaluation with the same recent4/RGB
policy and native AirVLN success criterion. LoRA base files must remain available.
