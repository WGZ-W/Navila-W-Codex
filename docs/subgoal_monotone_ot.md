# Monotone OT for Subgoal Completion

## What the code does

`llava/navigation/monotone_ot.py` aligns each OpenFly expert transition to the
ordered decomposition without requiring a frame-level boundary annotation. The
cost combines per-frame SigLIP landmark similarity with a small penalty when an
explicit subgoal motion cue conflicts with the expert action family. A
forward/backward dynamic program computes an entropic posterior over paths
that may stay on the current subgoal or advance by one. This enforces contiguous
segments and chronological order while allowing different durations. The
decomposition's `max_steps` values contribute only a soft boundary prior.

For each frame, the builder selects the maximum-posterior subgoal and emits a
soft completion target equal to the posterior probability that the current
subgoal ends within the next `positive_window` transitions. Samples receive a
confidence weight based on assignment probability and posterior entropy. The
classifier trainer uses weighted soft-label BCE and reports validation loss,
accuracy, precision, recall, F1, and Brier score.

## Recommended validation order

1. Build a separate OT data file and inspect up to 32 aligned episodes' contact
   sheets and per-step posterior records. Check that assigned subgoals remain
   ordered, boundaries occur near semantic progress, and action cues are not
   dominating visual evidence.
2. If alignment quality is acceptable, train an OT classifier and a budget
   baseline with identical seeds, model type, episode split, and optimization
   settings. Keep their datasets and checkpoints separate.
3. Evaluate both checkpoints on the same held-out episodes, NaVILA action
   checkpoint, decompositions, IGKS setting, and simulator limits. Compare
   navigation SR/SPL/NE plus the classifier's held-out F1 and Brier score.
   Do not select OT parameters on the final evaluation episodes.

## Commands

The completion-data launcher defaults to one GPU worker. Each worker reads a
disjoint TFDS split with bounded read/decode parallelism and no autocache or
implicit prefetch. Only current RGB, actions and instruction text are retained
while scoring an episode.

The launcher monitors host memory using Linux `MemAvailable` and stops its
worker process group at 65% used memory (configurable through
`SUBGOAL_MEMORY_STOP_PERCENT`, at most 70). The guard also refuses to start when
the host is already above this threshold. The margin reduces the chance of
crossing 70% between samples. Other programs and instantaneous allocation spikes
can still increase global memory use. To select the GPU, set
`SUBGOAL_BUILD_GPUS=2` before launching.

To regenerate every OpenFly training decomposition with the version 2 prompt,
run the launcher below. It uses the local Qwen3-8B weights and the
`qwen3-decompose` environment. The launcher uses all 32,406 episodes in the
training manifest. Rerun the same command to reuse valid cached results.

```bash
QWEN_GPUS=0,1,2,3 bash scripts/navigation/generate_openfly_decompositions.sh
```

Check `data/decompositions/openfly/vln_history_v2/coverage.json` for the
validated count and episodes that still have more subgoals than recorded steps.
Run OT preprocessing in the `navila` environment and point
`TRAIN_DECOMPOSITION_ROOT` at the version 2 output. Use a distinct training
JSONL to keep the earlier alignment available for comparison.

```bash
TRAIN_DECOMPOSITION_ROOT="$PWD/data/decompositions/openfly/vln_history_v2" \
SUBGOAL_COMPLETION_DATA="$PWD/data/subgoal_completion/train.monotone_ot.v2.jsonl" \
SUBGOAL_ALIGNMENT_METHOD=monotone_ot \
bash scripts/navigation/build_subgoal_completion_data.sh
```

Run the data builder from the repository root. This uses the configured RLDS,
decomposition, and local SigLIP paths. It writes model data to
`data/subgoal_completion/train.monotone_ot.jsonl`, audit JSONL beside it, and
contact sheets in the corresponding `*_images/` directory.

```bash
SUBGOAL_ALIGNMENT_METHOD=monotone_ot \
SUBGOAL_ALIGNMENT_AUDIT_EPISODES=32 \
bash scripts/navigation/build_subgoal_completion_data.sh
```

Inspect the generated contact sheets and the `posterior`, `visual_scores`,
`boundary_after`, and `completion_target` fields in the audit JSONL before
training. Episodes with fewer steps than subgoals are omitted because the
aligner requires a nonempty segment for each subgoal. Worker logs record their
IDs and the number skipped. Then train the OT model.

```bash
SUBGOAL_COMPLETION_DATA="$PWD/data/subgoal_completion/train.monotone_ot.jsonl" \
SUBGOAL_COMPLETION_CHECKPOINT="$PWD/checkpoints/subgoal_completion/monotone_ot/best.pt" \
SUBGOAL_TRAIN_RUN_ID=monotone-ot \
bash scripts/navigation/train_subgoal_completion.sh
```

The existing budget-alignment baseline remains available with
`SUBGOAL_ALIGNMENT_METHOD=budget`; use a distinct data path and checkpoint:

```bash
SUBGOAL_ALIGNMENT_METHOD=budget \
SUBGOAL_COMPLETION_DATA="$PWD/data/subgoal_completion/train.budget.jsonl" \
bash scripts/navigation/build_subgoal_completion_data.sh

SUBGOAL_COMPLETION_DATA="$PWD/data/subgoal_completion/train.budget.jsonl" \
SUBGOAL_COMPLETION_CHECKPOINT="$PWD/checkpoints/subgoal_completion/budget/best.pt" \
SUBGOAL_TRAIN_RUN_ID=budget-baseline \
bash scripts/navigation/train_subgoal_completion.sh
```

Both builds hash episode IDs for their train/validation split, so the same
episode split is retained when episode coverage is identical. For the final
navigation comparison, set `SUBGOAL_COMPLETION_CHECKPOINT` to each checkpoint
in turn and keep the NaVILA checkpoint, evaluation episodes, decomposition,
IGKS settings, and simulator limits fixed. Use separate
`OPENFLY_EVAL_RUN_ID` values to keep logs and summaries distinct.

## Interpretation and limits

This is a weak alignment baseline, not ground-truth segmentation. SigLIP scores
use the decomposition's landmark representation, while the action term only
uses explicit coarse cues such as forward, left/right, up, and down. Vague or
compound action text receives no action penalty. `max_steps` remains a prior,
so report its weight and run a duration-prior ablation. Black or invalid frames
should be removed before alignment. Manually inspect uncertain and boundary
frames, and report any route or episode exclusions.
