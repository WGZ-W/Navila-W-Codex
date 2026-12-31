# Evaluate checkpoint-7600 in AirVLN

This baseline loads the existing NaVILA navigation and completion checkpoints in
inference mode with frozen parameters. It creates no trainer or optimizer.
The external workspace `/mnt/sdd/weiguanzhao/AirVLN_ws` supplies annotations and
simulators; code comes from this repository's `AirVLN/` checkout. Outputs stay
inside this repository. That checkout is a separate Git repository; keep its
source available when reproducing this integration.

## Protocol

- Use `val_unseen` by default (2310 episodes in the inspected dataset), batch 1.
- Preserve native AirVLN IDs 0..7: forward/sideways 5 m, vertical 2 m, turn 15 degrees.
- Expand NaVILA 8 to `[1,1]` (10 m) and 9 to `[1,1,1]` (15 m). Check collisions,
  termination and the 500-primitive budget after every native action.
- Observe the existing GRU completion classifier once per distinct executed
  state/subgoal, using the original 10-class proposed action. Progress, minimum
  steps and timeout use native primitives elapsed since subgoal entry, starting
  at zero. Reset its state and online IGKS per episode/subgoal. Intermediate
  macro-action frames update IGKS; confirmation still requires distinct observed
  states, so a macro does not fabricate multiple confirmation frames.
- Earlier subgoals advance on confirmation or timeout, matching existing behavior.
  Final confirmation/timeout forces STOP. Unconfirmed model STOP is held rather
  than passed to AirVLN, where it would immediately terminate. Repeated held
  STOPs at the same state do not update the GRU, scorer, elapsed clock or
  confirmation counter. Three consecutive held STOPs terminate the episode as
  `stalled_stop`; `--max-stalled-stops` changes that diagnostic limit. The
  500-decision budget remains a separate bound. All limits are recorded.
- Keep `--stop-on-final-entry` disabled for the baseline; it enables the earlier
  optional ablation if explicitly supplied.
- Reuse native AirVLN pose conversion, depth-based collision termination and
  metrics: success requires termination and **horizontal Euclidean distance <=20**.
  Height does not affect success. Reaching this radius does not itself force STOP.
  As in the source evaluator, collision/budget termination can satisfy success
  when inside the radius. nDTW/SDTW use native reference trajectories; no SPL is added.
- This is a transferred OpenFly-trained policy with an explicit macro-action
  adapter. Primitive execution follows AirVLN; report this adaptation when
  comparing with its original eight-action baselines.

## Prepare dependencies and subgoal caches

Run all commands from `/mnt/sdc/weiguanzhao/Navila-W-Codex`.
Keep the existing `navila` environment's Torch, CUDA extensions and Transformers;
do not replace it with AirVLN's full legacy requirements.

```bash
conda activate navila
pip install -r requirements-airvln-eval.txt
```

The workspace contains full instructions, but no compatible structured subgoal
cache was found. Generate one using the local Qwen3 model in its existing
environment; this uses the Journal decomposition prompt and performs no training.
Generation resumes from validated episode/instruction hashes. It fails on invalid
output instead of silently falling back to a single full-instruction subgoal.

```bash
conda activate qwen3-decompose
CUDA_VISIBLE_DEVICES=0 python scripts/navigation/prepare_airvln_decompositions.py \
  --workspace /mnt/sdd/weiguanzhao/AirVLN_ws --split val_unseen
```

Use `--episodes 1` first for a smoke test in both preparation and evaluation.
Caches go to `data/airvln/decompositions/val_unseen/` and are ignored by Git.
If you already have compatible caches, pass `--decompositions /absolute/path`
to the evaluator; it validates every selected episode before loading the 8B model.
No ground-truth poses/actions are passed to Qwen, NaVILA, IGKS or the classifier.

## Check inputs, then start the simulator service

```bash
conda activate navila
bash scripts/navigation/eval_airvln_7600.sh --check-only
```

This checks data/cache coverage, scene launchers, checkpoint paths and required
Python modules. It does not load large models, query GPUs or contact simulators.
It does not verify full checkpoint tensor integrity or GPU/driver compatibility.

In a separate terminal, start the original AirVLN simulator RPC server:

```bash
conda activate navila
cd /mnt/sdc/weiguanzhao/Navila-W-Codex
AIRVLN_SIM_GPUS=0 AIRVLN_SIM_PORT=31000 \
  bash scripts/navigation/start_airvln_server.sh
```

`AIRVLN_SIM_GPUS` selects renderer GPU indices through AirVLN's native
`-GraphicsAdapter` option. Select available GPUs yourself. The server uses a new
runtime directory under `logs/airvln/runtime/`, symlinks the external ENVs, and
writes its settings there. Port 31000 separates it from AirVLN's default 30000;
use the same override for the evaluation launcher. Use a dedicated server: scene
switching/cleanup controls all scenes owned by that server.

## Smoke test and full baseline

```bash
conda activate navila
cd /mnt/sdc/weiguanzhao/Navila-W-Codex

# One task first; this task also needs its generated decomposition.
CUDA_VISIBLE_DEVICES=0 bash scripts/navigation/eval_airvln_7600.sh --episodes 1

# All validation-unseen tasks, no weight updates.
CUDA_VISIBLE_DEVICES=0 bash scripts/navigation/eval_airvln_7600.sh
```

The navigation model uses visible `cuda:0`; IGKS, similarity scoring and the
completion classifier default to CPU. For a second available GPU, set
`SUBGOAL_SIGLIP_DEVICE=cuda:1 IGKS_DEVICE=cuda:1` and expose both GPUs.
`--rgb-order BGR` explicitly swaps channels if inspection of simulator frames
shows the expected channel order differs; default is RGB. `--disable-igks` is an
explicit ablation, not the default. `--completion-method dillm_mfd` with the MFD
`--completion-checkpoint` enables that baseline.

Each run gets a new directory under `logs/airvln/` containing `config.json`,
`samples.jsonl`, `steps.jsonl`, `airvln.log` and `summary.json`. Console logs are
under `logs/airvln/console/`. Summary fields include status, expected/evaluated
episode counts, SR, OSR, NE, nDTW, SDTW and path length. Per-step records distinguish
policy decisions, suppressed STOPs and native primitives. Errors/interruption
save a partial summary and exit nonzero; they do not claim a completed baseline.

## Recover sensor failures and resume a partial evaluation

The evaluator retries simulator failures once by default (`--episode-retries 1`).
Each retry closes/rebuilds the scene and restarts the affected episode, resetting
history and the completion controller. Exhausted episodes are recorded in
`failures.jsonl` and remaining episodes continue. The default
`--max-consecutive-episode-errors 0` allows evaluation of all selected episodes.
Set a positive limit to stop after that many consecutive exhausted episodes.
`--episode-retries 0` skips failed episodes after the first attempt. Invalid
sensor data and non-finite episode results also enter the episode recovery path.
Policy exceptions, CUDA OOMs and interruptions stop immediately, preserving
completed samples. Runs with skipped episodes retain partial status; the
summary includes attempted and unattempted counts and coverage.

RGB and depth are validated separately. A black reset frame is retried; valid RGB
with native depth collision evidence still terminates normally and records
`initial_collision`. After movement, repeated valid depth collision evidence can
terminate an episode even when RGB is black. The native threshold remains depth
`<0.004` in more than 10% of pixels; black RGB alone never establishes collision.
Invalid terminal RGB is never used for another policy decision. Ending at a step
limit refreshes metrics without requesting another image at the unchanged pose.

`observation_errors.jsonl` records sensor shapes/dtypes, validity, finite/near-depth
fractions, episode, pose, action, phase and elapsed wait. Up to 16 compressed raw
sensor snapshots per run are saved under `observation_errors/`
(`--max-error-snapshots 0` disables snapshots). `primitive_attempt` events record
actions before the post-action observation, including when that observation
fails. `--frame-timeout` bounds observation retries; an in-flight native RPC can
extend elapsed time beyond that value, but its socket timeout and image retries
are also bounded. Legacy `--frame-timeout 0` disables the guarded reader.

Reuse the 648 completed tasks from the interrupted checkpoint-19000 val_seen run:

```bash
CUDA_VISIBLE_DEVICES=0 NAVILA_EVAL_DEVICE=cuda:0 \
NAVILA_MODEL_PATH=./checkpoints/navila-airvln-collected-lora-fresh/checkpoint-19000 \
AIRVLN_SPLIT=val_seen \
AIRVLN_CONSOLE_LOG_DIR=/mnt/sdb/weiguanzhao/airvln_eval/console \
AIRVLN_OUTPUT_ROOT=/mnt/sdb/weiguanzhao/airvln_eval/runs \
bash scripts/navigation/eval_airvln_7600.sh \
  --instruction-mode full --episodes -1 --episode-retries 1 --frame-timeout 30 \
  --resume-from ./logs/airvln/7600-20261114-134311-8zv_l7xh
```

Keep the dedicated simulator server running. No new model training is needed.
`--resume-from` imports completed samples into a **new** output directory and
leaves the old run untouched; subsequent resumptions should reference the newest
output. Tasks without completed samples, including exhausted errors, are rerun
from their initial pose. This is episode-level recovery, not mid-episode/RNG
state restoration. Old step/debug logs remain in the source directory; new step
events include an attempt number and retry image diagnostics use separate folders.

Recovery validates the split, selection, seed, instructions, action/history/RGB
settings and evaluation budgets. New runs additionally fingerprint the selected
episode data, checkpoint inference artifacts, and hierarchical completion/cache
inputs. Checkpoint copies can move disks when their fingerprint matches. Legacy
runs lack historical fingerprints: their saved configuration and completed sample
identities are checked, and relocating their checkpoint requires keeping the old
checkpoint readable for comparison. No historical content hash can be recovered
after the original files have been changed/deleted. Preserve the LoRA base path.

Summary files are updated atomically after completed/exhausted episodes.
`coverage`, `pending_episodes`, `failed_episode_ids` and `resumed_episodes` expose
progress. Existing SR/OSR/NE fields describe completed episodes only;
`success_rate_over_expected` treats pending tasks as zero successes and is a
conservative lower bound, not a completed benchmark. Unresolved episodes retain
`status: partial` and exit code 1. Imported results retain the original sensor
handling; use a fresh full run for a uniform benchmark of the updated reader.

Baseline integration was verified with CPU mocks only. Run the smoke test before
reporting simulator/model integration results.

## Diagnose premature completion or repeated STOP

The original single-task run repeated STOP four times at its initial pose and
incorrectly completed takeoff. The execution-clock correction prevents that
transition, including when completion probability is high. A resulting
`stalled_stop` is evidence that the navigation policy still does not move;
the correction does not invent a movement or guarantee navigation success.
Checkpoint weights and the cached decomposition can be reused.

Compare the fixed hierarchical run with a full-instruction run on the same task:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/navigation/eval_airvln_7600.sh --episodes 1
CUDA_VISIBLE_DEVICES=0 bash scripts/navigation/eval_airvln_7600.sh --episodes 1 \
  --instruction-mode full
```

`full` passes the original instruction to NaVILA and IGKS, loads no completion
classifier or similarity scorer, requires no decomposition cache, and honors
the model's STOP directly. Both modes retain identical native action expansion
and metrics. Do not combine `full` with `--stop-on-final-entry`.
Inspect `completion_observed`, `elapsed_native_steps`, `suppressed_stops` and
`stop_reason` in the new results. Null completion probabilities indicate a
skipped observation, not a new confidence estimate.

This is a control-flow fix. It does not repair vague cached termination text,
the scorer's lack of altitude/action features, or cross-dataset model behavior.
Do not interpret schema-valid Qwen decompositions as verified semantic labels.

## Verify the actual visual inputs

Enable bounded image diagnostics on one task; keep the simulator service running:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/navigation/eval_airvln_7600.sh --episodes 1 \
  --instruction-mode full --debug-images --debug-max-frames 16
```

Artifacts appear below the run's `debug_images/<episode_id>/` directory:

- `frame-000000/raw_channels.npy`: exact unmodified simulator RGB-channel array.
- `frame-000000/raw_as_rgb.png`: those channels displayed as RGB, without correction.
- `frame-000000/policy_rgb.png`: the PIL RGB image passed to `predict_action`.
- `decision-000000-step-000000/comparison.png`: raw, corrected policy image and
  inverse-normalized vision input, displayed side by side.
- `current_input-00.pt` inside each decision directory: the actual input to the
  underlying vision model, captured after preprocessing and wrapper casting.
  Its PNG previews undo the configured normalization/rescaling; they never use
  per-image contrast stretching. Multiple calls/crops get separate files.
- `history_input-00.pt`, history previews and `metadata.json`: the actual history
  tensor, validity mask, normalization parameters, instruction, shapes and stats.
  `selected_history-*.png` are the corresponding unprocessed IGKS-selected images.
- `action_probabilities.json`: logits, ten action probabilities and predicted ID
  from the same forward pass. No second inference pass is performed.

Inspect `comparison.png` first. Confirm a recognizable scene, plausible colors,
the expected camera view, and preservation of scene content after preprocessing.
Check whether frames change consistently after ascend/descend/turn actions.
`observation.json` includes channel statistics and hashes; low variation may
indicate a blank frame, but a naturally dark or uniform view is not automatically
an input error. `metadata.json` marks nonfinite tensors explicitly.

Grey padded history previews are normal when `valid_mask` is false. The initial
history may be entirely invalid. Terminal/intermediate macro-action frames are
saved as observations, but only decision directories represent actual policy
inference. Black borders in comparisons may be thumbnail layout rather than
model padding; inspect the individual PNG/tensor and shape metadata.

If the raw scene's red/blue channels appear swapped, repeat the same diagnostic
with `--rgb-order BGR`, then compare the policy and encoder previews. Do not
select a channel order solely because it improves one task's success metric.
An RGB/BGR preview cannot by itself establish camera calibration or task semantics.

Debugging is off by default. The per-episode bound applies to both native frame
indices and policy decision indices. Recording synchronizes tensors to CPU and
writes extra files; remove `--debug-images` for normal benchmark timing.
