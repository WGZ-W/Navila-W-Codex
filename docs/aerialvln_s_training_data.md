# AerialVLN-S data collection and training for NaVILA

The `aerialvln-s` variant uses separate annotations under
`DATA/data/aerialvln-s/`. It has smaller scenes and shorter trajectories than
standard AerialVLN, so keep its annotations, episode cache, prepared manifests,
and training output separate from the standard dataset.

## Collect expert RGB episodes

Start the AirVLN simulator server for the scenes and port configured in your
workspace. Then run the collector from the NaVILA repository in the `navila`
environment:

```bash
python scripts/navigation/collect_airvln_pickle_cache.py \
  --workspace /mnt/sdd/weiguanzhao/AirVLN_ws \
  --dataset aerialvln-s \
  --output /mnt/sdd/weiguanzhao/AirVLN_ws/DATA/img_features/episode_cache/aerialvln-s/train \
  --port 31000
```

The collector follows the S training annotations, records one raw RGB image and
WXYZ pose for every pre-action state (including the terminal STOP state), and
checks pose/action alignment against the reference path. It requests RGB only;
AirVLN's depth stream is optional for this training pipeline. Invalid RGB still
times out with a diagnostic. A trajectory with invalid RGB, early termination,
or pose/action misalignment is recorded in `collection_report.json` and skipped.
The report marks the cache incomplete and lists the failed route IDs.

The collector groups the selected trajectories by scene to reduce simulator
restarts. If a scene fails to start, the pose RPC fails, or image acquisition
times out without a sensor response, the collector reopens the scene and
replays the whole episode from its annotated start. It retries twice by
default. Set `--scene-retries` to change the limit. Once the limit is reached,
the collector exits with an error and keeps every completed LMDB record. If
the scene control server itself is unavailable, restore it and run the same
command with the same cache path.

Each completed trajectory is stored as an LMDB pickle payload under its
representative episode ID.

```text
[{"rgb": uint8[N,H,W,3], "pose": float[N,7]}, previous_actions, oracle_actions]
```

`previous_actions` starts with 0 and then contains the preceding expert action;
`oracle_actions` are native AirVLN IDs 0–7, with one terminal STOP (0). The
format uses Python pickle directly, not AirVLN's legacy feature-pack encoding.
The cache includes dataset/annotation hashes and can resume by validating
already-written episodes. Pickle caches must be treated as trusted local data.

The supplied S annotations reuse 293 routes between `train` and `val_seen`,
with different instructions. The collector and manifest builder exclude those
routes from training to prevent route leakage; the excluded IDs are recorded in
the collection metadata and `coverage.json`. Any overlap with `val_unseen`
remains a hard error.

For a small simulator smoke run, use a separate output path with
`--max-trajectories 8`. A limited cache has a different manifest and cannot be
resumed as the full collection.

## Prepare model manifests

Convert the local pickle cache into RGB frames and `train.json` and `dev.json`
manifests. Use the prepared data path expected by the training launcher.

```bash
cd /mnt/sdc/weiguanzhao/Navila-W-Codex
conda activate navila

AIRVLN_DATASET=aerialvln-s AIRVLN_PREPARED_ROOT=/mnt/sdb/weiguanzhao/airvln-data/aerialvln-s/full_instruction bash scripts/navigation/prepare_airvln_full_training.sh
```

The preparation step validates action IDs, previous-action alignment, RGB
shape, reference poses and the terminal STOP. It creates a deterministic
train/dev split by trajectory using the official training annotations.
`coverage.json` lists missing or invalid trajectories and `statistics.json`
reports the resulting sample counts. Preparation reads the existing cache
locally and requires no simulator. If you use a different prepared data path,
set the same `AIRVLN_PREPARED_ROOT` for both commands.

## Train the full-instruction baseline

`aerialvln_s_full_instruction.sh` verifies that both manifests come from
AerialVLN-S and uses the existing collected-data LoRA pipeline. The model uses
the full instruction, current RGB, four recent frames, and the native eight
action classes. The profile defaults to history grid 6 and three epochs,
batch size 1 per GPU and eight gradient accumulation steps. Three GPUs give
a global batch of 24. It starts from the local NaVILA 8B base by default.

```bash
CUDA_VISIBLE_DEVICES=1,2,3 bash scripts/train/aerialvln_s_full_instruction.sh
```

Checkpoints and logs go to `checkpoints/navila-airvln-s-full-lora` under the
repository root.
Set `AERIALVLN_S_OUTPUT_DIR` to choose a different checkpoint directory for
this profile. The launcher derives the number of DDP workers from
`CUDA_VISIBLE_DEVICES`.
The trainer saves every 1,000 optimizer updates and retains all checkpoints.
To continue an interrupted run, use the same setup and add
`ALLOW_AUTO_RESUME=1`. When moving an interrupted run to the new default
directory, first copy its latest complete checkpoint and `data_manifest.json`
into that directory. Keep using the same training manifests.
To warm-start with an existing native eight-action
checkpoint, set `MODEL_PATH` and a fresh `AERIALVLN_S_OUTPUT_DIR`.

The launcher checks for 2 GiB of free space on the checkpoint filesystem
before starting. Set `AERIALVLN_S_MIN_FREE_GIB` to adjust this startup threshold.
Reserve space for each checkpoint you plan to retain. A save interrupted by
a full disk can leave a `tmp-checkpoint-*` directory. Resume selects a
published `checkpoint-*` directory. If you choose to cap retention with
`SAVE_TOTAL_LIMIT`, older checkpoints are pruned after a new checkpoint
finishes saving, so the next save still needs room to write.

## Evaluate the full-instruction baseline

With the AirVLN simulator service running on port 31000, use:

```bash
bash scripts/navigation/eval_aerialvln_s.sh --episodes 5
```

The launcher uses physical GPU 2, checkpoint-92000, val_seen, recent history
and a 500-step budget. Set `AERIALVLN_S_EVAL_GPU` or
`AERIALVLN_S_EVAL_CHECKPOINT` to select a different device or checkpoint.
