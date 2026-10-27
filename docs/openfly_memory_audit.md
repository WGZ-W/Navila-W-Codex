# OpenFly CPU memory audit and bounded input pipeline

## Confirmed failure versus source attribution

The October 23 20:14 kernel report confirms a **global host-RAM OOM** killing
training rank 1 (PID 3683460), with approximately 60.9 GiB anonymous RSS in
that process. It is not a CUDA OOM. The old training log reached step 8494,
after successfully saving checkpoint 8400. Consequently a checkpoint-save
spike is not established as the immediate cause of that particular kill.

The run logged `shuffle=False`: neither episode nor step shuffle buffering
was active. Reducing their sizes alone could not fix its active input queues.

## Implemented bounds

`llava/data/rlds_pipeline.py` controls the RLDS adapter's TFDS read config and
dataset options. The safe defaults apply to both frozen and LoRA training:

| Environment variable | Default | Meaning |
| --- | ---: | --- |
| `OPENFLY_RLDS_READ_CYCLE_LENGTH` | 1 | Concurrent TFRecord file datasets |
| `OPENFLY_RLDS_READ_BLOCK_LENGTH` | 1 | Records per file-interleave block |
| `OPENFLY_RLDS_READ_PARALLEL_CALLS` | 1 | File-interleave parallel calls |
| `OPENFLY_RLDS_DECODE_PARALLEL_CALLS` | 1 | Outer episode parse/decode parallel calls |
| `OPENFLY_RLDS_CYCLE_LENGTH` | 2 | Active episode datasets when flattening steps |
| `OPENFLY_RLDS_PARALLEL_CALLS` | 1 | Episode-to-step interleave parallel calls |
| `OPENFLY_RLDS_PREFETCH` | 1 | Final raw-step queue; 0 disables it |
| `OPENFLY_RLDS_THREADPOOL_SIZE` | 4 | Private tf.data thread pool per process |

TFDS implicit `prefetch(AUTOTUNE)` and auto-cache are disabled. Dataset options
disable autotuning, automatic prefetch injection and automatic parallelization
of sequential maps, and limit intra-op parallelism to 1. The file-read byte
buffer is 8 MiB per reader; this does **not** cap the size of one large record.
TFDS's nested `Dataset` feature still creates its own decoding map; the options
and private thread-pool bounds also constrain that pipeline. These settings
bound queues/concurrency, not total process RSS or arbitrary episode size.

No rank-level sharding change is included. Accelerate still performs the
existing downstream sharding; adding source sharding requires preventing a
second shard operation and rechecking lengths and sample coverage.

## Real-data CPU probes, October 26

All probes used the same local `vln_history` dataset, complete offline IGKS
index and checkpoint-8400 image processor. Each process was restricted to CPU,
with a 6 GiB RSS watchdog and 120-second watchdog, requested 128 raw samples,
and simulated 100 ms consumer latency per sample. Image preprocessing was
enabled; **no LLM, optimizer, backward pass or GPU was loaded**. Tokenization
was not included. These are input-pipeline measurements, not full training
memory or throughput benchmarks. File ordering differs between reader configs,
so these are not identical-frame comparisons.

| Configuration | Observed result |
| --- | --- |
| Old TFDS defaults + old 16-episode AUTOTUNE interleave | RSS reached 6.06 GiB before the first sample; watchdog stopped this probe |
| Old pipeline, only TFDS implicit prefetch disabled | RSS exceeded 6 GiB before the first sample; watchdog stopped this probe |
| Implicit prefetch disabled + serial file read/decode; old 16-episode AUTOTUNE interleave retained | 128 samples completed; peak RSS 4.63 GiB |
| New bounded reader, options and 2-episode interleave | 128 samples completed; peak RSS 2.52 GiB; final RSS 2.22 GiB |

This demonstrates that **the input pipeline itself can expand substantially
without any 8B model present**, and that disabling the final/implicit prefetch
alone is insufficient. Parallel file reading/episode decoding is a material
source, with further savings from the bounded episode expansion/options.
The experiment does not assign exact byte ownership to individual TensorFlow
C++ queues and does not prove that four-GPU training is now OOM-free.

Measurements in the new bounded process:

* After framework imports: RSS approximately 0.98 GiB.
* Before/after loading all 483052 index records: 0.98 -> 1.26 GiB; about
  0.28 GiB additional RSS. Python dictionaries/lists duplicate per rank,
  but this is not enough to explain a 60.9 GiB process by itself.
* One decoded raw step's logical array payload: approximately 1.58 MiB.
  Its 8 history frames alone account for approximately 1.15 MiB. Offline IGKS
  selects 4 frames **after** loading that full history; it does not shrink
  serialized episode records. `image_2` and `image_3` are also still decoded.
* Current-image plus padded history FP32 pixel tensors: 8.44 MiB per sample.
  These are logical payloads, not estimates of all transient allocations.
* Input-iteration RSS approximately 2.18-2.26 GiB at recorded checkpoints.

Raw records are under `logs/rlds_memory/` in the directories
`bounded-20261026-audit`, `legacy-20261026-audit`,
`no-tfds-prefetch-20261026-audit`, and `serial-reader-20261026-audit`.
Exit code 3 in legacy probes is the diagnostic watchdog, not a system OOM.

## Other substantial objects identified in source

1. **Model construction and CPU-to-GPU transfer.** Checkpoint headers contain
   about 14.96 GiB of BF16 LLM weights and 0.80 GiB of BF16 vision weights,
   plus navigation branches. Those weights are generally GPU-resident during
   DDP training; their serialized size is not proof of ongoing CPU occupancy.
   The new before/after-load and train-begin records distinguish staging RAM
   from actual parameter residency.
2. **Full-model serialization.** Frozen-mode checkpoints still save all model
   weights. In particular `safe_save_model_for_hf_trainer()` at final export
   materializes a full CPU state dictionary before saving. Approximately
   16 GiB of weight storage may coexist there when the source is GPU-resident.
   Intermediate saves can also have serialization transients. This format is
   unchanged; new records identify save-related peaks. LoRA mode already saves
   adapters and trainable branches only.
3. **Offline index dictionaries.** Roughly 0.28 GiB measured additional RSS per
   process. A compact/mmap representation could reduce it, but it is lower
   priority than uncontrolled episode read/decode queues.
4. **Late Accelerate sharding.** Every rank constructs a separate upstream
   input pipeline and transforms elements before selecting its slice. This
   repeats work and buffers; it is not corrected by reducing GPU microbatch.

The inspected per-step Python lists in multimodal preparation are local to a
forward pass, and numerical-check values are detached scalars cleared on the
next call. No unbounded history of image batches or loss graphs was found in
those paths. This is source inspection, not a complete heap/native-allocation
proof that no leak exists.

## Memory records during actual training

The launcher exports `OPENFLY_MEMORY_LOG_DIR` defaulting to
`OUTPUT_DIR/logs/memory-RUN_ID`. Each rank/PID writes a separate append-only
JSONL. Set it to the empty string to disable recording. The default sampling
interval is 5 seconds (`OPENFLY_MEMORY_LOG_INTERVAL`); training milestones are
also recorded every 50 optimizer steps (`OPENFLY_MEMORY_LOG_STEPS`).

Records include RSS, PSS/USS where supported, anonymous/file/shared RSS,
maximum RSS, host available RAM/swap, and cgroup current/peak usage where
readable. Cgroup values cover the **whole session**, not just this rank; do
not sum them across ranks. RSS can double-count shared pages: prefer PSS
when comparing physical residency across processes. The cgroup peak is
cumulative and must not be attributed to a new run without a baseline.

Milestones cover model load, offline-index load, pipeline creation, first and
every 1000th raw transformation, train begin/optimizer allocation, model saves,
optimizer/RNG checkpoint completion, and final CPU export. Model inventories
count parameter bytes by component and device without copying weights; CUDA
allocated/reserved bytes are included at training callback milestones.
Background samples use the most recent milestone as their `phase`; that is
not a live Python stack or precise allocation attribution. Sampling may miss
short peaks, and logs cannot be finalized after SIGKILL.

## Reproduce the CPU probe safely

```bash
conda activate navila
cd /mnt/sdc/weiguanzhao/Navila-W-Codex
python scripts/profile_openfly_rlds_memory.py \
  --cache /mnt/sdc/weiguanzhao/OpenFly-rlds-my/igks_train.jsonl \
  --image-processor checkpoints/navila-openfly-action-head-offline-fp32-restart/checkpoint-8400/vision_tower \
  --steps 128 --delay-ms 100 --max-rss-gib 6 --max-seconds 120
```

`--legacy` opts into the old pipeline **only inside this diagnostic**. Optional
legacy ablations are `--disable-tfds-prefetch` and `--serial-reader`. The
watchdog exits only its own diagnostic process on budget violation; it is a
periodic check, not an OS-enforced RSS ceiling. It never signals user jobs.

## Resume and consistency

The existing training command automatically uses the new bounds on restart.
Keep four GPUs, microbatch 1 and accumulation 16 for the previous effective
batch of 64; keep `TRAIN_MODE=frozen` for the old optimizer/checkpoints.

Episode IDs, original step indices, raw sample counts, first actions and
terminal STOP samples, frame masks and offline-cache schema/fingerprints are
unchanged. Existing offline indexes can be reused. Tests exercise first/last
steps and coverage for online/offline/disabled IGKS and both shuffle settings.

**Reader/interleave settings change sample order**, even when shuffle is off.
Do not claim bit-for-bit data-position continuation. Appending
`--ignore_data_skip True` avoids replaying the earlier RLDS samples, while
restoring optimizer/scheduler/global-step/RNG state; it restarts the stream and
repeats some samples. Merely lowering `MAX_STEPS` in an existing run can change
its LR schedule and should not be used as an innocuous memory-only test.

The defaults prioritize memory safety over throughput. Increase one bounded
parameter at a time only after the new per-rank logs show stable residency.
