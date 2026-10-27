#!/usr/bin/env python3
"""CPU-only RLDS probe: no LLM, no training, bounded step/time/RSS budgets.

--legacy reproduces the old input pipeline only for an isolated comparison.
The watchdog terminates this probe itself if it exceeds its RSS/time budget;
it never signals other training processes. This is not an OS-enforced limit.
"""

import argparse
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def legacy_steps(dataset, disable_tfds_prefetch=False, serial_reader=False):
    import tensorflow as tf
    import tensorflow_datasets as tfds

    tf.config.set_visible_devices([], "GPU")
    builder = tfds.builder(dataset.DATASET_NAME, data_dir=str(dataset.data_root))
    read_kwargs = {"shuffle_seed": 42, "skip_prefetch": disable_tfds_prefetch}
    if serial_reader:
        read_kwargs.update(
            interleave_cycle_length=1,
            interleave_block_length=1,
            num_parallel_calls_for_interleave_files=1,
            num_parallel_calls_for_decode=1,
        )
    episodes = builder.as_dataset(split="train", shuffle_files=False, read_config=tfds.ReadConfig(**read_kwargs))
    steps = episodes.interleave(
        lambda episode: episode["steps"]
        .enumerate()
        .map(lambda index, step: (episode["episode_metadata"]["episode_id"], index, step)),
        cycle_length=16,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    ).prefetch(2)
    yield from tfds.as_numpy(steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/mnt/sdc/weiguanzhao/OpenFly-rlds-my")
    parser.add_argument("--cache", help="Existing offline IGKS JSONL; omit to measure raw loading without the index")
    parser.add_argument("--image-processor", help="Local vision processor directory; enables image preprocessing")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--delay-ms", type=float, default=0, help="Simulated consumer latency per raw sample")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--disable-tfds-prefetch", action="store_true", help="Legacy-only queue ablation")
    parser.add_argument("--serial-reader", action="store_true", help="Legacy-only file-read/decode ablation")
    parser.add_argument("--max-rss-gib", type=float, default=6)
    parser.add_argument("--max-seconds", type=float, default=120)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.steps <= 0 or not 0 < args.max_rss_gib <= 16 or not 0 < args.max_seconds <= 600:
        parser.error("steps must be positive; RSS budget must be in (0,16] GiB and time budget in (0,600] seconds")
    if not 0 <= args.delay_ms <= 1000:
        parser.error("delay-ms must be in [0,1000]")
    if (args.disable_tfds_prefetch or args.serial_reader) and not args.legacy:
        parser.error("diagnostic ablation flags require --legacy")

    # Enforce CPU-only before importing any frameworks, including indirect imports.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    mode = "legacy" if args.legacy else "bounded"
    directory = args.output_dir or str(ROOT / "logs" / "rlds_memory" / f"{mode}-{time.strftime('%Y%m%d-%H%M%S')}")
    os.environ["OPENFLY_MEMORY_LOG_DIR"] = directory
    os.environ["OPENFLY_MEMORY_LOG_INTERVAL"] = "1"
    from llava.memory import get_memory_recorder, payload_bytes, record_memory

    recorder = get_memory_recorder()
    print(f"CPU-only {mode} input probe; memory records: {recorder.path}", flush=True)
    stopped = threading.Event()
    started = time.monotonic()

    def watchdog():
        import psutil

        process = psutil.Process()
        while not stopped.wait(0.25):
            rss = process.memory_info().rss
            if rss > args.max_rss_gib * 2**30 or time.monotonic() - started > args.max_seconds:
                record_memory(
                    "probe_budget_exceeded", rss_budget_gib=args.max_rss_gib, time_budget_seconds=args.max_seconds
                )
                print(
                    "Probe exceeded its RSS/time budget; stopping this diagnostic process only",
                    file=sys.stderr,
                    flush=True,
                )
                os._exit(3)

    guard = threading.Thread(target=watchdog, daemon=True)
    guard.start()
    iterator = None
    try:
        record_memory("probe_before_framework_imports")
        from llava.data.openfly import OpenFlyRLDSActionDataset
        from llava.train.args import DataArguments

        record_memory("probe_after_framework_imports")
        data_args = DataArguments(igks_mode="offline" if args.cache else "disabled", igks_keyframe_cache=args.cache)
        dataset = OpenFlyRLDSActionDataset(
            args.data_root, None, None, data_args, SimpleNamespace(do_train=False, seed=42)
        )
        record_memory("probe_after_dataset_init")
        if args.image_processor:
            from transformers import AutoImageProcessor

            data_args.image_processor = AutoImageProcessor.from_pretrained(args.image_processor, local_files_only=True)
            record_memory("probe_after_image_processor")
        record_memory(
            "probe_before_iteration",
            mode=mode,
            disable_tfds_prefetch=args.disable_tfds_prefetch,
            serial_reader=args.serial_reader,
        )
        iterator = iter(
            legacy_steps(dataset, args.disable_tfds_prefetch, args.serial_reader)
            if args.legacy
            else dataset._iter_raw_steps()
        )
        max_raw = max_processed = 0
        count = 0
        for index in range(args.steps):
            try:
                episode, step_index, step = next(iterator)
            except StopIteration:
                break
            count += 1
            raw = payload_bytes(step)
            max_raw = max(max_raw, raw)
            processed = 0
            if args.cache or args.image_processor:
                instruction = dataset._decode_instruction(step["language_instruction"])
                frames, mask = dataset._history_images(step, instruction, str(int(episode)), int(step_index))
                if args.image_processor:
                    from PIL import Image

                    history = dataset._preprocess_history(frames, mask)
                    current = data_args.image_processor.preprocess(
                        Image.fromarray(step["observation"]["image_1"]).convert("RGB"), return_tensors="pt"
                    )["pixel_values"]
                    processed = payload_bytes((current, history))
                    max_processed = max(max_processed, processed)
                    del current, history
                del frames, mask
            if index == 0 or count % 16 == 0 or count == args.steps:
                row = record_memory(
                    "probe_step",
                    raw_samples=count,
                    episode_id=str(int(episode)),
                    step_index=int(step_index),
                    raw_payload_bytes=raw,
                    processed_image_bytes=processed,
                )
                print(f"samples={count} RSS={row['rss_bytes']/2**30:.3f} GiB raw={raw/2**20:.3f} MiB", flush=True)
            del step
            if args.delay_ms:
                time.sleep(args.delay_ms / 1000)
        row = record_memory(
            "probe_finished", samples=count, max_raw_payload_bytes=max_raw, max_processed_image_bytes=max_processed
        )
        print(
            f"Finished {count} samples; peak RSS={row['peak_rss_bytes']/2**30:.3f} GiB; records={recorder.path}",
            flush=True,
        )
    finally:
        if iterator is not None:
            iterator.close()
        stopped.set()
        guard.join(timeout=1)
        recorder.close()


if __name__ == "__main__":
    main()
