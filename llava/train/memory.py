"""Memory checkpoints around optimizer allocation and training progress."""

import os

import torch
from transformers import TrainerCallback

from llava.memory import model_memory_inventory, payload_bytes, record_memory


class TrainingMemoryCallback(TrainerCallback):
    def __init__(self):
        self.steps = int(os.environ.get("OPENFLY_MEMORY_LOG_STEPS", "50"))
        if self.steps <= 0:
            raise ValueError("OPENFLY_MEMORY_LOG_STEPS must be positive")

    @staticmethod
    def snapshot(stage, args, state, optimizer=None, **details):
        if optimizer is not None:
            details["optimizer_tensor_bytes"] = payload_bytes(optimizer.state)
        if args.device.type == "cuda":
            if os.environ.get("OPENFLY_BENCHMARK_SYNC") == "1":
                # Opt-in timing fence for controlled short runs only.
                torch.cuda.synchronize(args.device)
            details["gpu_allocated_bytes"] = torch.cuda.memory_allocated(args.device)
            details["gpu_reserved_bytes"] = torch.cuda.memory_reserved(args.device)
            details["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
            details["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(args.device)
        row = record_memory(stage, global_step=state.global_step, **details)
        if row is not None:
            print(
                f"[CPU memory] rank={row['rank']} step={state.global_step} stage={stage} "
                f"RSS={row['rss_bytes'] / 2**30:.3f} GiB PSS={row.get('pss_bytes', 0) / 2**30:.3f} GiB",
                flush=True,
            )

    def on_train_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
        self.snapshot("train_begin", args, state, optimizer, model_parameters=model_memory_inventory(model))

    def on_step_end(self, args, state, control, optimizer=None, **kwargs):
        if state.global_step == 1 or state.global_step % self.steps == 0:
            self.snapshot("train_step_end", args, state, optimizer)

    def on_save(self, args, state, control, optimizer=None, **kwargs):
        self.snapshot("checkpoint_state_saved", args, state, optimizer)

    def on_train_end(self, args, state, control, optimizer=None, **kwargs):
        self.snapshot("train_end", args, state, optimizer)
