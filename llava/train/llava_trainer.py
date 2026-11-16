# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
# This file is modified from https://github.com/haotian-liu/LLaVA/


import json
import os
import random
import time
import weakref
from types import SimpleNamespace
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import ConcatDataset, Dataset, DistributedSampler, IterableDataset, RandomSampler, Sampler
from transformers import PreTrainedModel, Trainer, TrainerCallback
from transformers.modeling_utils import unwrap_model
from transformers.trainer import ALL_LAYERNORM_LAYERS  # ShardedDDPOption,
from transformers.trainer import get_parameter_names, has_length, is_sagemaker_mp_enabled, logger

from llava.train.sequence_parallel import get_pg_manager
from llava.train.checkpoint import validate_split_checkpoint
from llava.memory import get_memory_recorder, record_memory
from llava.train.memory import TrainingMemoryCallback
from llava.model.openfly_lora import is_openfly_lora, read_openfly_lora, save_openfly_lora
from llava.train.numerics import FiniteParametersCallback, check_gradient_norm, check_named_tensors, require_finite
from llava.trl.trainer import DPOTrainer


def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                print(name, "no ignore status")
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


def get_decay_parameter_names(model):
    candidates = set(get_parameter_names(model, ALL_LAYERNORM_LAYERS))
    return {
        name for name, parameter in model.named_parameters()
        if name in candidates and "bias" not in name and not getattr(parameter, "_no_weight_decay", False)
    }


def get_peft_state_non_lora_maybe_zero_3(named_params, require_grad_only=True):
    to_return = {k: t for k, t in named_params if "lora_" not in k}
    if require_grad_only:
        to_return = {k: t for k, t in to_return.items() if t.requires_grad}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True, name=k).cpu() for k, v in to_return.items()}
    return to_return


def split_to_even_chunks(indices, lengths, num_chunks):
    """
    Split a list of indices into `chunks` chunks of roughly equal lengths.
    """

    if len(indices) % num_chunks != 0:
        return [indices[i::num_chunks] for i in range(num_chunks)]

    num_indices_per_chunk = len(indices) // num_chunks

    chunks = [[] for _ in range(num_chunks)]
    chunks_lengths = [0 for _ in range(num_chunks)]
    for index in indices:
        shortest_chunk = chunks_lengths.index(min(chunks_lengths))
        chunks[shortest_chunk].append(index)
        chunks_lengths[shortest_chunk] += lengths[index]
        if len(chunks[shortest_chunk]) == num_indices_per_chunk:
            chunks_lengths[shortest_chunk] = float("inf")

    return chunks


def get_modality_length_grouped_indices(lengths, batch_size, world_size, generator=None):
    # We need to use torch for the random part as a distributed sampler will set the random seed for torch.
    assert all(l != 0 for l in lengths), "Should not have zero length."
    if all(l > 0 for l in lengths) or all(l < 0 for l in lengths):
        # all samples are in the same modality
        return get_length_grouped_indices(lengths, batch_size, world_size, generator=generator)
    mm_indices, mm_lengths = zip(*[(i, l) for i, l in enumerate(lengths) if l > 0])
    lang_indices, lang_lengths = zip(*[(i, -l) for i, l in enumerate(lengths) if l < 0])

    mm_shuffle = [mm_indices[i] for i in get_length_grouped_indices(mm_lengths, batch_size, world_size, generator=None)]
    lang_shuffle = [
        lang_indices[i] for i in get_length_grouped_indices(lang_lengths, batch_size, world_size, generator=None)
    ]
    megabatch_size = world_size * batch_size
    mm_megabatches = [mm_shuffle[i : i + megabatch_size] for i in range(0, len(mm_shuffle), megabatch_size)]
    lang_megabatches = [lang_shuffle[i : i + megabatch_size] for i in range(0, len(lang_shuffle), megabatch_size)]

    last_mm = mm_megabatches[-1]
    last_lang = lang_megabatches[-1]
    additional_batch = last_mm + last_lang
    megabatches = mm_megabatches[:-1] + lang_megabatches[:-1]
    megabatch_indices = torch.randperm(len(megabatches), generator=generator)
    megabatches = [megabatches[i] for i in megabatch_indices]

    if len(additional_batch) > 0:
        megabatches.append(sorted(additional_batch))

    return [i for megabatch in megabatches for i in megabatch]


def get_length_grouped_indices(lengths, batch_size, world_size, generator=None, merge=True):
    # We need to use torch for the random part as a distributed sampler will set the random seed for torch.
    indices = torch.randperm(len(lengths), generator=generator)
    megabatch_size = world_size * batch_size
    megabatches = [indices[i : i + megabatch_size].tolist() for i in range(0, len(lengths), megabatch_size)]
    megabatches = [sorted(megabatch, key=lambda i: lengths[i], reverse=True) for megabatch in megabatches]
    megabatches = [split_to_even_chunks(megabatch, lengths, world_size) for megabatch in megabatches]

    return [i for megabatch in megabatches for batch in megabatch for i in batch]


class VILADistributedSampler(DistributedSampler):
    """This class is implemented by Jason Lu."""

    def __init__(
        self,
        dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        batch_size=None,
        # NOTE: this is the total size but not per-worker
        sample_len_list=None,
        force_accumulation=True,
        sp_degree: int = 1,
    ) -> None:
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= num_replicas or rank < 0:
            raise ValueError(
                "Invalid rank {}, rank should be in the interval" " [0, {}]".format(rank, num_replicas - 1)
            )
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.drop_last = True  # always True
        self.sp_degree = max(1, sp_degree)
        self.bs_divisible_by_sp = batch_size % self.sp_degree == 0

        # Consider sequence parallelism
        if self.sp_degree > 1:  # Sequence Parallelism is enabled
            PROCESS_GROUP_MANAGER = get_pg_manager()
            self.dp_rank = PROCESS_GROUP_MANAGER.dp_rank
            self.dp_num_replicas = num_replicas // sp_degree
            self.corresponding_ranks = list(range(self.dp_rank * self.sp_degree, (self.dp_rank + 1) * self.sp_degree))
        else:
            self.dp_rank = rank
            self.dp_num_replicas = num_replicas

        self.batch_size = batch_size
        self.global_batch_size = batch_size * self.dp_num_replicas

        # NOTE: org_ is without drop last
        self.org_sample_len_list = self.per_replica_samples = sample_len_list
        assert sum(sample_len_list) == len(self.dataset)

        if self.drop_last:  # type: ignore[arg-type]
            self.per_replica_samples = [
                sample_len
                // (self.num_replicas * self.batch_size // self.sp_degree)
                * self.batch_size
                // self.sp_degree
                for sample_len in self.per_replica_samples
            ]
            self.num_samples = sum(self.per_replica_samples)
        else:
            raise NotImplementedError

        self.total_size = self.num_samples * self.num_replicas
        self.total_samples = [samples * self.num_replicas for samples in self.per_replica_samples]

        self.shuffle = shuffle
        self.seed = seed

        # whether to force accumulate
        self.force_accumulation = force_accumulation

    def __iter__(self):

        indices = list(range(len(self.dataset)))

        # 1. split the full indices first (note: without drop last at this moment)
        indices_list = []
        for i in range(len(self.org_sample_len_list)):
            indices_list.append(
                indices[sum(self.org_sample_len_list[:i]) : sum(self.org_sample_len_list[:i]) + self.total_samples[i]]
            )

        assert sum([len(indices) for indices in indices_list]) == self.total_size, (
            sum([len(indices) for indices in indices_list]),
            self.total_size,
        )

        if (
            self.sp_degree > 1 and self.bs_divisible_by_sp
        ):  # Sequence Parallelism is enabled, to ensure the same behavior as data parallelism
            dp_indices_dict = {}  # {rank: indices_list}
            all_indices_dict = {}  # {rank: all_indices}

            for i in self.corresponding_ranks:
                dp_indices_list = []
                for idx, indices in enumerate(indices_list):
                    dp_indices_list.append(
                        indices[i * self.per_replica_samples[idx] : (i + 1) * self.per_replica_samples[idx]]
                    )

                random.seed(self.seed + self.epoch)
                for indice in range(len(dp_indices_list)):
                    random.shuffle(dp_indices_list[indice])

                dp_indices_dict[i] = dp_indices_list.copy()

            for rank, dp_indices_list in dp_indices_dict.items():
                dp_indices_list = sorted(dp_indices_list, key=lambda x: -len(x))
                dp_all_indices = [-1] * self.num_samples
                indices_available = list(range(self.num_samples))

                for indice in dp_indices_list:

                    original_indices = range(len(indice))
                    transformed_indices = [idx * len(indices_available) // len(indice) for idx in original_indices]

                    mapped_indices = [indices_available[idx] for idx in transformed_indices]
                    # update indices_available
                    for idx in reversed(transformed_indices):
                        del indices_available[idx]
                    for i, idx in enumerate(mapped_indices):
                        dp_all_indices[idx] = indice[i]

                all_indices_dict[rank] = dp_all_indices

            # Interleaving Merge
            merged_indices = []
            interleaved_indices = []
            for item_idx in range(len(all_indices_dict[self.corresponding_ranks[0]])):
                for rank in self.corresponding_ranks:
                    interleaved_indices.append(all_indices_dict[rank][item_idx])
            merged_indices.append(interleaved_indices)

            all_indices = merged_indices[0]
        else:
            # let's first do subsample
            for idx, indices in enumerate(indices_list):
                indices_list[idx] = indices[
                    self.rank * self.per_replica_samples[idx] : (self.rank + 1) * self.per_replica_samples[idx]
                ]

            random.seed(self.seed + self.epoch)
            for indice in range(len(indices_list)):
                random.shuffle(indices_list[indice])

            indices_list = sorted(indices_list, key=lambda x: -len(x))
            all_indices = [-1] * self.num_samples
            indices_available = list(range(self.num_samples))

            for indice in indices_list:

                original_indices = range(len(indice))
                transformed_indices = [idx * len(indices_available) // len(indice) for idx in original_indices]

                mapped_indices = [indices_available[idx] for idx in transformed_indices]
                # update indices_available
                for idx in reversed(transformed_indices):
                    del indices_available[idx]
                for i, idx in enumerate(mapped_indices):
                    all_indices[idx] = indice[i]
        assert -1 not in all_indices
        return iter(all_indices)


class LongVILADistributedSampler(VILADistributedSampler):
    """This class is implemented by Yukang Chen."""

    def __iter__(self):
        def batch_shuffle(indices):
            batch_indices = list(range(indices[0] // self.batch_size, indices[-1] // self.batch_size + 1))
            random.shuffle(batch_indices)
            indices_shuffled = [
                batch_indices[i // self.batch_size] * self.batch_size + index % self.batch_size
                for i, index in enumerate(indices)
            ]
            return indices_shuffled

        indices = list(range(len(self.dataset)))

        # 1. split the full indices first (note: without drop last at this moment)
        indices_list = []
        for i in range(len(self.org_sample_len_list)):
            indices_list.append(
                indices[sum(self.org_sample_len_list[:i]) : sum(self.org_sample_len_list[:i]) + self.total_samples[i]]
            )

        assert sum([len(indices) for indices in indices_list]) == self.total_size, (
            sum([len(indices) for indices in indices_list]),
            self.total_size,
        )

        if self.sp_degree > 1:  # Sequence Parallelism is enabled, to ensure the same behavior as data parallelism
            dp_indices_dict = {}  # {rank: indices_list}
            all_indices_dict = {}  # {rank: all_indices}

            for i in self.corresponding_ranks:
                dp_indices_list = []
                for idx, indices in enumerate(indices_list):
                    dp_indices_list.append(
                        indices[i * self.per_replica_samples[idx] : (i + 1) * self.per_replica_samples[idx]]
                    )

                random.seed(self.seed + self.epoch)
                for indice in range(len(dp_indices_list)):
                    batch_shuffle(dp_indices_list[indice])

                dp_indices_dict[i] = dp_indices_list.copy()

            for rank, dp_indices_list in dp_indices_dict.items():
                dp_indices_list = sorted(dp_indices_list, key=lambda x: -len(x))
                dp_all_indices = [-1] * self.num_samples
                indices_available = list(range(self.num_samples))

                for indice in dp_indices_list:

                    original_indices = range(len(indice))
                    transformed_indices = [idx * len(indices_available) // len(indice) for idx in original_indices]

                    mapped_indices = [indices_available[idx] for idx in transformed_indices]
                    # update indices_available
                    for idx in reversed(transformed_indices):
                        del indices_available[idx]
                    for i, idx in enumerate(mapped_indices):
                        dp_all_indices[idx] = indice[i]

                all_indices_dict[rank] = dp_all_indices

            # Interleaving Merge
            merged_indices = []
            interleaved_indices = []
            for item_idx in range(len(all_indices_dict[self.corresponding_ranks[0]])):
                for rank in self.corresponding_ranks:
                    interleaved_indices.append(all_indices_dict[rank][item_idx])
            merged_indices.append(interleaved_indices)

            all_indices = merged_indices[0]
        else:
            # let's first do subsample
            for idx, indices in enumerate(indices_list):
                indices_list[idx] = indices[
                    self.rank * self.per_replica_samples[idx] : (self.rank + 1) * self.per_replica_samples[idx]
                ]

            random.seed(self.seed + self.epoch)
            for indice in range(len(indices_list)):
                batch_shuffle(indices_list[indice])

            indices_list = sorted(indices_list, key=lambda x: -len(x))
            all_indices = [-1] * self.num_samples
            indices_available = list(range(self.num_samples))
            for indice in indices_list:
                original_indices = range(len(indice))
                transformed_indices = [idx * len(indices_available) // len(indice) for idx in original_indices]
                mapped_indices = [indices_available[idx] for idx in transformed_indices]
                # update indices_available
                for idx in reversed(transformed_indices):
                    del indices_available[idx]
                for i, idx in enumerate(mapped_indices):
                    all_indices[idx] = indice[i]
        assert -1 not in all_indices
        return iter(all_indices)


class LengthGroupedSampler(Sampler):
    r"""
    Sampler that samples indices in a way that groups together features of the dataset of roughly the same length while
    keeping a bit of randomness.
    """

    def __init__(
        self,
        batch_size: int,
        world_size: int,
        lengths: Optional[List[int]] = None,
        generator=None,
        group_by_modality: bool = False,
    ):
        if lengths is None:
            raise ValueError("Lengths must be provided.")

        self.batch_size = batch_size
        self.world_size = world_size
        self.lengths = lengths
        self.generator = generator
        self.group_by_modality = group_by_modality

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        if self.group_by_modality:
            indices = get_modality_length_grouped_indices(
                self.lengths, self.batch_size, self.world_size, generator=self.generator
            )
        else:
            indices = get_length_grouped_indices(
                self.lengths, self.batch_size, self.world_size, generator=self.generator
            )
        return iter(indices)


class VILADPOTrainer(DPOTrainer):
    def _get_train_sampler(self) -> Optional[torch.utils.data.Sampler]:
        if self.train_dataset is None or not has_length(self.train_dataset):
            return None

        # Always using Jason's sampler.
        sample_len_list = self.args.sample_lens
        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
        num_replicas = self.args.world_size
        rank = self.args.process_index
        return VILADistributedSampler(
            self.train_dataset,
            num_replicas=num_replicas,
            rank=rank,
            seed=seed,
            batch_size=self.args.train_batch_size,
            sample_len_list=sample_len_list,
            sp_degree=self.args.seq_parallel_size,
        )

    def _get_eval_sampler(self, eval_dataset: Dataset) -> Optional[torch.utils.data.Sampler]:
        if self.eval_dataset is None or not has_length(self.eval_dataset):
            return None

        # Always using Jason's sampler.
        sample_len_list = self.args.eval_sample_lens
        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
        return VILADistributedSampler(
            eval_dataset,
            num_replicas=self.args.world_size,
            rank=self.args.process_index,
            seed=seed,
            batch_size=self.args.eval_batch_size,
            sample_len_list=sample_len_list,
        )

    def create_optimizer(self):
        """
        Setup the optimizer.

        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through `optimizers`, or subclass and override this method in a subclass.
        """
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()
        # if self.sharded_ddp == ShardedDDPOption.SIMPLE:
        #     return super().create_optimizer()

        opt_model = self.model

        if self.optimizer is None:
            decay_parameters = get_decay_parameter_names(opt_model)
            if self.args.mm_projector_lr is not None:
                projector_parameters = [name for name, _ in opt_model.named_parameters() if "mm_projector" in name]
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n not in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.mm_projector_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n not in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.mm_projector_lr,
                    },
                ]
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n not in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                ]

            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)

            if 0:  # self.sharded_ddp == ShardedDDPOption.SIMPLE:
                self.optimizer = OSS(
                    params=optimizer_grouped_parameters,
                    optim=optimizer_cls,
                    **optimizer_kwargs,
                )
            else:
                self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
                if optimizer_cls.__name__ == "Adam8bit":
                    import bitsandbytes

                    manager = bitsandbytes.optim.GlobalOptimManager.get_instance()

                    skipped = 0
                    for module in opt_model.modules():
                        if isinstance(module, nn.Embedding):
                            skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                            logger.info(f"skipped {module}: {skipped/2**20}M params")
                            manager.register_module_override(module, "weight", {"optim_bits": 32})
                            logger.debug(f"bitsandbytes: will optimize {module} in fp32")
                    logger.info(f"skipped: {skipped/2**20}M params")

        return self.optimizer

    def save_model(self, output_dir: Optional[str], _internal_call: bool):
        ## save tuned model separately
        if self.is_deepspeed_enabled:
            state_dict = self.accelerator.get_state_dict(self.deepspeed)
        else:
            # TODO(ligeng): fix save_model for multi-node training on large models (e.g., Llama-70b)
            state_dict = self.model.state_dict()

        if self.args.should_save:
            return self.model.save_pretrained(output_dir, state_dict=state_dict)


class _SplitResumeBatchStateCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = weakref.proxy(trainer)

    def on_train_begin(self, args, state, control, **kwargs):
        self.trainer._pending_numerical_checks.clear()
        self.trainer._numerical_update_checked = False
        if self.trainer._resuming_split_checkpoint:
            state.train_batch_size = self.trainer._train_batch_size


class LLaVATrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._numerical_checks = {}
        self._pending_numerical_checks = {}
        self._defer_numerical_checks = False
        self._numerical_update_checked = False
        self._numerical_optimizer = None
        self._numerical_optimizer_hook = None
        mode = getattr(self.args, "nonfinite_check_mode", "strict")
        if mode not in ("strict", "step"):
            raise ValueError("nonfinite_check_mode must be strict or step")
        self._step_numerical_checks = getattr(self.args, "fail_on_nonfinite", False) and mode == "step"
        if self._step_numerical_checks and (
            self.is_deepspeed_enabled or self.is_fsdp_enabled or self.args.fp16 or self.use_apex
            or is_sagemaker_mp_enabled()
        ):
            raise ValueError("Step non-finite checks support FP32/BF16 DDP/CPU training; use strict for other backends")
        self._last_grad_norm = None
        self._numerical_hook_handles = []
        self._resuming_split_checkpoint = False
        self.add_callback(_SplitResumeBatchStateCallback(self))
        if get_memory_recorder() is not None:
            self.add_callback(TrainingMemoryCallback())
        if getattr(self.args, "fail_on_nonfinite", False):
            self.add_callback(FiniteParametersCallback())
            for name in ("mm_projector", "history_mamba", "history_projector", "action_head"):
                module = getattr(unwrap_model(self.model), name, None)
                if module is not None:
                    def record_finiteness(module, inputs, output, stage=name):
                        if torch.is_tensor(output):
                            status = {stage: torch.isfinite(output.detach()).all()}
                            if self._defer_numerical_checks:
                                self._merge_pending_checks(status)
                            else:
                                self._numerical_checks.update(status)
                    self._numerical_hook_handles.append(module.register_forward_hook(record_finiteness))
        if self._step_numerical_checks:
            original_clip = self.accelerator.clip_grad_norm_
            trainer_ref = weakref.proxy(self)

            def checked_clip(*args, **kwargs):
                norm = original_clip(*args, **kwargs)
                trainer_ref._finish_step_checks(norm)
                return norm

            self.accelerator.clip_grad_norm_ = checked_clip
            if self.optimizer is not None:
                self._install_numerical_optimizer_hook()

    def _merge_pending_checks(self, checks):
        for name, status in checks.items():
            previous = self._pending_numerical_checks.get(name)
            self._pending_numerical_checks[name] = status.detach() if previous is None else previous & status.detach()

    def _finish_step_checks(self, total_norm=None):
        """Coordinate once at the update boundary, including short accumulation windows."""
        if self._numerical_update_checked:
            return
        if total_norm is None:
            # Fallback for max_grad_norm=0 or clipping paths outside Accelerate.
            norm = check_gradient_norm(
                self.model, self.args.device, self.state.global_step, checks=self._pending_numerical_checks
            )
        else:
            norm = torch.as_tensor(total_norm, device=self.args.device).detach()
            checks = {**self._pending_numerical_checks, "gradient_total_norm": torch.isfinite(norm).all()}
            require_finite(checks, self.args.device, f"accumulation before optimizer step {self.state.global_step}")
        self._last_grad_norm = norm
        self._pending_numerical_checks.clear()
        self._numerical_update_checked = True

    def _install_numerical_optimizer_hook(self):
        if not self._step_numerical_checks:
            return
        optimizer = self.optimizer
        while hasattr(optimizer, "optimizer"):
            optimizer = optimizer.optimizer
        if optimizer is self._numerical_optimizer:
            return
        if not isinstance(optimizer, torch.optim.Optimizer) or not hasattr(optimizer, "register_step_pre_hook"):
            raise ValueError("Step non-finite checks require a PyTorch optimizer with step pre-hooks")
        if self._numerical_optimizer_hook is not None:
            self._numerical_optimizer_hook.remove()
        trainer_ref = weakref.proxy(self)

        def before_update(optimizer, args, kwargs):
            trainer_ref._finish_step_checks()

        self._numerical_optimizer_hook = optimizer.register_step_pre_hook(before_update)
        self._numerical_optimizer = optimizer

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        self._resuming_split_checkpoint = False
        if is_openfly_lora(resume_from_checkpoint):
            if not self.args.lora_enable or self.is_deepspeed_enabled or self.is_fsdp_enabled:
                raise ValueError("An OpenFly LoRA checkpoint requires LoRA mode with DDP")
            read_openfly_lora(resume_from_checkpoint, self.args.world_size)
            target = unwrap_model(self.model if model is None else model)
            # Pooling has no weights, so state-dict shape checks cannot detect
            # a changed compression policy when callers resume Trainer directly.
            from llava.model.history_pooling import history_grid_sizes

            with open(os.path.join(resume_from_checkpoint, "config.json")) as handle:
                saved_config = SimpleNamespace(**json.load(handle))
            if history_grid_sizes(saved_config) != history_grid_sizes(target.config):
                raise ValueError("History pooling differs from the checkpoint; use a new OUTPUT_DIR to change pooling")
            checkpoint = os.path.realpath(resume_from_checkpoint)
            if getattr(target, "_preloaded_openfly_lora_path", None) != checkpoint:
                raise ValueError("OpenFly LoRA adapters and navigation branches must be preloaded before resuming")
            delattr(target, "_preloaded_openfly_lora_path")
            self._resuming_split_checkpoint = True
            if self.is_world_process_zero():
                print(f"Resuming OpenFly LoRA checkpoint: {checkpoint}; restoring optimizer, scheduler, step and RNG", flush=True)
            return
        root_weights = any(
            os.path.isfile(os.path.join(resume_from_checkpoint, name))
            for name in (
                "pytorch_model.bin", "model.safetensors", "pytorch_model.bin.index.json", "model.safetensors.index.json"
            )
        )
        if (
            root_weights
            or not os.path.isdir(os.path.join(resume_from_checkpoint, "llm"))
            or getattr(self.args, "lora_enable", False)
        ):
            return super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        if self.is_deepspeed_enabled or self.is_fsdp_enabled:
            raise ValueError("Split NaVILA checkpoint resumption through this adapter requires DDP, not DeepSpeed/FSDP")

        target = unwrap_model(self.model if model is None else model)
        components = {
            name
            for name in ("llm", "vision_tower", "mm_projector", "action_head", "history_mamba", "history_projector")
            if getattr(target, name, None) is not None
        }
        checkpoint = os.path.realpath(os.path.expanduser(resume_from_checkpoint))
        expected = validate_split_checkpoint(checkpoint, self.args.world_size, components)
        missing_modules = expected - components
        if missing_modules:
            raise ValueError(f"The current model is missing checkpoint components: {sorted(missing_modules)}")
        preloaded = getattr(target, "_preloaded_checkpoint_path", None)
        if preloaded is None or os.path.realpath(os.path.expanduser(preloaded)) != checkpoint:
            raise ValueError(
                f"Split checkpoint {checkpoint} must be loaded by the model constructor before resuming. "
                "Start through llava/train/train_mem.py with the matching OUTPUT_DIR. "
                f"The current model was preloaded from {preloaded!r}."
            )
        # Consume the constructor's provenance marker. A second train() call
        # must not reuse stale weights while restoring a different training state.
        delattr(target, "_preloaded_checkpoint_path")
        self._resuming_split_checkpoint = True
        logger.info(f"Using model components already loaded from {checkpoint}")
        if self.is_world_process_zero():
            print(
                f"Resuming split NaVILA checkpoint: {checkpoint}; model weights already loaded. "
                "Trainer will restore optimizer, scheduler, global step and RNG state.",
                flush=True,
            )
        # Only skip the redundant model load. The parent's train()/inner loop
        # still restore TrainerState, optimizer, scheduler, RNG and data position.

    def _inner_training_loop(
        self, batch_size=None, args=None, resume_from_checkpoint=None, trial=None, ignore_keys_for_eval=None
    ):
        if self._resuming_split_checkpoint and not self.args.auto_find_batch_size:
            # Trainer.train() reads the old microbatch from TrainerState after
            # _load_from_checkpoint(). Honor this run's explicit CLI instead.
            requested = self.args.train_batch_size
            if batch_size != requested:
                logger.warning(f"Resuming with requested per-process batch {requested}, not saved batch {batch_size}")
            batch_size = requested
        return super()._inner_training_loop(
            batch_size=batch_size,
            args=args,
            resume_from_checkpoint=resume_from_checkpoint,
            trial=trial,
            ignore_keys_for_eval=ignore_keys_for_eval,
        )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        checking = getattr(self.args, "fail_on_nonfinite", False)
        if checking:
            self._numerical_checks.clear()
            values = [(name, inputs[name]) for name in ("images", "history_images") if torch.is_tensor(inputs.get(name))]
            if self._defer_numerical_checks:
                self._merge_pending_checks({f"input:{name}": torch.isfinite(value.detach()).all() for name, value in values})
            else:
                check_named_tensors(values, self.args.device, f"input preparation at step {self.state.global_step}")
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
        if checking:
            self._numerical_checks["loss"] = torch.isfinite(loss.detach()).all()
            logits = outputs.get("logits") if isinstance(outputs, dict) else getattr(outputs, "logits", None)
            if torch.is_tensor(logits):
                self._numerical_checks["logits"] = torch.isfinite(logits.detach()).all()
            if self._defer_numerical_checks:
                self._merge_pending_checks(self._numerical_checks)
            else:
                require_finite(self._numerical_checks, loss.device, f"forward at step {self.state.global_step}")
        return (loss, outputs) if return_outputs else loss

    def training_step(self, model, inputs, *args, **kwargs):
        self._numerical_update_checked = False
        self._defer_numerical_checks = self._step_numerical_checks
        try:
            loss = super().training_step(model, inputs, *args, **kwargs)
        finally:
            self._defer_numerical_checks = False
        if (
            getattr(self.args, "fail_on_nonfinite", False)
            and not self.is_deepspeed_enabled
            and not self._step_numerical_checks
        ):
            # This runs before Trainer clips gradients or calls optimizer.step,
            # including accumulation microsteps with finite loss but bad grads.
            self._last_grad_norm = check_gradient_norm(model, self.args.device, self.state.global_step)
        return loss

    def _get_train_sampler(self) -> Optional[torch.utils.data.Sampler]:
        if getattr(getattr(self.model, "config", None), "navigation_action_space", "openfly") == "airvln":
            return super()._get_train_sampler()
        if isinstance(self.train_dataset, IterableDataset):
            return None
        if self.train_dataset is None or not has_length(self.train_dataset):
            return None

        # Always using Jason's sampler.
        sample_len_list = self.args.sample_lens
        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
        num_replicas = self.args.world_size
        rank = self.args.process_index
        longvila_sampler = self.args.longvila_sampler
        sampler = LongVILADistributedSampler if longvila_sampler else VILADistributedSampler

        # # Consider sequence parallelism
        # sp_degree = self.args.seq_parallel_size
        # if sp_degree > 1:  # Sequence Parallelism is enabled
        #     num_replicas = num_replicas // sp_degree
        #     PROCESS_GROUP_MANAGER = get_pg_manager()
        #     rank = PROCESS_GROUP_MANAGER.dp_rank
        #     # rank = dist.get_rank() // sp_degree

        return sampler(
            self.train_dataset,
            num_replicas=num_replicas,
            rank=rank,
            seed=seed,
            batch_size=self.args.train_batch_size,
            sample_len_list=sample_len_list,
            sp_degree=self.args.seq_parallel_size,
        )

        # if self.args.group_by_modality_length:
        #     if not isinstance(self.train_dataset, ConcatDataset):
        #         lengths = self.train_dataset.modality_lengths
        #     else:
        #         lengths = []
        #         for d in self.train_dataset.datasets:
        #             lengths += d.modality_lengths
        #     return LengthGroupedSampler(
        #         self.args.train_batch_size,
        #         world_size=self.args.world_size * self.args.gradient_accumulation_steps,
        #         lengths=lengths,
        #         group_by_modality=True,
        #     )
        # else:
        #     return super()._get_train_sampler()

    def _get_eval_sampler(self, eval_dataset: Dataset) -> Optional[torch.utils.data.Sampler]:
        if getattr(getattr(self.model, "config", None), "navigation_action_space", "openfly") == "airvln":
            return super()._get_eval_sampler(eval_dataset)
        if self.eval_dataset is None or not has_length(self.eval_dataset):
            return None

        # Always using Jason's sampler.
        sample_len_list = self.args.eval_sample_lens
        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
        longvila_sampler = self.args.longvila_sampler
        # sampler = LongVILADistributedSampler if longvila_sampler else VILADistributedSampler
        sampler = VILADistributedSampler

        return sampler(
            eval_dataset,
            num_replicas=self.args.world_size,
            rank=self.args.process_index,
            seed=seed,
            batch_size=self.args.eval_batch_size,
            sample_len_list=sample_len_list,
            # sp_degree=self.args.seq_parallel_size,
        )

    def create_optimizer(self):
        """
        Setup the optimizer.

        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through `optimizers`, or subclass and override this method in a subclass.
        """
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()
        # if self.sharded_ddp == ShardedDDPOption.SIMPLE:
        #     return super().create_optimizer()

        opt_model = self.model

        if self.optimizer is None:
            decay_parameters = get_decay_parameter_names(opt_model)
            if self.args.mm_projector_lr is not None:
                projector_parameters = [name for name, _ in opt_model.named_parameters() if "mm_projector" in name]
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n not in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.mm_projector_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n not in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.mm_projector_lr,
                    },
                ]
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n not in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                ]

            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)

            if 0:  # self.sharded_ddp == ShardedDDPOption.SIMPLE:
                self.optimizer = OSS(
                    params=optimizer_grouped_parameters,
                    optim=optimizer_cls,
                    **optimizer_kwargs,
                )
            else:
                self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
                if optimizer_cls.__name__ == "Adam8bit":
                    import bitsandbytes

                    manager = bitsandbytes.optim.GlobalOptimManager.get_instance()

                    skipped = 0
                    for module in opt_model.modules():
                        if isinstance(module, nn.Embedding):
                            skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                            logger.info(f"skipped {module}: {skipped/2**20}M params")
                            manager.register_module_override(module, "weight", {"optim_bits": 32})
                            logger.debug(f"bitsandbytes: will optimize {module} in fp32")
                    logger.info(f"skipped: {skipped/2**20}M params")

        self._install_numerical_optimizer_hook()
        return self.optimizer

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        output_dir = output_dir or self.args.output_dir
        record_memory("before_model_save", global_step=self.state.global_step, output_dir=str(output_dir))
        completed = False
        try:
            result = self._save_model_impl(output_dir, _internal_call)
            completed = True
            return result
        finally:
            record_memory(
                "after_model_save", global_step=self.state.global_step, output_dir=str(output_dir), completed=completed
            )

    def _save_model_impl(self, output_dir, _internal_call):
        if getattr(self.model.config, "openfly_training_mode", None) == "lora":
            if self.args.should_save:
                save_openfly_lora(unwrap_model(self.model), output_dir, self.tokenizer)
            return
        ## save tuned model separately
        if self.is_deepspeed_enabled:
            state_dict = self.accelerator.get_state_dict(self.deepspeed)
        else:
            # TODO(ligeng): fix save_model for multi-node training on large models (e.g., Llama-70b)
            state_dict = self.model.state_dict()

        if self.args.lora_enable:
            non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(self.model.named_parameters())
            os.makedirs(output_dir, exist_ok=True)
            torch.save(
                non_lora_state_dict,
                os.path.join(output_dir, "non_lora_trainables.bin"),
            )

        if self.args.should_save:
            return self.model.save_pretrained(output_dir, state_dict=state_dict)

    def log(self, logs: Dict[str, float]) -> None:
        """
        Log `logs` on the various objects watching training.

        Subclass and override this method to inject custom behavior.

        Args:
            logs (`Dict[str, float]`):
                The values to log.
        """
        if "loss" in logs and self._last_grad_norm is not None:
            logs["grad_norm"] = self._last_grad_norm.item()
        if self.state.epoch is not None:
            logs["epoch"] = round(self.state.epoch, 2)
        if self.args.include_num_input_tokens_seen:
            logs["num_input_tokens_seen"] = self.state.num_input_tokens_seen

        output = {**logs, **{"step": self.state.global_step}}
        self.state.log_history.append(output)

        if self.args.debug_e2e and self.control.should_training_stop:

            # Only save log history if the current process is rank 0
            if dist.get_rank() == 0:
                with open(f"{self.args.output_dir}/log_history.json", "w") as f:
                    json.dump(self.state.log_history, f, indent=4)

        self.control = self.callback_handler.on_log(self.args, self.state, self.control, logs)
