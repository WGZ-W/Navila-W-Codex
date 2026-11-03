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


import argparse
from contextlib import ExitStack, contextmanager
from unittest import mock
import sys
from pathlib import Path

# When launched as ``python /path/to/llava/train/train_mem.py``, Python puts
# this file's directory on sys.path, but not the repository root. Add it before
# importing the llava package so the entry point works from any working dir.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from llava.train.train import train
from llava.train.transformer_normalize_monkey_patch import patched_normalize


def __len__(self):
    return len(self.batch_sampler)


def __iter__(self):
    return self.batch_sampler.__iter__()


@contextmanager
def batch_sharding_context(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--navigation_action_space", default="openfly")
    args, _ = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    with ExitStack() as stack:
        # Legacy VILA samplers already shard by rank. AirVLN uses standard
        # map-style samplers and must retain Accelerate's own DDP sharding.
        if args.navigation_action_space != "airvln":
            stack.enter_context(mock.patch("accelerate.data_loader.BatchSamplerShard.__len__", new=__len__))
            stack.enter_context(mock.patch("accelerate.data_loader.BatchSamplerShard.__iter__", new=__iter__))
        yield


if __name__ == "__main__":
    with (
        mock.patch("transformers.image_processing_utils.normalize", new=patched_normalize),
        batch_sharding_context(),
    ):
        train()
