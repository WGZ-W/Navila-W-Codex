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

from dataclasses import dataclass, field
from typing import Optional

import transformers


@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={"help": "Path to the training data."})
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_folder: Optional[str] = field(default=None)
    image_aspect_ratio: Optional[str] = "resize"
    data_mixture: str = "llava_1_5_mm_align"
    eval_data_mixture: str = None
    airvln_dev_max_samples: int = 2048
    airvln_train_probe_samples: int = 256
    vflan_no_system_prompt: bool = False
    downsample_video: bool = False
    navila_video_sampler: bool = False
    navila_video_sampler_v2: bool = False

    # for video training
    num_video_frames: int = 8
    history_num_frames: int = 4
    fps: float = 0.0  # 0.0 means we do not use fps at all. Always sample the same number of frames.

    # Instruction-guided keyframe selection. RLDS supports online selection,
    # precomputed per-transition indices, and a disabled baseline.
    enable_igks: bool = False
    # RLDS action training can select keyframes online, use an offline index
    # cache, or bypass IGKS. None preserves the legacy enable_igks behavior.
    igks_mode: Optional[str] = None
    igks_keyframe_cache: Optional[str] = None
    igks_threshold_scale: float = 0.5
    igks_redundancy_threshold: float = 0.9
    igks_device: str = "cpu"
    igks_spacy_model: str = "en_core_web_sm"
    igks_bert_model_path: str = "/mnt/sdc/weiguanzhao/Navila-W-Journal/bert"
    igks_noun_classifier_path: str = (
        "/mnt/sdc/weiguanzhao/Navila-W-Journal/bert/bert_scene_object_classifier.pt"
    )
    igks_siglip_model_path: str = "/mnt/sdc/weiguanzhao/Navila-W-Journal/siglip-base-patch16-224"
    igks_detector_model_path: str = "/mnt/sdc/weiguanzhao/Navila-W-Journal/keyframe/yolov8n.pt"
    igks_detector_confidence: float = 0.25


@dataclass
class ModelArguments:
    version: Optional[str] = field(default="auto")
    chat_template: Optional[str] = field(default=None)
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    vision_tower: Optional[str] = field(default="google/siglip-so400m-patch14-384")
    mm_projector: Optional[str] = field(default="mlp2x_gelu")
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_vision_select_layer: Optional[int] = field(default=-1)  # default to the last layer
    mm_vision_select_feature: Optional[str] = field(default="patch")
    vision_resolution: Optional[int] = field(default=-1)
    interpolate_mode: Optional[str] = field(default="linear")
    drop_path_rate: Optional[float] = field(default=0.0)
    mlp_path: Optional[str] = field(default=None)
    s2: bool = field(default=False)
    s2_scales: Optional[str] = field(default="336,672,1008")
    s2_max_split_size: int = field(default=336)
    num_time_tokens: int = 0
    time_token_format: str = "<t{t}>"
    soft_ce_std: float = 1.0
    enable_action_head: bool = False
    num_actions: int = 10
    navigation_action_space: str = "openfly"
    navigation_history: str = "igks"
    action_head_dropout: float = 0.0
    action_loss_weight: float = 1.0
    enable_history_mamba: bool = False
    history_output_grid_size: Optional[int] = field(
        default=None,
        metadata={"help": "Per-frame pooled history grid; None inherits the checkpoint, 0 disables pooling."},
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    mpt_attn_impl: Optional[str] = field(default="triton")
    tune_vision_tower: bool = field(default=False)
    tune_language_model: bool = field(default=False)
    tune_mm_projector: bool = field(default=False)
    tune_action_head: bool = field(default=True)
    tune_history_mamba: bool = field(default=True)
    tune_history_projector: bool = field(default=True)
    model_dtype: str = field(default="torch.bfloat16")
    trainable_params_fp32: bool = field(
        default=True, metadata={"help": "Store trainable parameters in FP32; AMP still controls compute precision."}
    )
    fail_on_nonfinite: bool = field(
        default=True, metadata={"help": "Abort on non-finite forward values, gradients, or updated parameters."}
    )
    nonfinite_check_mode: str = field(
        default="strict",
        metadata={
            "help": "strict checks each microbatch; step checks before each optimizer update (FP32/BF16 DDP).",
            "choices": ["strict", "step"],
        },
    )
    model_max_length: int = field(
        default=512,
        metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."},
    )
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."},
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."},
    )
    bits: int = field(default=16, metadata={"help": "How many bits to use."})
    # lora-related
    lora_enable: bool = False
    use_dora: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    lora_llm: bool = False
    lora_vt: bool = False
    lora_target_modules: str = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    dpo: bool = False
    longvila_sampler: bool = False
    dpo_beta: float = field(default=0.1)
    mm_projector_lr: Optional[float] = None
    group_by_modality_length: bool = field(default=False)
    total_time_limit: int = field(default=-1, metadata={"help": "Timeout limit for this job (in minutes)."})
    pre_terminate_time: int = field(
        default=10,
        metadata={"help": "Time to terminate the task inadvance (minutes), saveing checkpoints needs time."},
    )
    seq_parallel_size: int = field(
        default=-1,
        metadata={"help": "The degree of sequence parallelism (SP). SP is disabled by default (value: -1). "},
    )
    seq_parallel_ring_size: int = field(
        default=-1,
        metadata={
            "help": "The communication process group size using optimized Ring Attention approach in SP, where `seq_parallel_size` = `seq_parallel_ring_size` x `seq_parallel_ulysses_size` (determined by other two terms). Ring Attention approach is disabled by default in SP. This setting is adjustable only when `seq_parallel_size` > 1."
        },
    )
    seq_parallel_ring_type: str = field(
        default="ring_varlen",
        metadata={
            "help": "Ring Attention implementation. Support ['ring_varlen', 'zigzag_ring_varlen'] in 2D attention. Only works when `seq_parallel_ring_size` > 1."
        },
    )
    debug_e2e: bool = field(
        default=False,
        metadata={"help": "Whether enter debug mode."},
    )
