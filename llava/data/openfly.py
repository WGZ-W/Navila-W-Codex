"""OpenFly datasets for discrete action classification."""

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from llava.constants import IGNORE_INDEX
from llava.data.rlds_pipeline import RLDSPipelineConfig
from llava.memory import payload_bytes, record_memory
from llava.igks import IGKSConfig, IGKSSelector
from llava.igks.cache import build_cache_metadata, load_index_cache
from llava.mm_utils import process_images
from llava.model.action_head import action_vector_to_id, format_openfly_action_prompt
from llava.utils.logging import logger
from llava.utils.media import extract_media
from llava.utils.tokenizer import tokenize_conversation


def _empty_history_pixels(image_processor, num_frames: int) -> torch.Tensor:
    size = getattr(image_processor, "crop_size", getattr(image_processor, "size", 384))
    if isinstance(size, dict):
        height = int(size.get("height", size.get("shortest_edge", 384)))
        width = int(size.get("width", size.get("shortest_edge", height)))
    else:
        height = width = int(size)
    return torch.zeros(num_frames, 3, height, width)


class OpenFlyRLDSActionDataset(IterableDataset):
    """Stream classification samples from the local ``vln_history`` TFDS dataset."""

    DATASET_NAME = "vln_history"

    def __init__(self, data_path, image_folder, tokenizer, data_args, training_args=None) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.pipeline_config = RLDSPipelineConfig.from_env()
        self.num_video_frames = int(getattr(data_args, "history_num_frames", 4))
        if self.num_video_frames <= 0:
            raise ValueError("num_video_frames must be positive")

        self.data_root, self.version_dir = self._resolve_data_root(data_path)
        self.num_samples, self.num_episodes = self._read_sample_counts(self.version_dir)
        requested_mode = getattr(data_args, "igks_mode", None)
        if requested_mode is None:
            requested_mode = "online" if bool(getattr(data_args, "enable_igks", False)) else "disabled"
        if requested_mode not in {"online", "offline", "disabled"}:
            raise ValueError("igks_mode must be one of: online, offline, disabled")
        self.igks_mode = requested_mode
        self.enable_igks = self.igks_mode != "disabled"
        self.keyframe_indices = None
        cache_path = getattr(data_args, "igks_keyframe_cache", None)
        if self.igks_mode == "offline":
            if not cache_path:
                raise ValueError("igks_mode=offline requires --igks_keyframe_cache")
            expected_metadata = build_cache_metadata(data_args, self.version_dir, split="train")
            record_memory("before_igks_index_cache")
            self.keyframe_indices = load_index_cache(cache_path, expected_metadata)
            if len(self.keyframe_indices) != self.num_samples:
                raise ValueError(
                    f"Offline IGKS cache contains {len(self.keyframe_indices)} raw steps, "
                    f"but the RLDS train split requires {self.num_samples} raw steps "
                    f"including the first step and terminal STOP of each episode"
                )
            self._validate_cache_episode_coverage()
            record_memory("after_igks_index_cache", cache_records=len(self.keyframe_indices))
        elif cache_path:
            raise ValueError("--igks_keyframe_cache is only valid when igks_mode=offline")
        logger.info(
            "OpenFly RLDS train split: {} raw steps across {} episodes; IGKS mode={}. "
            "Statistics num_transitions={} excludes the first step of each episode.",
            self.num_samples,
            self.num_episodes,
            self.igks_mode,
            self.num_samples - self.num_episodes,
        )
        self.seed = int(getattr(training_args, "seed", 42))
        self.shuffle = bool(getattr(training_args, "do_train", True))
        self.shuffle_buffer_size = int(os.environ.get("OPENFLY_RLDS_SHUFFLE_BUFFER", "10000"))
        if self.shuffle_buffer_size <= 0:
            raise ValueError("OPENFLY_RLDS_SHUFFLE_BUFFER must be positive")
        try:
            self.episode_shuffle_buffer_size = int(os.environ.get("OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER", "32"))
        except ValueError as error:
            raise ValueError("OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER must be a positive integer") from error
        if self.episode_shuffle_buffer_size <= 0:
            raise ValueError("OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER must be a positive integer")
        logger.info(
            "OpenFly RLDS shuffle={} buffers per process: episodes={}, steps={}",
            self.shuffle,
            self.episode_shuffle_buffer_size,
            self.shuffle_buffer_size,
        )
        self._iteration = 0
        self._igks_selector = None
        logger.info("OpenFly RLDS bounded pipeline per process: {}", self.pipeline_config)

    def _get_igks_selector(self) -> IGKSSelector:
        # Construct lazily so DataLoader workers never pickle loaded auxiliary
        # models and each process owns its selector state.
        if self._igks_selector is None:
            self._igks_selector = IGKSSelector(
                IGKSConfig(
                    capacity=self.num_video_frames,
                    threshold_scale=float(self.data_args.igks_threshold_scale),
                    redundancy_threshold=float(self.data_args.igks_redundancy_threshold),
                    spacy_model=self.data_args.igks_spacy_model,
                    bert_model_path=self.data_args.igks_bert_model_path,
                    noun_classifier_path=self.data_args.igks_noun_classifier_path,
                    siglip_model_path=self.data_args.igks_siglip_model_path,
                    detector_model_path=self.data_args.igks_detector_model_path,
                    detector_confidence=float(self.data_args.igks_detector_confidence),
                    device=self.data_args.igks_device,
                )
            )
        return self._igks_selector

    @classmethod
    def _resolve_data_root(cls, data_path) -> tuple[Path, Path]:
        path = Path(data_path).expanduser().resolve()
        data_root = path.parent if path.name == cls.DATASET_NAME else path
        dataset_dir = data_root / cls.DATASET_NAME
        if not dataset_dir.is_dir():
            raise FileNotFoundError(
                f"Cannot find the {cls.DATASET_NAME} TFDS directory under {data_root}. "
                "Set OPENFLY_RLDS_ROOT to the directory containing vln_history."
            )
        versions = []
        for candidate in dataset_dir.iterdir():
            version_parts = candidate.name.split(".")
            if candidate.is_dir() and version_parts and all(part.isdigit() for part in version_parts):
                versions.append(candidate)
        versions.sort(key=lambda candidate: tuple(int(part) for part in candidate.name.split(".")))
        if not versions:
            raise FileNotFoundError(f"No version directory found under {dataset_dir}")
        version_dir = versions[-1]
        if not (version_dir / "dataset_info.json").is_file():
            raise FileNotFoundError(f"Missing TFDS metadata: {version_dir / 'dataset_info.json'}")
        return data_root, version_dir

    @staticmethod
    def _read_sample_counts(version_dir: Path) -> tuple[int, int]:
        """Count raw steps, matching both the training stream and IGKS caches.

        OpenFly computes dataset_statistics after vln_transform(), which slices
        every trajectory with [1:]. Its num_transitions therefore omits one
        first step per episode. This adapter reads untransformed RLDS steps:
        the first action and the terminal STOP are both supervised samples.
        """
        statistics_paths = sorted(version_dir.glob("dataset_statistics_*.json"))
        if not statistics_paths:
            raise FileNotFoundError(f"Missing dataset_statistics_*.json under {version_dir}")
        with statistics_paths[-1].open("r", encoding="utf-8") as handle:
            statistics = json.load(handle)
        num_transitions = int(statistics["num_transitions"])
        if num_transitions <= 0:
            raise ValueError(f"Invalid num_transitions={num_transitions} in {statistics_paths[-1]}")
        if "num_trajectories" not in statistics:
            raise ValueError(f"Missing num_trajectories in {statistics_paths[-1]}; cannot count raw RLDS steps")
        num_episodes = int(statistics["num_trajectories"])
        if num_episodes <= 0:
            raise ValueError(f"Invalid num_trajectories={num_episodes} in {statistics_paths[-1]}")

        with (version_dir / "dataset_info.json").open("r", encoding="utf-8") as handle:
            splits = json.load(handle).get("splits", [])
        train_splits = [split for split in splits if split.get("name") == "train"]
        if len(train_splits) != 1 or not train_splits[0].get("shardLengths"):
            raise ValueError(f"Missing train split shardLengths in {version_dir / 'dataset_info.json'}")
        split_episodes = sum(int(length) for length in train_splits[0]["shardLengths"])
        if split_episodes != num_episodes:
            raise ValueError(
                f"RLDS statistics contain {num_episodes} trajectories, but the TFDS train split "
                f"contains {split_episodes}; cannot use these statistics to count training samples"
            )
        return num_transitions + num_episodes, num_episodes

    def _validate_cache_episode_coverage(self) -> None:
        """Require one contiguous, zero-based sequence of cache keys per episode."""
        episode_counts: Dict[str, int] = {}
        episode_max_steps: Dict[str, int] = {}
        for episode_id, step_index in self.keyframe_indices:
            if step_index < 0:
                raise ValueError(f"Negative offline IGKS step index for episode={episode_id}: {step_index}")
            episode_counts[episode_id] = episode_counts.get(episode_id, 0) + 1
            episode_max_steps[episode_id] = max(episode_max_steps.get(episode_id, -1), step_index)
        if len(episode_counts) != self.num_episodes:
            raise ValueError(
                f"Offline IGKS cache covers {len(episode_counts)} episodes, "
                f"but the RLDS train split contains {self.num_episodes}"
            )
        # load_index_cache already rejects duplicate keys, so count=max+1
        # proves the non-negative indices cover every step starting at zero.
        for episode_id, count in episode_counts.items():
            if count != episode_max_steps[episode_id] + 1:
                raise ValueError(
                    f"Offline IGKS cache steps for episode={episode_id} must be contiguous from zero; "
                    "keep the original RLDS step_index, including first and terminal steps"
                )

    @staticmethod
    def _decode_instruction(value) -> str:
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Every vln_history step must contain a non-empty language_instruction")
        return value.strip()

    def _history_images(
        self, step, instruction: str, episode_id: str, step_index: int
    ) -> tuple[List[Image.Image], List[bool]]:
        try:
            history = step["observation"]["history_images"]
        except KeyError as error:
            raise ValueError("A vln_history step is missing observation.history_images") from error
        if getattr(history, "ndim", None) != 4 or history.shape[-1] != 3:
            raise ValueError(f"Expected history_images shaped [T,H,W,3], got {getattr(history, 'shape', None)}")
        if self.igks_mode == "offline":
            key = (str(episode_id), int(step_index))
            try:
                record = self.keyframe_indices[key]
            except KeyError as error:
                raise KeyError(f"Missing offline IGKS indices for episode={key[0]}, step={key[1]}") from error
            if record["history_length"] != len(history):
                raise ValueError(
                    f"Cached history length mismatch for episode={key[0]}, step={key[1]}: "
                    f"cache={record['history_length']}, RLDS={len(history)}"
                )
            indices = record["selected_indices"]
            if indices != sorted(indices):
                raise ValueError(f"Offline IGKS indices are not chronological for episode={key[0]}, step={key[1]}")
            selected = [Image.fromarray(history[index]).convert("RGB") for index in indices]
            return selected, record["valid_mask"]

        history_images = [Image.fromarray(frame).convert("RGB") for frame in history]
        if self.igks_mode == "online":
            selected, mask, _, _ = self._get_igks_selector().select(instruction, history_images)
            return selected, mask
        if not history_images:
            raise ValueError("A vln_history step contains no history images")
        history_images = history_images[-self.num_video_frames :]
        history_images = [history_images[0]] * (self.num_video_frames - len(history_images)) + history_images
        return history_images, [True] * self.num_video_frames

    def _preprocess_history(
        self, history_images: Sequence[Image.Image], history_mask: Sequence[bool]
    ) -> torch.Tensor:
        if len(history_images) > self.num_video_frames:
            raise ValueError("IGKS returned more frames than its configured capacity")
        if len(history_mask) != self.num_video_frames or sum(bool(value) for value in history_mask) != len(
            history_images
        ):
            raise ValueError("History images and history_valid_mask are inconsistent")
        if history_images:
            valid_pixels = self.data_args.image_processor.preprocess(
                list(history_images), return_tensors="pt"
            )["pixel_values"]
            output = valid_pixels.new_zeros((self.num_video_frames, *valid_pixels.shape[1:]))
            output[: len(valid_pixels)] = valid_pixels
            return output
        return _empty_history_pixels(self.data_args.image_processor, self.num_video_frames)

    def _transform_step(self, step, episode_id, step_index) -> Dict[str, torch.Tensor]:
        instruction = self._decode_instruction(step["language_instruction"])
        action_id = action_vector_to_id(step["action"])
        history_images, history_mask = self._history_images(step, instruction, str(int(episode_id)), int(step_index))
        current = Image.fromarray(step["observation"]["image_1"]).convert("RGB")
        conversation = [
            {
                "from": "human",
                "value": [current, format_openfly_action_prompt(instruction)],
            }
        ]
        media = extract_media(conversation, self.data_args)
        input_ids = tokenize_conversation(conversation, self.tokenizer, add_generation_prompt=True)
        history_pixels = self._preprocess_history(history_images, history_mask)
        return {
            "input_ids": input_ids,
            "labels": torch.full_like(input_ids, IGNORE_INDEX),
            "image": process_images(media["image"], self.data_args.image_processor, self.data_args),
            "history_images": history_pixels,
            "history_valid_mask": torch.tensor(history_mask, dtype=torch.bool),
            "action_labels": torch.tensor(action_id, dtype=torch.long),
        }

    def _iter_raw_steps(self):
        """Keep original episode/step IDs; bound queues before preprocessing."""
        try:
            import tensorflow as tf
            import tensorflow_datasets as tfds
        except ImportError as error:
            raise ImportError(
                "OpenFly RLDS training requires tensorflow and tensorflow-datasets. "
                "Install the project's 'rlds' optional dependencies."
            ) from error

        # TensorFlow is only a CPU input pipeline here. Do not let it reserve
        # accelerator memory needed by PyTorch and DeepSpeed.
        try:
            tf.config.set_visible_devices([], "GPU")
        except RuntimeError:
            pass

        iteration_seed = self.seed + self._iteration
        self._iteration += 1
        record_memory("before_tfds_pipeline")
        read_config = self.pipeline_config.read_config(tf, tfds, iteration_seed)
        builder = tfds.builder(self.DATASET_NAME, data_dir=str(self.data_root))
        episodes = builder.as_dataset(split="train", shuffle_files=self.shuffle, read_config=read_config)

        worker = get_worker_info()
        if worker is not None:
            episodes = episodes.shard(num_shards=worker.num_workers, index=worker.id)
        if self.shuffle:
            episodes = episodes.shuffle(
                self.episode_shuffle_buffer_size, seed=iteration_seed, reshuffle_each_iteration=True
            )

        steps = episodes.interleave(
            lambda episode: episode["steps"].enumerate().map(
                lambda step_index, step: (
                    episode["episode_metadata"]["episode_id"], step_index, step
                )
            ),
            cycle_length=self.pipeline_config.cycle_length,
            num_parallel_calls=self.pipeline_config.parallel_calls,
            deterministic=not self.shuffle,
        )
        if self.shuffle:
            steps = steps.shuffle(
                self.shuffle_buffer_size,
                seed=iteration_seed,
                reshuffle_each_iteration=True,
            )
        steps = steps.with_options(self.pipeline_config.options(tf))
        if self.pipeline_config.prefetch:
            steps = steps.prefetch(self.pipeline_config.prefetch)
        record_memory("after_tfds_pipeline")
        yield from tfds.as_numpy(steps)

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        for index, (episode_id, step_index, step) in enumerate(self._iter_raw_steps()):
            sampling = index == 0 or (index + 1) % 1000 == 0
            if sampling:
                record_memory("rlds_before_transform", raw_samples=index + 1, raw_payload_bytes=payload_bytes(step))
            sample = self._transform_step(step, episode_id, step_index)
            if sampling:
                record_memory(
                    "rlds_after_transform", raw_samples=index + 1, transformed_payload_bytes=payload_bytes(sample)
                )
            yield sample

    def __len__(self) -> int:
        return self.num_samples


class OpenFlyActionDataset(Dataset):
    """Expand OpenFly episodes into image-history/action training samples.

    Supported annotation forms are:

    * OpenFly episodes with ``image_path``, ``gpt_instruction`` and an
      ``action``/``actions`` sequence of IDs.
    * Flattened samples with ``image``/``images``, ``instruction`` and either
      ``action_id`` or an eight-dimensional ``action_vector``.
    """

    IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")

    def __init__(self, data_path, image_folder, tokenizer, data_args, training_args=None) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.image_folder = Path(image_folder or ".")
        self.num_video_frames = int(getattr(data_args, "history_num_frames", 4)) + 1
        if self.num_video_frames <= 0:
            raise ValueError("num_video_frames must be positive")
        self.history_capacity = self.num_video_frames - 1
        requested_mode = getattr(data_args, "igks_mode", None)
        if requested_mode == "offline":
            raise ValueError("Offline IGKS index caches are currently supported only for the vln_history RLDS dataset")
        if requested_mode not in {None, "online", "disabled"}:
            raise ValueError("igks_mode must be one of: online, offline, disabled")
        self.enable_igks = (
            requested_mode == "online"
            if requested_mode is not None
            else bool(getattr(data_args, "enable_igks", False))
        )
        self._igks_selector = None

        with open(data_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        records = payload.get("episodes", payload) if isinstance(payload, dict) else payload
        if not isinstance(records, list):
            raise ValueError("OpenFly annotations must be a list or a dictionary containing 'episodes'")

        self.samples: List[Dict[str, Any]] = []
        for record in records:
            self.samples.extend(self._expand_record(record))
        if not self.samples:
            raise ValueError(f"No OpenFly action samples were found in {data_path}")

    def _get_igks_selector(self) -> IGKSSelector:
        if self._igks_selector is None:
            self._igks_selector = IGKSSelector(
                IGKSConfig(
                    capacity=self.history_capacity,
                    threshold_scale=float(self.data_args.igks_threshold_scale),
                    redundancy_threshold=float(self.data_args.igks_redundancy_threshold),
                    spacy_model=self.data_args.igks_spacy_model,
                    bert_model_path=self.data_args.igks_bert_model_path,
                    noun_classifier_path=self.data_args.igks_noun_classifier_path,
                    siglip_model_path=self.data_args.igks_siglip_model_path,
                    detector_model_path=self.data_args.igks_detector_model_path,
                    detector_confidence=float(self.data_args.igks_detector_confidence),
                    device=self.data_args.igks_device,
                )
            )
        return self._igks_selector

    @staticmethod
    def _instruction(record: Dict[str, Any]) -> str:
        instruction = record.get("instruction", record.get("gpt_instruction"))
        if isinstance(instruction, dict):
            instruction = instruction.get("instruction_text")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Every OpenFly record must contain a non-empty instruction")
        return instruction.strip()

    @staticmethod
    def _coerce_action_id(action: Any) -> int:
        if isinstance(action, bool):
            raise ValueError("Boolean values are not valid OpenFly actions")
        if isinstance(action, (int, float)) and int(action) == action:
            action_id = int(action)
        elif isinstance(action, (list, tuple)) and len(action) == 8:
            action_id = action_vector_to_id(action)
        else:
            raise ValueError(f"Unsupported OpenFly action value: {action!r}")
        # Some raw OpenFly trajectory files encode vertical movement as -1/-2,
        # while the evaluator uses canonical IDs 4/5 for the same actions.
        action_id = {-1: 4, -2: 5}.get(action_id, action_id)
        if not 0 <= action_id < 10:
            raise ValueError(f"OpenFly action ID must be in [0, 9], got {action_id}")
        return action_id

    def _expand_record(self, record: Dict[str, Any]) -> List[Dict[str, Any]]:
        instruction = self._instruction(record)
        if "action_id" in record:
            return [
                {
                    "instruction": instruction,
                    "action_id": self._coerce_action_id(record["action_id"]),
                    "images": record.get("images", record.get("image")),
                    "episode_dir": record.get("image_path"),
                    "frame_index": record.get("frame_index", 0),
                    "frames": record.get("frames"),
                }
            ]

        if "action_vector" in record:
            return [
                {
                    "instruction": instruction,
                    "action_id": self._coerce_action_id(record["action_vector"]),
                    "images": record.get("images", record.get("image")),
                    "episode_dir": record.get("image_path"),
                    "frame_index": record.get("frame_index", 0),
                    "frames": record.get("frames"),
                }
            ]

        actions = record.get("actions", record.get("action"))
        if actions is None:
            raise ValueError("Every OpenFly record must contain action_id, action_vector, action, or actions")
        if not isinstance(actions, (list, tuple)):
            actions = [actions]

        return [
            {
                "instruction": instruction,
                "action_id": self._coerce_action_id(action),
                "images": None,
                "episode_dir": record.get("image_path"),
                "frame_index": step,
                "frames": record.get("frames"),
            }
            for step, action in enumerate(actions)
        ]

    def _resolve_path(self, path: str, episode_dir: str = None) -> Path:
        if isinstance(path, dict):
            path = path.get("path")
        if not path:
            raise ValueError("An OpenFly frame entry is missing its path")
        candidate = Path(path)
        if candidate.is_absolute():
            return candidate
        if episode_dir:
            episode_candidate = self.image_folder / episode_dir / candidate
            if episode_candidate.is_file():
                return episode_candidate
        return self.image_folder / candidate

    def _numbered_frame(self, episode_dir: str, frame_index: int) -> Path:
        if not episode_dir:
            raise ValueError("Episode annotations require image_path or an explicit frames list")
        directory = Path(episode_dir)
        if not directory.is_absolute():
            directory = self.image_folder / directory
        # OpenFly trajectory builders commonly append two STOP labels while
        # reusing the last recorded image.  Search backwards to reproduce that
        # behavior when the final action has no same-index frame file.
        for index in range(frame_index, -1, -1):
            for extension in self.IMAGE_EXTENSIONS:
                candidate = directory / f"{index}{extension}"
                if candidate.is_file():
                    return candidate
        raise FileNotFoundError(f"Cannot find frame {frame_index} under {directory}")

    def _frame_path(self, sample: Dict[str, Any], frame_index: int) -> Path:
        frames = sample.get("frames")
        if frames:
            frame_index = min(frame_index, len(frames) - 1)
            return self._resolve_path(frames[frame_index], sample.get("episode_dir"))
        return self._numbered_frame(sample.get("episode_dir"), frame_index)

    def _history_paths(self, sample: Dict[str, Any]) -> Sequence[Path]:
        explicit_images = sample.get("images")
        if explicit_images:
            if isinstance(explicit_images, (str, os.PathLike)):
                explicit_images = [explicit_images]
            paths = [self._resolve_path(path, sample.get("episode_dir")) for path in explicit_images]
            return paths[-self.num_video_frames :]

        current = int(sample["frame_index"])
        first = max(0, current - self.num_video_frames + 1)
        indices = list(range(first, current + 1))
        indices = [indices[0]] * (self.num_video_frames - len(indices)) + indices
        return [self._frame_path(sample, index) for index in indices]

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[index]
        if self.enable_igks:
            explicit_images = sample.get("images")
            if explicit_images:
                if isinstance(explicit_images, (str, os.PathLike)):
                    explicit_images = [explicit_images]
                paths = [self._resolve_path(path, sample.get("episode_dir")) for path in explicit_images]
                current_path, history_paths = paths[-1], paths[:-1]
            else:
                current_index = int(sample["frame_index"])
                current_path = self._frame_path(sample, current_index)
                history_paths = [self._frame_path(sample, frame_index) for frame_index in range(current_index)]
            with Image.open(current_path) as image:
                current_image = image.convert("RGB").copy()
            history_images = []
            for path in history_paths:
                with Image.open(path) as image:
                    history_images.append(image.convert("RGB").copy())
            history_images, history_mask, _, _ = self._get_igks_selector().select(
                sample["instruction"], history_images
            )
        else:
            paths = self._history_paths(sample)
            pil_images = []
            for path in paths:
                with Image.open(path) as image:
                    pil_images.append(image.convert("RGB").copy())

            current_image = pil_images[-1]
            history_images = pil_images[:-1]
            if not history_images:
                history_images = [current_image]
            history_images = [history_images[0]] * (
                self.history_capacity - min(len(history_images), self.history_capacity)
            ) + history_images[-self.history_capacity :]
            history_mask = [True] * self.history_capacity
        conversation = [
            {
                "from": "human",
                "value": [current_image, format_openfly_action_prompt(sample["instruction"])],
            }
        ]
        media = extract_media(conversation, self.data_args)
        input_ids = tokenize_conversation(conversation, self.tokenizer, add_generation_prompt=True)
        labels = torch.full_like(input_ids, IGNORE_INDEX)
        images = process_images(media["image"], self.data_args.image_processor, self.data_args)
        if history_images:
            valid_pixels = self.data_args.image_processor.preprocess(history_images, return_tensors="pt")["pixel_values"]
            history_pixels = valid_pixels.new_zeros((self.history_capacity, *valid_pixels.shape[1:]))
            history_pixels[: len(valid_pixels)] = valid_pixels
        else:
            history_pixels = _empty_history_pixels(self.data_args.image_processor, self.history_capacity)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "image": images,
            "history_images": history_pixels,
            "history_valid_mask": torch.tensor(history_mask, dtype=torch.bool),
            "action_labels": torch.tensor(sample["action_id"], dtype=torch.long),
        }

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def lengths(self) -> List[int]:
        return [len(sample["instruction"].split()) + 128 * self.num_video_frames for sample in self.samples]

    @property
    def modality_lengths(self) -> List[int]:
        return self.lengths
