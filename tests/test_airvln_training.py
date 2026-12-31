"""Native8 supervision, causal history, split safety and compact checkpoint metadata."""

import json
import os
import pickle
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from llava.data import airvln
from llava.data.airvln_prepare import read_train_groups, write_manifests
from llava.model.action_head import OpenFlyActionHead, format_navigation_action_prompt, format_openfly_action_prompt
from llava.model.configuration_llava import LlavaConfig
from llava.navigation.airvln import RecentHistorySelector
from llava.train.action_metrics import action_metrics


def records(root):
    rows = []
    for i in range(3):
        folder = root / "frames" / f"trajectory{i}"
        folder.mkdir(parents=True)
        for step in range(4):
            Image.fromarray(np.full((2, 2, 3), step + 10, dtype=np.uint8)).save(folder / f"{step:06d}.png")
        rows.append(
            {
                "trajectory_id": f"trajectory{i}",
                "signature": str(i),
                "scene_id": 1,
                "frame_dir": f"frames/trajectory{i}",
                "actions": [4, 3, 1, 0],
                "episodes": [
                    {"episode_id": f"e{i}a", "instruction": "rise then turn right and stop"},
                    {"episode_id": f"e{i}b", "instruction": "go above the house then turn"},
                ],
            }
        )
    return rows


class Processor:
    size = {"height": 2, "width": 2}

    def preprocess(self, images, return_tensors):
        pixels = [torch.tensor(np.asarray(image).copy()).permute(2, 0, 1).float() for image in images]
        return {"pixel_values": torch.stack(pixels)}


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    rows = records(tmp_path)
    write_manifests(tmp_path, rows, {"rgb_order": "RGB"}, dev_fraction=0.34)
    args = SimpleNamespace(image_processor=Processor(), history_num_frames=4, enable_igks=False, igks_mode="disabled")
    prompts = []
    monkeypatch.setattr(airvln, "extract_media", lambda conversation, args: {"image": [conversation[0]["value"][0]]})

    def tokenize(conversation, tokenizer, **kwargs):
        prompts.append(conversation[0]["value"][1])
        return torch.tensor([1, -200, 2])

    monkeypatch.setattr(airvln, "tokenize_conversation", tokenize)
    monkeypatch.setattr(
        airvln, "process_images", lambda images, processor, args: processor.preprocess(images, "pt")["pixel_values"]
    )
    return airvln.AirVLNActionDataset(tmp_path / "train.json", None, None, args), args, prompts


def test_step_alignment_retains_first_action_stop_and_all_instructions(prepared):
    dataset, _, prompts = prepared
    assert len(dataset) == 16
    assert dataset[0]["action_labels"].item() == 4
    assert not dataset[0]["history_valid_mask"].any()
    assert dataset[3]["action_labels"].item() == 0
    assert dataset[4]["action_labels"].item() == 4
    assert "rise then turn" in prompts[0] and "go above the house" in prompts[-1]
    assert "AerialVLN" in prompts[0] and "0-7" in prompts[0]


def test_causal_history_never_contains_current_or_future_frame(prepared):
    dataset, _, _ = prepared
    sample = dataset[2]
    assert sample["history_valid_mask"].tolist() == [True, True, False, False]
    assert sample["history_images"][0].unique().tolist() == [10]
    assert sample["history_images"][1].unique().tolist() == [11]
    assert sample["image"].unique().tolist() == [12]
    assert airvln.recent_history_indices(7, 4) == [3, 4, 5, 6]


def test_train_dev_partition_is_grouped_and_provenance_checked(prepared):
    train, args, _ = prepared
    dev = airvln.AirVLNActionDataset(train.root / "dev.json", None, None, args)
    airvln.validate_partitions(train, dev)
    assert {r["trajectory_id"] for r in train.trajectories}.isdisjoint(r["trajectory_id"] for r in dev.trajectories)
    with pytest.raises(ValueError, match="leakage"):
        airvln.validate_partitions(train, train)
    with pytest.raises(ValueError, match="complete compatible train coverage"):
        airvln.validate_complete_coverage(train, dev)
    with pytest.raises(ValueError, match="audited collected-data snapshot"):
        airvln.validate_collected_coverage(train, dev)


def test_aerialvln_s_requires_both_manifests_to_identify_the_s_variant(prepared):
    train, args, _ = prepared
    dev = airvln.AirVLNActionDataset(train.root / "dev.json", None, None, args)
    with pytest.raises(ValueError, match="Expected aerialvln-s manifests"):
        airvln.validate_partitions(train, dev, expected_variant="aerialvln-s")
    train.meta["dataset_variant"] = "aerialvln-s"
    with pytest.raises(ValueError, match="dataset variants differ"):
        airvln.validate_partitions(train, dev)
    dev.meta["dataset_variant"] = "aerialvln-s"
    airvln.validate_partitions(train, dev, expected_variant="aerialvln-s")


def test_official_validation_cannot_be_used_as_training_source(prepared):
    dataset, args, _ = prepared
    payload = json.loads(dataset.path.read_text())
    payload["metadata"]["source_split"] = "val_seen"
    path = dataset.root / "bad.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="train-source"):
        airvln.AirVLNActionDataset(path, None, None, args)


def test_native8_head_and_config_round_trip(tmp_path):
    head = OpenFlyActionHead(16, num_actions=8)
    logits = head(torch.randn(2, 3, 16))
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 7])).backward()
    assert logits.shape == (2, 8) and head.classifier.weight.grad is not None
    config = LlavaConfig(
        num_actions=8, navigation_action_space="airvln", navigation_history="recent", navigation_rgb_order="BGR"
    )
    config.save_pretrained(tmp_path)
    loaded = LlavaConfig.from_pretrained(tmp_path)
    assert (
        loaded.num_actions,
        loaded.navigation_action_space,
        loaded.navigation_history,
        loaded.navigation_rgb_order,
    ) == (8, "airvln", "recent", "BGR")
    assert format_navigation_action_prompt("forward") == format_openfly_action_prompt("forward")


def test_forward_bias_is_visible_in_balanced_metrics():
    report = action_metrics(SimpleNamespace(predictions=np.ones(4, dtype=int), label_ids=np.array([1, 1, 4, 0])))
    assert report["accuracy"] == report["forward_only_accuracy"] == 0.5
    assert report["balanced_accuracy"] == pytest.approx(1 / 3)
    assert report["recall_4"] == report["recall_0"] == 0


def test_native_trainer_evaluates_tail_stop_without_dropping_samples(tmp_path):
    from transformers import PretrainedConfig, PreTrainedModel
    from llava.train.args import TrainingArguments
    from llava.train.llava_trainer import LLaVATrainer
    from llava.train.action_metrics import action_predictions

    class TinyNativePolicy(PreTrainedModel):
        config_class = PretrainedConfig

        def __init__(self):
            super().__init__(PretrainedConfig(navigation_action_space="airvln"))
            self.head = torch.nn.Linear(2, 8)

        def forward(self, features, action_labels=None):
            logits = self.head(features)
            loss = torch.nn.functional.cross_entropy(logits, action_labels) if action_labels is not None else None
            return {"loss": loss, "logits": logits}

    samples = [
        {"features": torch.tensor([float(i), 1.0]), "action_labels": torch.tensor(a)}
        for i, a in enumerate([1, 4, 3, 1, 0])
    ]
    args = TrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        report_to="none",
        disable_tqdm=True,
        max_steps=2,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        save_strategy="no",
        label_names=["action_labels"],
        remove_unused_columns=False,
    )
    trainer = LLaVATrainer(
        model=TinyNativePolicy(),
        args=args,
        train_dataset=samples,
        eval_dataset=samples,
        compute_metrics=action_metrics,
        preprocess_logits_for_metrics=action_predictions,
    )
    trainer.train()
    report = trainer.evaluate()
    assert sum(report[f"eval_support_{action}"] for action in range(8)) == 5
    assert report["eval_support_0"] == 1


def test_eval_recent_history_matches_training_indices():
    selector = RecentHistorySelector(4)
    for step in range(8):
        frames, mask = selector.get_memory()
        assert [frame.getpixel((0, 0))[0] for frame in frames] == airvln.recent_history_indices(step)
        assert sum(mask) == len(frames)
        selector.update(Image.new("RGB", (2, 2), (step, 0, 0)), step)
    selector.reset("new episode")
    assert selector.get_memory() == ([], [False] * 4)


@pytest.mark.parametrize("option", ["--navigation_action_space=airvln", "--navigation_action_space airvln"])
def test_training_entry_retains_standard_multi_rank_batch_sharding(option):
    from accelerate.data_loader import BatchSamplerShard
    from torch.utils.data import BatchSampler, SequentialSampler
    from llava.train.train_mem import batch_sharding_context

    sampler = BatchSampler(SequentialSampler(range(6)), batch_size=1, drop_last=False)
    original = BatchSamplerShard.__iter__
    with batch_sharding_context(option.split()):
        assert BatchSamplerShard.__iter__ is original
        ranks = [list(BatchSamplerShard(sampler, num_processes=3, process_index=rank)) for rank in range(3)]
    assert ranks == [[[0], [3]], [[1], [4]], [[2], [5]]]
    with batch_sharding_context([]):
        assert BatchSamplerShard.__iter__ is not original
    assert BatchSamplerShard.__iter__ is original


def test_manifests_cannot_silently_change_an_existing_experiment(tmp_path):
    rows = records(tmp_path)
    write_manifests(tmp_path, rows, {"rgb_order": "RGB"})
    with pytest.raises(ValueError, match="new output"):
        write_manifests(tmp_path, rows[:2], {"rgb_order": "RGB"})


@pytest.fixture
def annotation_source(tmp_path):
    folder = tmp_path / "DATA/data/aerialvln"
    folder.mkdir(parents=True)

    def episode(eid, tid, action):
        return {
            "episode_id": eid,
            "trajectory_id": tid,
            "scene_id": 1,
            "actions": [action, 0],
            "reference_path": [[0, 0, 0, 0, 0, 0], [0, 0, -2, 0, 0, 0]],
            "start_position": [0, 0, 0],
            "start_rotation": [1, 0, 0, 0],
            "instruction": {"instruction_text": "rise and stop"},
        }

    rows = [episode("valid", "good", 4), episode("sibling", "bad", 4), episode("legacy", "bad", 9)]
    (folder / "train.json").write_text(json.dumps({"episodes": rows}))
    for split in ("val_seen", "val_unseen"):
        (folder / f"{split}.json").write_text('{"episodes": []}')
    return tmp_path, folder, rows


def test_strict_annotation_validation_explains_unsupported_protocol(annotation_source):
    workspace, _, _ = annotation_source
    with pytest.raises(ValueError, match="Unsupported native action IDs.*legacy"):
        read_train_groups(workspace)


def test_partial_annotation_validation_excludes_all_instructions_of_bad_trajectory(annotation_source):
    workspace, _, _ = annotation_source
    rejected = []
    groups = read_train_groups(workspace, allow_partial=True, rejected=rejected)
    assert set(groups) == {"good"}
    assert groups["good"]["episode"]["actions"] == [4, 0]
    assert rejected[0]["stage"] == "annotation"
    assert rejected[0]["trajectory_id"] == "bad"
    assert rejected[0]["episode_ids"] == ["sibling", "legacy"]


@pytest.mark.parametrize("problem", ["duplicate", "unsafe", "leakage"])
def test_partial_mode_does_not_bypass_id_or_split_safety(annotation_source, problem):
    workspace, folder, rows = annotation_source
    if problem == "duplicate":
        rows[1]["episode_id"] = rows[0]["episode_id"]
    elif problem == "unsafe":
        rows[1]["trajectory_id"] = "../escape"
    else:
        (folder / "val_seen.json").write_text(json.dumps({"episodes": [rows[-1]]}))
    (folder / "train.json").write_text(json.dumps({"episodes": rows}))
    with pytest.raises(ValueError, match="duplicate|Unsafe|overlap"):
        read_train_groups(workspace, allow_partial=True, rejected=[])


@pytest.mark.parametrize("invalid", [None, "missing", "black", "annotation"])
def test_export_trusted_rgb_cache_preserves_native_step_keys(tmp_path, monkeypatch, invalid):
    import lmdb

    workspace = tmp_path / "workspace"
    folder = workspace / "DATA/data/aerialvln"
    folder.mkdir(parents=True)
    rows = []
    count = 4 if invalid else 3
    for index in range(count):
        rows.append(
            {
                "trajectory_id": f"t{index}",
                "episode_id": f"e{index}",
                "scene_id": 1,
                "actions": [9 if invalid == "annotation" and index == 3 else 4, 0],
                "reference_path": [[0, 0, 0, 0, 0, 0], [0, 0, -2, 0, 0, 0]],
                "start_position": [0, 0, 0],
                "start_rotation": [1, 0, 0, 0],
                "instruction": {"instruction_text": "rise and stop"},
            }
        )
    (folder / "train.json").write_text(json.dumps({"episodes": rows}))
    for split in ["val_seen", "val_unseen"]:
        (folder / f"{split}.json").write_text('{"episodes": []}')
    source = tmp_path / "rgb"
    with lmdb.open(str(source), map_size=1024 * 1024) as database:
        with database.begin(write=True) as transaction:
            for index in range(count):
                for step in range(2):
                    if invalid == "missing" and index == 3 and step == 1:
                        continue
                    value = 0 if invalid == "black" and index == 3 and step == 1 else 20 + step
                    transaction.put(
                        f"t{index}_{step}_rgb".encode(), pickle.dumps(np.full((2, 2, 3), value, dtype=np.uint8))
                    )
    output = tmp_path / "prepared"
    script = Path(__file__).resolve().parents[1] / "scripts/navigation/prepare_airvln_training.py"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--workspace",
            str(workspace),
            "--rgb-lmdb",
            str(source),
            "--output",
            str(output),
            "--allow-partial",
        ],
    )
    monkeypatch.setattr(sys, "path", list(sys.path))
    runpy.run_path(str(script), run_name="__main__")
    payload = json.loads((output / "train.json").read_text())
    assert payload["metadata"]["source_split"] == "train"
    coverage = json.loads((output / "coverage.json").read_text())
    assert coverage["selected_complete_trajectories"] == 3
    assert coverage["available_train_trajectories"] == count
    assert coverage["annotation_rejected_trajectories"] == int(invalid == "annotation")
    assert len(coverage["rejected_trajectories"]) == int(invalid is not None)
    if invalid:
        assert coverage["rejected_trajectories"][0]["trajectory_id"] == "t3"
        assert coverage["rejected_trajectories"][0]["stage"] == ("annotation" if invalid == "annotation" else "rgb")
    assert (output / "statistics.json").is_file()
    assert Image.open(output / "frames/t0/000001.png").getpixel((0, 0)) == (21, 21, 21)
