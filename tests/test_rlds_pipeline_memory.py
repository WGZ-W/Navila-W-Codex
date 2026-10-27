import json
import os
from dataclasses import asdict

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import IterableDataset
from transformers import PretrainedConfig, PreTrainedModel

from llava.data.rlds_pipeline import RLDSPipelineConfig
from llava.memory import MemoryRecorder, model_memory_inventory, payload_bytes, record_memory
from llava.train.args import TrainingArguments
from llava.train.llava_trainer import LLaVATrainer


@pytest.fixture(autouse=True)
def clean_pipeline_env(monkeypatch):
    for name in asdict(RLDSPipelineConfig()):
        monkeypatch.delenv(f"OPENFLY_RLDS_{name.upper()}", raising=False)
    monkeypatch.delenv("OPENFLY_MEMORY_LOG_DIR", raising=False)


def test_read_config_disables_hidden_queues_and_autotuning():
    tf = pytest.importorskip("tensorflow")
    tfds = pytest.importorskip("tensorflow_datasets")
    config = RLDSPipelineConfig.from_env()
    read = config.read_config(tf, tfds, 42)
    assert read.skip_prefetch is True
    assert read.try_autocache is False
    assert read.interleave_cycle_length == read.interleave_block_length == 1
    assert read.num_parallel_calls_for_decode == read.num_parallel_calls_for_interleave_files == 1
    assert read.override_buffer_size == 8 * 1024 * 1024
    assert read.options.autotune.enabled is False
    assert read.options.experimental_optimization.inject_prefetch is False
    assert read.options.experimental_optimization.map_parallelization is False
    assert read.options.threading.private_threadpool_size == 4
    assert read.options.threading.max_intra_op_parallelism == 1


@pytest.mark.parametrize("field", list(asdict(RLDSPipelineConfig())))
@pytest.mark.parametrize("value", ["-1", "bad", "1.5"])
def test_invalid_pipeline_settings_fail_early(monkeypatch, field, value):
    variable = f"OPENFLY_RLDS_{field.upper()}"
    monkeypatch.setenv(variable, value)
    with pytest.raises(ValueError, match=variable):
        RLDSPipelineConfig.from_env()


def test_pipeline_overrides_and_prefetch_zero(monkeypatch):
    monkeypatch.setenv("OPENFLY_RLDS_PREFETCH", "0")
    monkeypatch.setenv("OPENFLY_RLDS_CYCLE_LENGTH", "4")
    monkeypatch.setenv("OPENFLY_RLDS_PARALLEL_CALLS", "2")
    config = RLDSPipelineConfig.from_env()
    assert config.prefetch == 0 and config.cycle_length == 4 and config.parallel_calls == 2


@pytest.mark.parametrize("variable", ["OPENFLY_RLDS_PARALLEL_CALLS", "OPENFLY_RLDS_READ_PARALLEL_CALLS"])
def test_parallel_calls_cannot_exceed_cycle(monkeypatch, variable):
    monkeypatch.setenv(variable, "8")
    with pytest.raises(ValueError, match=variable):
        RLDSPipelineConfig.from_env()


def test_payload_and_parameter_inventory_do_not_clone_weights():
    tensor = torch.zeros(2, 3, dtype=torch.float32)
    array = np.zeros((3, 4), dtype=np.uint8)
    assert payload_bytes({"a": tensor, "b": [array, "text"]}) == 36
    model = nn.Module()
    model.llm = nn.Linear(2, 2, bias=False)
    model.llm.requires_grad_(False)
    model.action_head = nn.Linear(2, 1, bias=False)
    inventory = model_memory_inventory(model)
    assert inventory["llm:cpu"] == {"parameter_bytes": 16, "trainable_bytes": 0}
    assert inventory["action_head:cpu"] == {"parameter_bytes": 8, "trainable_bytes": 8}


def test_memory_logging_is_disabled_without_directory(tmp_path):
    assert record_memory("disabled") is None
    assert list(tmp_path.iterdir()) == []


def test_unsetting_memory_directory_stops_background_sampler(tmp_path, monkeypatch):
    from llava.memory import get_memory_recorder

    monkeypatch.setenv("OPENFLY_MEMORY_LOG_DIR", str(tmp_path))
    recorder = get_memory_recorder()
    monkeypatch.delenv("OPENFLY_MEMORY_LOG_DIR")
    assert get_memory_recorder() is None
    assert recorder.stop.is_set()


def test_memory_records_include_rank_pid_and_real_residency(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "3")
    recorder = MemoryRecorder(tmp_path, background=False)
    try:
        before = recorder.record("before_test", extra=7)
        recorder.record("sample")
        rows = [json.loads(line) for line in recorder.path.read_text().splitlines()]
        assert len(rows) == 2
        assert all(row["rank"] == "3" and row["pid"] == os.getpid() for row in rows)
        assert before["rss_bytes"] > 0 and before["peak_rss_bytes"] > 0
        assert rows[1]["stage"] == "sample" and rows[1]["phase"] == "before_test"
        assert rows[0]["extra"] == 7
    finally:
        recorder.close()


@pytest.mark.parametrize("interval", [0, -1, float("nan"), float("inf")])
def test_memory_interval_must_be_finite_and_positive(tmp_path, interval):
    with pytest.raises(ValueError, match="INTERVAL"):
        MemoryRecorder(tmp_path, interval=interval)


def test_training_logs_optimizer_allocation_and_checkpoint_boundaries(tmp_path, monkeypatch):
    class Model(PreTrainedModel):
        config_class = PretrainedConfig

        def __init__(self):
            super().__init__(PretrainedConfig())
            self.action_head = nn.Linear(2, 2)

        def forward(self, features, action_labels):
            logits = self.action_head(features)
            return {"loss": nn.functional.cross_entropy(logits, action_labels), "logits": logits}

    class Stream(IterableDataset):
        def __len__(self):
            return 8

        def __iter__(self):
            for i in range(8):
                yield {"features": torch.tensor([0.25, 0.5]), "action_labels": torch.tensor(i % 2)}

    memory_dir = tmp_path / "memory"
    monkeypatch.setenv("OPENFLY_MEMORY_LOG_DIR", str(memory_dir))
    monkeypatch.setenv("OPENFLY_MEMORY_LOG_STEPS", "1")
    args = TrainingArguments(
        output_dir=str(tmp_path / "output"),
        use_cpu=True,
        report_to="none",
        disable_tqdm=True,
        dispatch_batches=False,
        per_device_train_batch_size=2,
        max_steps=2,
        save_steps=2,
    )
    trainer = LLaVATrainer(model=Model(), args=args, train_dataset=Stream())
    trainer.train()
    rows = [json.loads(line) for path in memory_dir.glob("*.jsonl") for line in path.read_text().splitlines()]
    stages = {row["stage"] for row in rows}
    assert {
        "train_begin",
        "train_step_end",
        "before_model_save",
        "after_model_save",
        "checkpoint_state_saved",
        "train_end",
    } <= stages
    assert next(row for row in rows if row["stage"] == "train_step_end")["optimizer_tensor_bytes"] > 0
    assert next(row for row in rows if row["stage"] == "after_model_save")["completed"] is True
