"""Verify benchmark isolation, timing windows and opt-in CUDA memory diagnostics."""

import ast
import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def benchmark():
    return runpy.run_path(str(ROOT / "scripts/train/benchmark_airvln_batches.py"))


def test_benchmark_isolates_source_and_keeps_global_batch_constant(benchmark, tmp_path):
    inherited = {
        "AIRVLN_TRAIN_MANIFEST": "wrong-smoke-data",
        "LORA_R": "128",
        "OPENFLY_MEMORY_LOG_DIR": "long-running-job",
        "ALLOW_AUTO_RESUME": "1",
        "MODEL_PATH": "wrong-model",
        "OUTPUT_DIR": "production-output",
        "DATALOADER_NUM_WORKERS": "8",
        "HISTORY_OUTPUT_GRID_SIZE": "3",
    }
    for batch, accumulation in ((1, 8), (2, 4)):
        env = benchmark["case_environment"](
            inherited, tmp_path / "checkpoint", tmp_path / str(batch), ["0"], 40, batch, accumulation
        )
        assert env["MODEL_PATH"] == str(tmp_path / "checkpoint")
        assert env["OUTPUT_DIR"] != "production-output" and env["ALLOW_AUTO_RESUME"] == "0"
        assert env["LORA_R"] == "16" and env["DATALOADER_NUM_WORKERS"] == "0"
        assert "AIRVLN_TRAIN_MANIFEST" not in env
        assert "HISTORY_OUTPUT_GRID_SIZE" not in env
        assert int(env["PER_DEVICE_TRAIN_BATCH_SIZE"]) * int(env["GRADIENT_ACCUMULATION_STEPS"]) == 8
        assert env["MAX_STEPS"] == "40" and env["OPENFLY_BENCHMARK_SYNC"] == "1"


def test_history_comparison_keeps_batch_constant_and_explicitly_selects_grid(benchmark, tmp_path):
    for grid in (0, 6):
        env = benchmark["case_environment"]({}, tmp_path, tmp_path / str(grid), ["0"], 40, 1, 8, grid)
        assert env["HISTORY_OUTPUT_GRID_SIZE"] == str(grid)
        assert env["PER_DEVICE_TRAIN_BATCH_SIZE"] == "1" and env["GRADIENT_ACCUMULATION_STEPS"] == "8"


def test_benchmark_excludes_warmup_and_reports_peak_memory(benchmark, tmp_path):
    folder = tmp_path / "memory"
    folder.mkdir()
    rows = [
        {
            "stage": "train_step_end",
            "rank": "0",
            "global_step": step,
            "elapsed_seconds": 100 + step if step >= 10 else 100,
            "gpu_peak_allocated_bytes": 20 * 2**30,
            "gpu_peak_reserved_bytes": 30 * 2**30,
        }
        for step in range(1, 41)
    ]
    (folder / "rank0.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = benchmark["summarize"](tmp_path, 40, 10, 1, 2, 4, 0)
    assert report["status"] == "complete" and report["seconds_per_update"] == 1
    assert report["measured_updates"] == 30 and report["samples_per_second"] == 8
    assert report["process_peak_allocated_gib"] == 20 and report["process_peak_reserved_gib"] == 30
    assert benchmark["summarize"](tmp_path, 40, 10, 3, 2, 4, 0)["status"] == "failed"
    assert "seconds_per_update" not in benchmark["summarize"](tmp_path, 40, 10, 1, 2, 4, 1)


def test_benchmark_refuses_busy_gpu(benchmark):
    check = benchmark["check_devices"]
    check.__globals__["subprocess"] = SimpleNamespace(check_output=lambda *args, **kwargs: "0, 17, 0\n1, 33000, 99\n")
    assert check(["0"])["0"] == (17, 0)
    with pytest.raises(RuntimeError, match="busy"):
        check(["1"])


@pytest.mark.parametrize("synchronize", [False, True])
def test_cuda_timing_fence_is_opt_in_and_peak_values_are_recorded(monkeypatch, synchronize):
    from llava.train import memory

    if synchronize:
        monkeypatch.setenv("OPENFLY_BENCHMARK_SYNC", "1")
    else:
        monkeypatch.delenv("OPENFLY_BENCHMARK_SYNC", raising=False)
    sync = Mock()
    monkeypatch.setattr(memory.torch.cuda, "synchronize", sync)
    for name, value in (
        ("memory_allocated", 1),
        ("memory_reserved", 2),
        ("max_memory_allocated", 3),
        ("max_memory_reserved", 4),
    ):
        monkeypatch.setattr(memory.torch.cuda, name, lambda device, value=value: value)
    record = Mock(return_value=None)
    monkeypatch.setattr(memory, "record_memory", record)
    memory.TrainingMemoryCallback.snapshot(
        "train_step_end", SimpleNamespace(device=SimpleNamespace(type="cuda")), SimpleNamespace(global_step=3)
    )
    assert sync.call_count == int(synchronize)
    assert record.call_args.kwargs["gpu_peak_allocated_bytes"] == 3
    assert record.call_args.kwargs["gpu_peak_reserved_bytes"] == 4


@pytest.mark.parametrize("do_eval", [False, True])
def test_final_airvln_evaluation_respects_do_eval(do_eval):
    path = ROOT / "llava/train/train.py"
    tree = ast.parse(path.read_text())
    block = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Call)
        and ast.unparse(node.body[0].value.func) == "trainer.save_metrics"
        and ast.literal_eval(node.body[0].value.args[0]) == "train"
    )
    trainer = SimpleNamespace(save_metrics=Mock(), evaluate=Mock(return_value={"accuracy": 0.5}), train_dataset=[1])
    namespace = {
        "model_args": SimpleNamespace(navigation_action_space="airvln"),
        "training_args": SimpleNamespace(do_eval=do_eval),
        "train_result": SimpleNamespace(metrics={}),
        "data_args": SimpleNamespace(airvln_train_probe_samples=0),
        "trainer": trainer,
    }
    exec(compile(ast.Module(body=[block], type_ignores=[]), str(path), "exec"), namespace)
    assert trainer.evaluate.call_count == int(do_eval)
