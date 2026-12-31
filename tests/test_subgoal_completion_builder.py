import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from scripts import build_subgoal_completion_dataset as dataset_builder


def test_ot_skips_short_episode_and_audits_next_valid_episode(monkeypatch, tmp_path, capsys):
    image = np.ones((2, 2, 3), dtype=np.uint8)
    step = {
        "language_instruction": b"turn left and rise",
        "action": [0, 0, 15, 0, 0, 0, 0, 0],
        "observation": {"image_1": image},
    }
    episodes = [
        {"episode_metadata": {"episode_id": 1}, "steps": [step]},
        {"episode_metadata": {"episode_id": 2}, "steps": [step, step]},
    ]
    monkeypatch.setitem(sys.modules, "tensorflow", SimpleNamespace(config=Mock(), data=SimpleNamespace(Options=Mock())))
    reader = Mock(return_value=episodes)
    monkeypatch.setitem(
        sys.modules,
        "tensorflow_datasets",
        SimpleNamespace(
            builder=lambda *args, **kwargs: SimpleNamespace(as_dataset=reader),
            as_numpy=lambda data: data,
            even_splits=lambda split, workers: [split],
            ReadConfig=Mock(),
            decode=SimpleNamespace(SkipDecoding=Mock()),
        ),
    )
    for episode_id in (1, 2):
        (tmp_path / f"{episode_id}.json").touch()
    subgoals = (
        dataset_builder.Subgoal("g1", "turn left", "tower", "object", "face tower", 5),
        dataset_builder.Subgoal("g2", "rise", "tower", "object", "reach top", 5),
    )
    scorer = Mock()
    scorer.score_all.return_value = [0.4, 0.6]
    audit = Mock()
    monkeypatch.setattr(dataset_builder, "load_decomposition", lambda *args, **kwargs: SimpleNamespace(subgoals=subgoals))
    monkeypatch.setattr(dataset_builder, "SigLIPSubgoalScorer", lambda *args, **kwargs: scorer)
    monkeypatch.setattr(dataset_builder, "write_alignment_audit", audit)
    args = SimpleNamespace(
        alignment_method="monotone_ot",
        alignment_audit_output=tmp_path / "alignment.jsonl",
        audit_episodes=1,
        annotations=None,
        data_root=tmp_path,
        decomposition_root=tmp_path,
        siglip_model_path=tmp_path,
        output=tmp_path / "train.jsonl",
        split="train",
        device="cpu",
        num_workers=1,
        worker_index=0,
        ot_action_weight=0.15,
        ot_duration_weight=0.2,
        ot_temperature=0.2,
        positive_window=2,
        skip_missing=False,
    )
    assert dataset_builder.build(args) == 2
    assert reader.call_args.kwargs["split"] == "train"
    assert "read_config" in reader.call_args.kwargs
    assert scorer.score_all.call_count == 2
    audit.assert_called_once()
    assert audit.call_args.args[1] == "2"
    assert [json.loads(row)["episode_id"] for row in args.output.read_text().splitlines()] == ["2", "2"]
    assert "episode=1 reason=too_few_steps steps=1 subgoals=2" in capsys.readouterr().out
