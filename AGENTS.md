# Repository Guidelines

## Project Structure & Module Organization

- `llava/model/`: NaVILA language/vision components, HistoryMamba, action head, and LoRA helpers.
- `llava/data/` and `llava/igks/`: OpenFly RLDS adapters, bounded input pipelines, and keyframe selection/cache validation.
- `llava/navigation/`: subgoal schemas, similarity scoring, and GRU/MFD completion classifiers.
- `llava/train/`: trainers, checkpoint restoration, numerical checks, and memory instrumentation.
- `scripts/train/` and `scripts/navigation/`: training/evaluation launchers; standalone preprocessing utilities live in `scripts/`.
- `OpenFly-Platform/`: aerial simulator integration; `evaluation/`: Habitat/VLN-CE evaluation.
- `tests/`, `docs/`, and `assets/`: regression tests, experiment guides, and media. Treat `data/`, `checkpoints/`, and `logs/` as runtime artifacts.

## Build, Test, and Development Commands

Use the `navila` Conda environment. Review `environment_setup.sh` before running it: it installs CUDA dependencies and patches installed libraries.

```bash
conda activate navila
pip install -e '.[rlds]'  # Editable installation with TensorFlow/TFDS extras.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests
bash -n scripts/train/openfly_action_head_3gpu.sh
```

`bash scripts/train/openfly_action_head.sh` launches configurable DDP action training. The `openfly_action_head_3gpu.sh` profile defaults to LoRA on GPUs 1,2,3. Run OpenFly evaluation from `OpenFly-Platform/` using `python train/eval.py`, with `NAVILA_MODEL_PATH` and `OPENFLY_EVAL_INFO=configs/eval.json` configured.

## Coding Style & Naming Conventions

Use four-space Python indentation, `snake_case` functions/modules, and `PascalCase` classes. Black and isort use 120-character lines, configured in `pyproject.toml`. Pre-commit also checks whitespace, structured-file syntax, Markdown formatting, and large files. Run `pre-commit run --files <changed-files>`; avoid formatting unrelated files. Shell launchers use Bash strict mode and uppercase environment variables.

## Testing Guidelines

Use pytest files named `tests/test_*.py` and functions named `test_*`. Add CPU-friendly regression tests for changed behavior; use tiny models and mocked launchers instead of full training. No coverage percentage is configured. Preserve RLDS episode/step IDs, first/terminal samples, IGKS masks, and cache compatibility. Check frozen/LoRA save-load behavior and incomplete-checkpoint rejection when changing serialization. Report GPU/AirSim validation separately from CPU tests.

## Commit & Pull Request Guidelines

Use imperative, scoped messages such as `feat(openfly): add offline keyframe caching`. PRs should describe changes, link relevant issues, and report validation and compatibility impacts.

After each modification, assess and report whether a commit is warranted. If so, provide a formal English commit message scoped to the changes. Never stage or commit without explicit authorization.

## Configuration & Operational Safety

Configure paths through launcher environment variables; keep weights, datasets, logs, and secrets out of commits. Use a new output directory when switching training modes. Preserve referenced LoRA base checkpoints. Launch GPU training or simulators only when requested. See `docs/openfly_training_modes.md` and `docs/openfly_memory_audit.md` before changing resource settings.

Agents may inspect and modify repository code, configuration, tests, and documentation. Do not execute training, evaluation, preprocessing, simulator, or other project runtime scripts; provide the exact command and let the user run it. Static code checks may run when useful, but GPU jobs and commands that create or change runtime artifacts are user-run operations.
