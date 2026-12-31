# 项目结构与数据流

本文档梳理 `Navila-W-Codex` 的整体定位、代码目录、主要数据流和常用入口，便于在 OpenFly / AirVLN / AerialVLN-S 与子目标对齐实验之间切换。更细的实验参数见 `docs/` 下各专题文档。

## 1. 项目定位

项目基于 **NaVILA** 的 VLM + 动作头框架，面向**空中视觉语言导航**做训练、评估和算法实验：

- **底层动作模型**：输入当前 RGB（可选历史帧 / IGKS 关键帧 / 空间池化历史）与语言指令，输出离散导航动作。
- **层级导航（OpenFly）**：先用 Qwen 将长指令分解为有序子目标；运行时用 SigLIP 相似度 + 子目标完成分类器判断当前子目标是否完成，并切换到下一子目标。
- **多数据集**：OpenFly（RLDS 格式）、AerialVLN、AerialVLN-S。
- **当前算法实验重点**：Qwen v2 子目标分解质量，以及使用**单调熵最优传输（Monotone OT）**对专家动作与有序子目标做弱对齐，生成完成分类器的软标签。

## 2. 目录结构

```text
Navila-W-Codex/
├── llava/                       # NaVILA 模型、训练、数据与导航核心代码
│   ├── model/                   # 模型结构与动作头
│   │   ├── configuration_llava.py   # LlavaConfig，含 history_output_grid_size 等配置
│   │   ├── llava_arch.py            # 多模态前向与历史 token 拼接
│   │   ├── history_mamba.py         # 历史帧编码
│   │   ├── history_pooling.py       # 历史特征空间池化
│   │   ├── action_head.py           # 动作分类头与 8/10 动作协议
│   │   └── builder.py               # 加载 pretrained / LoRA checkpoint
│   ├── data/                    # 数据管线
│   │   ├── openfly.py               # OpenFly RLDS 数据集适配
│   │   ├── rlds_pipeline.py         # RLDS 读取/解码/流水线
│   │   ├── airvln.py                # AerialVLN manifest 数据集与分区校验
│   │   ├── airvln_prepare.py        # AerialVLN/‑S 注释校验、manifest 写出
│   │   └── airvln_episode_cache.py  # pickle-LMDB 专家帧缓存读取/校验
│   ├── navigation/              # 导航评估、子目标与 OT
│   │   ├── schemas.py               # Subgoal / Decomposition schema 与校验
│   │   ├── prompting.py             # 构造子目标提示词
│   │   ├── subgoal_scorer.py        # SigLIP 当前/下一/全子目标打分
│   │   ├── completion_classifier.py # temporal GRU / DiLLM-MFD 完成分类器
│   │   ├── monotone_ot.py           # 单调熵 OT 对齐（后验、边界、Viterbi 路径）
│   │   ├── airvln.py                # AirVLN episode 读取与单 episode 评估循环
│   │   ├── airvln_environment.py    # AirVLN 仿真环境包装与传感器校验
│   │   ├── airvln_observations.py   # 观测诊断、错误类型
│   │   └── airvln_progress.py       # episode 级进度、失败跳过、断点恢复、汇总
│   ├── igks/                    # IGKS 关键帧选择、缓存与选择器
│   ├── train/                   # 训练入口、trainer、数值/显存/checkpoint 工具
│   └── utils/                   # 通用工具
├── scripts/
│   ├── navigation/              # 数据准备、分解生成、子目标构建、AirVLN 评估 launcher
│   ├── train/                   # OpenFly / AirVLN / AerialVLN-S 训练 launcher
│   ├── build_subgoal_completion_dataset.py  # 子目标完成分类器数据构建（budget / annotations / monotone_ot）
│   ├── train_subgoal_completion.py          # 完成分类器训练
│   ├── precompute_openfly_igks.py           # 预计算 OpenFly IGKS 关键帧缓存
│   └── profile_openfly_rlds_memory.py       # RLDS 内存剖析
├── OpenFly-Platform/            # OpenFly 仿真评测平台，入口 train/eval.py
├── evaluation/                  # Habitat / VLN-CE 评测相关
├── tests/                       # CPU/mock 回归测试
├── docs/                        # 各专题实验说明
├── data/                        # 运行产物：manifest、JSONL、分解、审计图（不入库）
├── checkpoints/                 # 运行产物：模型/LoRA/分类器权重（不入库）
└── logs/                        # 运行产物：训练/评估/诊断日志（不入库）
```

## 3. 主要数据流

### 3.1 OpenFly 底层动作模型

```text
OpenFly RLDS (vln_history)
        │  llava/data/openfly.py + rlds_pipeline.py
        ▼
NaVILA 动作头训练 (scripts/train/openfly_action_head.sh)
  - TRAIN_MODE=frozen/lora
  - 指令 + 当前帧 + 历史帧（可启用 IGKS / history pooling）
  - 输出 10 类动作（OpenFly 动作协议）
        ▼
checkpoints/navila-openfly-.../checkpoint-*
```

关键文件：
- 配置与模型：`llava/model/configuration_llava.py`、`llava/model/llava_arch.py`、`llava/model/action_head.py`
- 历史帧：`llava/model/history_mamba.py`、`llava/model/history_pooling.py`、`llava/igks/*`
- 训练入口：`llava/train/train_mem.py`，由 `scripts/train/openfly_action_head.sh` 调起

### 3.2 OpenFly 层级子目标导航

```text
OpenFly vln_history manifest (JSONL)
        │  scripts/navigation/generate_openfly_decompositions.py
        │  (本地 Qwen，版本化 prompt，缓存复用，coverage.json 校验)
        ▼
data/decompositions/openfly/vln_history_v2/<episode_id>.json
  - 每个 episode 的有序 Subgoal 列表（action/landmark/termination/max_steps）
        │
        ├── 训练分支：scripts/navigation/build_subgoal_completion_data.sh
        │     └── scripts/build_subgoal_completion_dataset.py
        │          - alignment-method: budget / annotations / monotone_ot
        │          - 读取 RLDS 帧 + SigLIP 打分 + 对齐目标
        │          ▼
        │       data/subgoal_completion/train*.jsonl
        │          └── scripts/train_subgoal_completion.py
        │               ▼
        │          checkpoints/subgoal_completion/best.pt（或 dillm_mfd）
        │
        └── 评估分支：scripts/navigation/eval_with_subgoal_completion.sh
              └── OpenFly-Platform/train/eval.py
                   - NaVILA 动作模型给出动作
                   - SigLIP 计算当前/下一子目标分数
                   - completion classifier 决定是否切换子目标
                   - IGKS/历史帧与子目标进度共同构成决策状态
                   ▼
              logs/eval/eval-<run>.summary.json + samples.jsonl
```

评估所需环境变量和默认路径见 `scripts/navigation/eval_with_subgoal_completion.sh` 与 `docs/subgoal_completion_discriminator_analysis.md`。

### 3.3 Monotone OT 弱对齐（OpenFly）

```text
OpenFly RLDS 帧 + v2 子目标分解
        │
        ├─ SigLIP 对每帧 × 每个子目标打分（score_all，图像只编码一次）
        ├─ build_alignment_cost：视觉代价 + 弱动作族不匹配惩罚
        └─ monotone_entropic_transport：
             前向/后向 DP 求 posterior
             Viterbi 求单调离散 assignment
             boundary_after / completion_targets 作为软边界标签
        ▼
build_subgoal_completion_dataset.py
  - 跳过 steps < subgoals 的 episode
  - 输出 label ∈ [0,1] 与 label_weight
  - 可选写出 alignment audit JSONL + 拼图 contact sheet 供人工检查
        ▼
data/subgoal_completion/train.monotone_ot*.jsonl
        │  scripts/train_subgoal_completion.py（加权 soft-label BCE）
        ▼
OT 完成分类器 checkpoint
```

命令与验证顺序见 `docs/subgoal_monotone_ot.md`。主要脚本：
- `scripts/navigation/generate_openfly_decompositions.sh` / `.py`
- `scripts/navigation/build_subgoal_completion_data.sh`
- `scripts/build_subgoal_completion_dataset.py`
- `llava/navigation/monotone_ot.py`
- `llava/navigation/subgoal_scorer.py`
- `scripts/train_subgoal_completion.py`

### 3.4 AirVLN / AerialVLN-S 训练与评估

```text
DATA/data/<dataset>/{train,val_seen,val_unseen,test}.json
          dataset ∈ {aerialvln, aerialvln-s}
        │
        ├── 专家 RGB 缓存：scripts/navigation/collect_airvln_pickle_cache.py
        │      - 请求 RGB（可选关闭 depth）
        │      - 校验 pose/action 对齐
        │      - 写入 pickle-LMDB：DATA/img_features/episode_cache/<dataset>/train
        │      - 场景重试、失败记录在 collection_report.json
        ▼
准备 manifest：scripts/navigation/prepare_airvln_full_training.sh
          └── scripts/navigation/prepare_airvln_training.py
                - 校验 action 0..7、terminal STOP、reference_path
                - 生成帧目录、train.json / dev.json、coverage.json
                - AerialVLN-S：自动排除与 val_seen 重叠的路线
                ▼
data/airvln/full_instruction/（标准）或 data/airvln/aerialvln_s_full_instruction/（S）
        │
        ▼
训练：scripts/train/airvln_full_instruction.sh（通用）
      scripts/train/aerialvln_s_full_instruction.sh（AerialVLN-S 8 动作 full-instruction）
        - 资产：NaVILA 8B + LoRA，4 帧 recent history，history_output_grid_size
        - 输出 checkpoints/navila-airvln* / navila-airvln-s-full-lora
        ▼
评估：scripts/navigation/eval_airvln.py
      scripts/navigation/eval_airvln_7600.sh（封装）
      scripts/navigation/eval_airvln_latest.sh（自动选最新完整 checkpoint）
      scripts/navigation/eval_aerialvln_s.sh（AerialVLN-S full-instruction）
        - create_environment 包装 AirVLN 仿真与传感器
        - EvaluationProgress：失败 episode 重试/跳过、断点恢复、逐 episode 落盘
        - 输出 config.json / summary.json / samples.jsonl / steps.jsonl / failures.jsonl
```

子目标模式评估还依赖：
- `scripts/navigation/prepare_airvln_decompositions.py` 生成分解；
- `scripts/navigation/eval_airvln.py` 的 `--decompositions`（AerialVLN-S 默认目录需显式指定或按 dataset 调整）；
- SigLIP scorer 与 completion classifier checkpoint。

## 4. 关键数据格式与约定

- **OpenFly RLDS**：`vln_history`，每条 episode 含 instruction、逐步观察图像与动作向量；训练由 `llava/data/openfly.py` 读取。
- **分解 JSON**：`Decomposition(episode_id, instruction, instruction_sha256, backend, subgoals)`；`Subgoal` 字段为 `id, action, landmark, landmark_type, termination, max_steps`，由 `llava/navigation/schemas.py` 校验。
- **完成分类器数据 JSONL**：每行至少包含 `episode_id, subgoal_id, step_index, score_current, score_next, action_id, is_final, max_steps, label`；OT 模式额外包含 `label_weight` 与对齐元数据。
- **AirVLN pickle-LMDB**：payload 为 `[observations, previous_actions, oracle_actions]`，其中 observations 含每步 pre-action uint8 RGB 与 WXYZ pose；动作使用原生 ID 0..7（0 为 terminal STOP）。
- **AirVLN manifest**：`metadata` 包含 `dataset_variant`、`partition`、`workspace` 等；`trajectories` 按 trajectory 聚合，训练前由 `validate_partitions` 校验 train/dev 泄漏与数据集变体一致。
- **评估产物**：每个 run 独立输出目录；`summary.json` 给出完成/失败/尝试数、指标覆盖率；`failures.jsonl` 记录可重试环境错误；`steps.jsonl` 记录决策事件。

## 5. 常用入口速查

```bash
# OpenFly 动作模型训练（frozen / lora）
TRAIN_MODE=lora bash scripts/train/openfly_action_head.sh

# 生成 OpenFly v2 子目标分解
QWEN_GPUS=0,1,2,3 bash scripts/navigation/generate_openfly_decompositions.sh

# 构建子目标完成分类器数据（预算基线 / OT）
SUBGOAL_ALIGNMENT_METHOD=monotone_ot bash scripts/navigation/build_subgoal_completion_data.sh
bash scripts/navigation/train_subgoal_completion.sh

# OpenFly 层级评估
bash scripts/navigation/eval_with_subgoal_completion.sh

# AerialVLN-S 数据准备、训练、评估
AIRVLN_DATASET=aerialvln-s bash scripts/navigation/prepare_airvln_full_training.sh
bash scripts/train/aerialvln_s_full_instruction.sh
bash scripts/navigation/eval_aerialvln_s.sh --episodes 5

# 训练前静态/回归检查（CPU）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests
```

## 6. 运行与安全约束

- **运行产物不提交**：`data/`、`checkpoints/`、`logs/` 均视为运行时产物。
- **GPU/仿真/预处理由用户运行**：完成代码修改后应提供准确命令，不直接执行训练、评估、预处理或仿真脚本。
- **分离输出目录**：切换训练模式、数据集变体或对齐方法时使用新的数据/输出目录，避免覆盖已有 checkpoint 或缓存。
- **AerialVLN-S 路线泄漏**：收集与 manifest 阶段都会排除与 `val_seen` 重叠的路线；与 `val_unseen` 重叠仍是硬错误。
- **断点恢复**：`EvaluationProgress` 通过 `config.json` 校验关键配置与 hash，仅恢复兼容的已完成 episode；失败 episode 会记录并继续，默认不因连续失败提前终止（`--max-consecutive-episode-errors 0`）。

## 7. 当前状态摘要（来自 Notes.md）

- OpenFly：指令分解 + 子目标完成判别器路线有效，但 Qwen 分解质量仍在调试。
- AerialVLN：baseline 测试结果较差。
- AerialVLN-S：已完成数据收集与 full-instruction baseline 训练，正在做测试评估。
- OT：基于 Qwen 分解结果进行动作—子目标弱对齐的训练流程正在推进（v2 分解 + monotone OT 数据构建）。
