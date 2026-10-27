# 子目标完成判别器：DILLM 对比、弱监督训练与实验设计

## 1. 文档目的

本文整理 DILLM 与当前项目在子目标分解、子目标完成判断和子目标切换方面的实现差异，并给出以下内容：

- DILLM 论文设计与公开代码实现分析；
- 当前项目时序完成判别器的结构和设计理由；
- 当前弱监督数据与训练流程；
- 可以从 DILLM 借鉴的设计；
- DILLM-style baseline 的实现方式；
- 推荐的消融实验、评价指标与公平对比协议。

本文所称“当前项目”指 `Navila-W-Codex`。DILLM 分析基于本地目录 `/mnt/sdc/weiguanzhao/DILLM` 中的论文和公开代码。

## 2. 问题定义

一条长导航指令会被分解为按顺序执行的子目标：

```text
完整指令
  -> 子目标 1
  -> 子目标 2
  -> ...
  -> 最终子目标
```

动作模型负责回答“当前一步应该怎么走”，子目标完成判别器负责回答“当前子目标是否已经完成，是否应该切换到下一子目标”。这两个问题不应混为一体：动作模型输出 `STOP` 不一定代表中间子目标完成，而看到目标物体也不一定代表已经满足靠近、经过或转向等完成条件。

## 3. DILLM 的实现

### 3.1 子目标分解

DILLM 使用本地 ChatGLM-6B 将完整指令离线分解为自然语言子指令。其提示要求模型：

- 将指令拆成多个详细子指令；
- 使用英文；
- 按数字编号；
- 每个子指令以句号结束；
- 不输出额外信息。

分解脚本位于：

```text
/mnt/sdc/weiguanzhao/DILLM/tasks/R2R/data/instruction_decomposition.py
```

R2R 中每条路径有三种语言描述，因此脚本分别分解三条描述，并把结果保存为嵌套字符串列表：

```json
{
  "instructions": [
    "Walk between the columns and make a sharp turn right..."
  ],
  "subgoals": [
    [
      "Walk between the columns.",
      "Make a sharp turn right.",
      "Walk down the steps.",
      "Stop on the landing."
    ]
  ]
}
```

正式训练和测试直接读取预处理 JSON；agent 中预留的在线 ChatGLM 分解代码被注释掉。该方案比按标点或连接词切分更能保留动作与地标之间的语义关系，但输出解析依赖固定的 `1. `、`2. ` 格式，且子目标只有自然语言字符串，没有结构化的地标类型、完成条件或步数预算。

### 3.2 子目标如何参与动作预测

DILLM 同时编码完整指令和当前子指令：

1. 完整指令在 episode 开始时由 BiLSTM 编码；
2. 当前子指令在切换时由相同编码器编码；
3. decoder 分别对完整指令和当前子指令计算 attention；
4. 将轨迹隐藏状态、完整指令上下文和子指令上下文拼接，用于候选 viewpoint 打分。

这样既能聚焦当前任务，也能保留完整指令中的上下文。例如，当前子指令为 `follow it around` 时，完整指令可以帮助模型确定 `it` 的指代对象。

论文将这一思路称为 Cascaded Multi-Scale Attention（CMA）。公开代码更接近两个文本尺度分别 attention 后拼接，与论文公式中的严格级联权重融合存在一定差异。

### 3.3 论文中的完成判断：MFD

DILLM 提出 Multi-modal Fusion Discriminator（MFD），将子目标完成判断建模为：

```text
场景 grounding
+ 物体 grounding
+ 动作/方向信息
+ 子指令文本特征
-> MLP
-> 完成概率
```

设计理由是单纯的图文匹配无法覆盖所有完成条件。例如，远距离看到桌子并不代表已经走到桌子附近，而 `turn left` 也不能仅靠物体是否出现在画面中判断。

### 3.4 公开代码中的 MFD 输入

DILLM 代码中的 `FFNet` 使用：

- 36 维场景匹配分布；
- 36 维物体匹配分布；
- 方向编码，训练脚本中为 128 维；
- 640 维 CLIP 子指令文本特征。

默认总输入维度为：

```text
36 + 36 + 128 + 640 = 840
```

网络结构是：

```text
Linear(840, 64)
-> ReLU
-> Linear(64, 1)
-> Sigmoid
```

场景特征来自当前 viewpoint 的 36 个 CLIP RN50x4 全景视角。每个视角与当前子指令文本计算余弦相似度，再在 36 个方向上做 softmax。

物体特征来自预计算对象特征。原始 12 个水平视角被复制到三个俯仰层级，形成 36 个方向，同样与子指令文本计算相似度分布。论文描述对象由 Fast R-CNN 提取并用深度过滤到 3 米以内；公开运行代码只读取预计算特征，相关过滤应发生在离线阶段。

论文公式将第三种输入称为动作，但公开代码实际传入当前 heading 和 elevation 的方向编码，而不是离散动作 ID。

### 3.5 DILLM 的实际切换逻辑

公开代码的切换条件为：

```python
if t % option_step == 0 or finish_flag.all():
    switch_to_next_subgoal()
```

训练和测试脚本均设置 `option_step=3`，因此系统无论 MFD 输出如何，都会每三步切换一次。MFD 只能在固定边界之前触发提前切换。

此外，`finish_flag.all()` 要求整个 batch 的所有样本都判断完成，之后整个 batch 同步递增子目标索引。这不是逐 episode 的独立状态机，在 batch size 较大时，MFD 提前切换几乎很难触发。

### 3.6 DILLM 公开代码中的训练缺口

公开仓库虽然创建、保存并调用了 discriminator optimizer，但没有发现：

- 子目标完成标签；
- BCE 或其他分类损失；
- MFD 单独预训练脚本；
- 将完成概率纳入策略梯度的 log probability；
- 可微分的子目标切换路径。

完成输出被 `detach()` 后转为 NumPy 布尔值，只参与 Python 控制流。导航 RL loss 只包含动作策略、critic 和 entropy 等项，因此 MFD 参数无法从该 loss 获得梯度。除非原实验使用了未公开的标签、checkpoint 或训练代码，否则本地公开版本不能完整复现论文所述的“可训练 MFD”。

论文描述在子目标完成时令折扣因子为零，而代码实际在每个固定三步 option 边界将 bootstrap 系数设为零。因此公开实现更接近固定长度 option，而不是严格按照动态完成边界进行回报截断。

## 4. 当前项目的子目标完成判别器

### 4.1 总体流程

当前项目将完成判断实现为一个独立、轻量的时序分类器：

```text
当前图像
  -> NaVILA 动作模型 -> 当前动作
  -> 冻结 SigLIP -> 当前/下一子目标相似度
  -> 因果特征构造
  -> 动作 embedding + MLP + GRU
  -> 完成概率
  -> 最小步数、连续确认和超时保护
  -> 继续、切换或最终 STOP
```

主要代码包括：

```text
llava/navigation/completion_classifier.py
llava/navigation/subgoal_scorer.py
llava/navigation/schemas.py
llava/navigation/prompting.py
scripts/build_subgoal_completion_dataset.py
scripts/train_subgoal_completion.py
OpenFly-Platform/train/eval.py
```

### 4.2 输入特征

每一步包含 8 个数值特征：

1. `score_current`：当前图像与当前子目标地标的 SigLIP 相似度；
2. `score_delta`：当前相似度相对上一帧的变化；
3. `peak_drop`：历史最高当前目标分数与当前分数的差；
4. `score_next`：当前图像与下一子目标的相似度；
5. `next_margin`：`score_next - score_current`；
6. `active_progress`：当前子目标执行步数除以 `max_steps`，上限为 2；
7. `is_final`：当前是否为最终子目标；
8. `has_next`：是否存在下一子目标。

这些特征表达的不只是“目标是否出现”，还包括接近、达到峰值、经过目标以及进入下一阶段的趋势。

OpenFly 的 10 类动作被映射为 16 维可学习 embedding。这里的“最近动作”不是手工统计，而是每个时间步输入动作 embedding，并由 GRU 累积动作序列信息。

### 4.3 网络结构

```text
8 维数值特征 + 16 维动作 embedding
-> Linear(24, 64)
-> ReLU
-> LayerNorm
-> GRU(input=64, hidden=64)
-> Linear(64, 32)
-> ReLU
-> Dropout(0.1)
-> Linear(32, 1)
```

训练时可以使用不同长度的序列和 `pack_padded_sequence`；在线测试时每一步只输入一个时间步，并保存 GRU hidden state。

使用 GRU 的原因是子目标完成通常是一个过程，而不是单帧属性。典型模式可能是：

```text
当前目标分数持续上升
-> 达到峰值
-> 当前目标分数下降
-> 下一目标分数上升
-> 动作模式发生变化
-> 当前子目标完成
```

### 4.4 在线控制规则

分类器输出 logit，经 sigmoid 得到完成概率。默认控制规则为：

- 至少执行 3 步后才允许完成；
- 完成概率至少达到 0.7；
- 连续 2 帧达到阈值才确认；
- 达到子目标 `max_steps` 时强制超时切换。

切换子目标后，以下状态都会重置：

- 上一帧分数；
- 当前目标历史峰值；
- 当前子目标执行步数；
- GRU hidden state；
- 连续确认计数；
- IGKS 的子目标相关记忆。

最终子目标确认完成后强制输出 `STOP`。中间子目标阶段，NaVILA 单独预测出的 `STOP` 默认不会终止整个 episode。

## 5. 当前项目的弱监督训练

### 5.1 监督数据来源

训练数据生成脚本读取：

- RLDS episode；
- 对应的结构化指令分解；
- 当前图像；
- 当前动作；
- 可选的逐步子目标对齐标注。

有两种子目标对齐方式。

#### 外部对齐标注

标注文件使用：

```text
(episode_id, step_index) -> 当前所属子目标
```

标注并不直接提供完成标签，而是指出每一步属于哪个子目标。脚本据此识别连续子目标片段。

#### `max_steps` 比例伪对齐

如果没有外部标注，则根据所有子目标的 `max_steps` 比例，把完整 episode 分配给各个子目标。这是一种启动训练的伪标签，不保证分界点是真实完成位置。

### 5.2 正负标签生成

对每个连续子目标片段，默认把最后两帧标为正样本，其余帧标为负样本：

```text
子目标片段：5  6  7  8  9  10
完成标签：  0  0  0  0  1   1
```

这表示“当前是否进入子目标完成窗口”，而不是只监督唯一的切换瞬间。短正样本窗口可以容忍边界标注误差，也与测试时连续两帧确认相匹配。

每条离线 JSONL 样本包含：

```json
{
  "episode_id": "123",
  "subgoal_id": "g2",
  "step_index": 17,
  "score_current": 0.54,
  "score_next": 0.31,
  "action_id": 2,
  "is_final": false,
  "max_steps": 20,
  "label": 0
}
```

SigLIP 只在离线数据生成和在线评分时使用，保持冻结，不接受完成分类损失的梯度。

### 5.3 因果序列样本

同一 episode、同一子目标内的数据按时间排序，并为每一步构造一个因果前缀：

```text
[x1]                 -> y1
[x1, x2]             -> y2
[x1, x2, x3]         -> y3
...
[x(t-15), ..., xt]   -> yt
```

默认最大训练序列长度为 16。模型只看到当前及过去信息，不读取未来帧，因此训练方式可直接用于在线推理。

### 5.4 损失与数据划分

完成分类器使用加权二元交叉熵：

```python
BCEWithLogitsLoss(
    pos_weight=negative_count / positive_count
)
```

由于完成窗口很短，正样本明显少于负样本，`pos_weight` 用于避免模型通过始终预测未完成获得较高表面准确率。

训练集和验证集按 `episode_id` 的稳定哈希划分，而不是随机划分帧或时序窗口，避免同一条轨迹的相邻画面同时进入训练和验证集。训练使用 AdamW、梯度裁剪，并按最低验证 loss 保存 checkpoint。

### 5.5 弱监督的主要局限

当前流程具有完整、可反向传播的分类监督，但监督质量取决于子目标边界：

- 没有真实对齐时，模型可能主要学习执行时间和 `max_steps`；
- 片段最后两帧未必是真实完成窗口；
- 当前标签没有直接使用目标距离、目标区域进入事件或转向角完成事件；
- 当前 SigLIP 提示主要编码 landmark，没有完整编码 termination 条件；
- 训练最多使用最近 16 步，而在线 GRU hidden state 会持续到当前子目标结束；
- 当前时刻输入的是动作模型刚预测、尚未执行的动作，而不是单独显式输入上一已执行动作。

因此，它比 DILLM 公开代码具备更完整的训练闭环，但仍属于弱监督完成判断。

## 6. DILLM 与当前项目对比

| 维度 | DILLM 论文/代码 | 当前项目 |
|---|---|---|
| 子目标表示 | 自然语言字符串 | 结构化 action、landmark、termination、max_steps |
| 指令上下文 | 完整指令与当前子指令联合 attention | 当前子目标提示及最近完成摘要 |
| 场景输入 | 36 方向全景 CLIP 分布 | 当前单目帧 SigLIP 分数 |
| 物体输入 | 预计算的 36 方向物体 grounding | 暂无独立物体 grounding |
| 动作/姿态 | 代码实际使用方向编码 | 离散动作 embedding |
| 当前目标 | 完整子指令文本 | 当前 landmark 相似度及动态特征 |
| 下一目标 | 未显式输入 | 显式输入下一目标分数及 margin |
| 时序建模 | 单帧 MLP | GRU + 因果统计特征 |
| 完成监督 | 公开代码未发现有效 loss | 明确的标签与加权 BCE |
| 切换粒度 | batch 同步且固定 3 步兜底 | 每个 episode 独立状态 |
| 防抖 | 单帧 0.5 阈值 | 最小步数与连续帧确认 |
| 超时 | 固定 option 周期 | 每个子目标独立 max_steps |
| 最终停止 | 导航策略 STOP | 最终子目标确认后 STOP |

## 7. 可以从 DILLM 借鉴的设计

### 7.1 使用完整子指令文本

当前 SigLIP scorer 主要根据 landmark 构造文本，例如 `a photo containing red building`。可以增加完整子目标表示：

```text
action + landmark + termination
```

例如区分：

```text
approach the tower
pass the tower
turn left at the tower
```

三者 landmark 相同，但完成条件不同。完整子指令 embedding 能提供更强的动作与终止语义。

### 7.2 增加物体 grounding

可利用当前 IGKS 中已有的 YOLO 检测结果：

1. 提取当前帧中目标区域；
2. 用 SigLIP 编码目标 crop；
3. 与当前子目标 landmark 或完整文本计算相似度；
4. 提取最大物体分数、top-k 分数、区域大小和中心位置；
5. 将其作为完成分类器输入。

物体区域比整幅图像更适合判断小目标是否已接近。

### 7.3 增加姿态与运动信息

对于 `turn left`、`face the building` 等子目标，应加入：

- 当前 yaw/pitch；
- 相对开始姿态的角度变化；
- 最近动作累计转角；
- 运动距离或速度；
- 目标区域相对图像中心的位置。

这比单独依赖图文相似度更适合动作型完成条件。

### 7.4 保留时序设计

DILLM 的多模态信息可以作为新增输入，但不建议用单帧 MLP替换当前 GRU。更合理的增强方式是：

```text
场景特征
+ 物体特征
+ 姿态特征
+ 动作 embedding
+ 当前/下一目标动态分数
-> GRU
-> 完成概率
```

## 8. DILLM-style baseline

不建议直接运行 DILLM 公开 discriminator 作为 baseline，因为它依赖 Matterport3D 的 36 视角输入，且公开代码缺少有效监督。本项目已实现一个适配 OpenFly 的 `DILLM-style MFD baseline`，并明确将其作为论文思想的任务适配版本，而非原始 MFD 的逐项复现。

### 8.1 推荐 baseline 定义

输入当前单帧信息：

- 当前图像与完整当前子目标的绝对相似度；
- YOLO 区域与当前子目标的 object grounding 分数；
- 当前动作 embedding；
- 当前 yaw/pitch 或相对姿态变化；
- 当前子目标文本 embedding。

模型保持单帧两层 MLP：

```text
concat(features)
-> Linear(input_dim, 64)
-> ReLU
-> Linear(64, 1)
```

模型使用 `Linear(input_dim, 64) -> ReLU -> Linear(64, 1)`，其中输入为当前行的 8 维相似度/进度特征与 16 维动作 embedding。训练时与当前 GRU 使用完全相同的弱监督标签、episode 划分和加权 BCE；在线时共享最小步数、连续帧确认和 max_steps 超时控制。MFD 本身不维护 GRU 隐状态，因而对照主要衡量递归时序建模的增益。

原始 DILLM 的场景/物体 36 方向分布、方向角特征和 640 维 CLIP 文本向量不能从当前 OpenFly 单帧数据与现有训练 JSONL 中直接获得。因此当前实现保留 MFD 的单帧两层 MLP 融合形式，并使用 OpenFly 已有特征；结果应报告为 `DILLM-style MFD (OpenFly-adapted)`。

训练命令：

```bash
bash scripts/navigation/train_dillm_mfd.sh
```

使用该 baseline 评估：

```bash
SUBGOAL_COMPLETION_METHOD=dillm_mfd bash scripts/navigation/eval_with_subgoal_completion.sh
```

默认权重保存在 `checkpoints/subgoal_completion/dillm_mfd/best.pt`。也可以通过 `SUBGOAL_COMPLETION_CHECKPOINT` 指定权重路径。

### 8.2 三个主要对照组

1. `Fixed-step`：不使用学习模型，每固定 N 步切换；
2. `DILLM-style MFD`：单帧多模态 MLP；
3. `Temporal GRU`：当前完整时序完成分类器。

`Fixed-step` 给出简单下界，`DILLM-style MFD` 衡量单帧多模态融合能力，`Temporal GRU` 衡量时序建模和下一目标信息带来的增益。

## 9. 推荐消融实验

### 9.1 核心消融

| 实验 | 改动 | 验证内容 |
|---|---|---|
| Fixed 3-step | 每 3 步切换 | DILLM 固定 option 下界 |
| Fixed max-steps | 到 max_steps 切换 | 仅依赖分解预算的效果 |
| Current-score threshold | 只用当前目标绝对分数 | 单一视觉相似度是否足够 |
| DILLM-style MLP | 单帧多模态特征 | 单帧融合能力 |
| MLP + dynamic features | 加 delta、peak drop、margin | 手工动态特征贡献 |
| GRU without next score | 移除 score_next 和 margin | 下一子目标证据贡献 |
| GRU without action | 移除动作 embedding | 动作历史贡献 |
| GRU without peak drop | 移除峰值回落 | “经过目标”信号贡献 |
| GRU without progress | 移除 active_progress | 时间先验贡献 |
| GRU landmark only | 只用 landmark 文本 | 当前文本方案 |
| GRU full subgoal | 使用 action+landmark+termination | 完成条件语义贡献 |
| GRU + object grounding | 加目标区域特征 | DILLM 物体信息贡献 |
| Full model | 所有输入和保护规则 | 最终方法 |

### 9.2 控制器消融

分别移除或修改：

- `min_steps`；
- 连续两帧确认；
- 超时切换；
- 最终 STOP 强制确认；
- 切换时 IGKS reset。

这些实验可区分分类器质量和外部状态机保护带来的收益。

### 9.3 监督质量消融

建议比较：

1. `max_steps` 比例伪标签；
2. 自动视觉对齐标签；
3. 人工逐步子目标对齐；
4. 使用真实距离、姿态或区域事件产生的环境标签；
5. 不同正窗口宽度，如 1、2、3、5 帧。

这组实验可以判断性能提升来自模型结构，还是来自更准确的边界监督。

## 10. 公平实验协议

所有完成判断方法应共享：

- 相同的 NaVILA 动作 checkpoint；
- 相同的训练、验证和测试 episode；
- 相同的指令分解文件；
- 相同的完成标签；
- 相同的 IGKS 配置；
- 相同的最大 episode 长度；
- 相同的随机种子；
- 相同的最终 STOP 规则，除非该规则本身是消融变量。

完成概率阈值应在验证集上分别校准，而不是无条件为所有模型固定为 0.7。为了单独比较网络结构，DILLM-style MLP 和 GRU 应优先使用相同的基础视觉分数和监督数据。

如果 DILLM-style baseline 加入了 YOLO 物体特征，而主模型没有，则应同时报告一个共享输入版本，避免把额外模态收益错误归因于 MLP 结构。

## 11. 评价指标

### 11.1 完成分类指标

由于类别不平衡，不应只报告 accuracy。建议报告：

- Precision；
- Recall；
- F1；
- PR-AUC；
- ROC-AUC；
- 最佳阈值和固定阈值结果；
- 概率校准误差。

### 11.2 时间边界指标

- 提前切换率；
- 延迟切换率；
- 相对真实边界的平均偏移步数；
- 子目标漏切换率；
- 单个子目标重复触发次数；
- 超时切换占比。

### 11.3 完整导航指标

- Success Rate；
- SPL；
- Navigation Error；
- Oracle Success Rate；
- 平均轨迹长度；
- 最终 STOP 准确率；
- 每个 episode 的子目标切换次数；
- 因提前或延迟切换导致的失败比例。

## 12. 推荐实施顺序

1. 固化当前弱监督数据格式和 episode 级划分；
2. 实现 Fixed-step 和 Fixed-max-steps 两个无学习 baseline；
3. 实现使用共享特征的单帧 MLP baseline；
4. 将其命名为 `DILLM-style MFD`，避免声称完全复现 DILLM；
5. 在相同数据上训练 MLP 和当前 GRU；
6. 增加完整子目标文本 embedding；
7. 复用 IGKS/YOLO 增加 object grounding；
8. 增加姿态和运动特征；
9. 补充真实子目标边界或环境事件监督；
10. 完成分类、边界定位和端到端导航三层评估。

## 13. 总结

DILLM 最值得借鉴的是“场景、物体、动作/方向和完整子指令联合判断”的多模态思路，以及同时使用局部子指令与完整指令上下文指导导航。其公开代码中的 MFD 训练闭环、逐 episode 切换和动态 option 边界并不完整，因此不能直接作为可靠的可训练 baseline。

当前项目的优势是具有明确的弱监督标签、加权 BCE、episode 级数据隔离、GRU 时序建模和逐 episode 在线控制。主要不足是监督边界较弱、视觉 scorer 主要关注 landmark、缺少显式物体 grounding 和姿态完成信息。

最合理的实验路线是：以 Fixed-step 为下界，以经过 OpenFly 适配且可监督训练的 DILLM-style 单帧 MLP 为 baseline，以当前 Temporal GRU 为主要方法，再逐项验证下一目标信息、动作历史、动态分数、完整完成条件和物体 grounding 的贡献。
