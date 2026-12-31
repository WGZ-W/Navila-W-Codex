# Navila-W-Codex




## OpenFly
- 指令分解，+ 子目标完成判别器， 有效
- 设置好 **Qwen Prompt** 进行指令分解

## AerialVLN
- 已测试 AerialVLN 数据集，结果很差
- 目前正在**收集** AerialVLN-S 数据，收集好后进行训练和测试
- 已经收集和训练好了 AerialVLN-S，现在进行测试


## OT
- 先在 OpenFly 数据集上进行训练，但是发现 Qwen 分解的指令不佳，目前正在调试
- 使用 Qwen 分解好的子指令，使用 OT 进行 **动作和子指令的对齐** 的训练