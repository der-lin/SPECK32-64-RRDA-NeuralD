---
name: SPECK32/64 神经区分器攻击失败分析与改进方案
description: 分析基于神经区分器的SPECK32/64缩减轮差分密钥恢复攻击失败的根本原因，并提出改进策略和执行路径
type: reference
---

## 失败现象
- 8轮区分器训练 loss 始终 ~0.25 (随机基线), AUC=0.50, TPR=0.0/TNR=1.0
- 模型收敛到平凡解: 对所有输入预测 ~0.5 (sigmoid(0))
- 9轮攻击: 所有2^16个候选密钥得分相同 → argmax恒为 key=0 → 成功率 0%
- 三个变体(Baseline/Crypto-Aware/Multi-Diff)均失败

## 根因(按重要性)

### 根因1: 8轮SPECK差分信号极弱(致命,物理限制)
MILP搜索证明4+轮无可行差分特征(不可修复)。但统计残差存在,Gohr 2019经大量调参后AUC≈0.52。

### 根因2: MSE+L2正则化加速平凡解收敛
MSE损失图上,"预测0.5"是宽最小值。对所有输入输出logit≈0获得MSE=0.25。L2正则化(weight_decay=1e-5)驱动权重趋零,强化了平凡解。

### 根因3: 攻击轮数与区分器轮数匹配问题
Gohr的9轮攻击使用8轮区分器(极难训练)。实际更可行的方案:7轮区分器(AUC≈0.60)+KeyAveraging扩展→等效8轮。

### 根因4: 11轮攻击中的Profile回合不匹配(BUG)
attack11.py:compute_wrong_key_profile使用 rounds_train=8 计算Profile(10轮加密→剥1轮→9轮有效),但使用的是7轮模型。且整个attack11.py未调用KeyAveraging。
KeyAveraging已正确实现(keyavg.py)但未集成。

### 根因5(次要): 训练策略可优化
batch_size=5000可能过度平滑梯度;cyclic LR对弱信号适应性差。

## 改进方案执行路径

### 阶段D: 验证流水线正确性(先决, ~4-6h)
1. 创建5轮config(speck32_64_rr5.yaml): rounds_train=5, model.blocks=10
2. 训练5轮区分器 → AUC应>0.85
3. 创建6轮config: rounds_train=6, rounds_attack=7
4. 6轮攻击(5轮区分器+剥1轮) → 成功率应>50%
目的:证明代码流水线正确,问题仅在8轮难度。

### 阶段A: 降轮+KeyAveraging(~6-9h, 可过夜)
1. 训练7轮区分器(1 block, rounds_train=7)
2. 9轮攻击: 7轮区分器+KeyAveraging→等效8轮
3. 11轮攻击: 修复Profile计算(rounds_train_profile=7而非8)并集成KeyAveraging

### 阶段B: 改进8轮训练(可选, ~8-18h)
- BCEWithLogitsLoss代替MSE
- 移除/降低L2正则化
- LR预热+CosineAnnealing
- batch_size减小至1000-2000
- 标签平滑(target=0.9/0.1)

### 阶段C: 特征工程(可选, ~8-18h)
- 直接使用XOR差分作为输入(2,16)而非(4,16)
- Transformer/MLP-Mixer架构

## 代码已验证正确
- SPECK ARX轮函数(KAT 22轮通过)
- 密钥扩展(KAT通过)
- 比特编码(Gohr论文MSB-first)
- dec_round_broadcast(与标量_dec_round等价)
- forward_logits(对数似然比累加等价于Gohr Eq.3)
- KeyAveraging(keyavg.py, Algorithm 1正确)
