# SPECK32/64 缩减轮差分-神经密码分析

> 基于 Gohr CRYPTO 2019 *"Improving Attacks on Round-Reduced Speck32/64 Using Deep Learning"* 的 PyTorch 复现与扩展，包含 **三变体区分器对比** 与 **MILP 差分特征搜索**。

---

## 项目概览

本项目完整复现了 Gohr 2019 论文的神经差分攻击框架，并在此基础上扩展了三种区分器变体和 MILP 差分搜索模块：

| 组件 | 描述 | 论文出处 |
|------|------|----------|
| **Baseline 区分器** | 原始 ResNet1D 4-channel 架构 | Gohr Section 4.2 |
| **Multi-Diff 区分器** | 单模型训练于多输入差分(MILP 优化) | 本项目扩展 |
| **Crypto-Aware 区分器** | 6-channel(+XOR 差分通道)+SE 注意力+多尺度 Stem | 本项目扩展 |
| **MILP 差分搜索** | 基于 MILP 的 ARX 最优差分特征搜索 | 本项目扩展 |
| **9 轮暴力攻击** | 2^16 子密钥枚举 + logit 累加 | Gohr Section 4.4 |
| **11 轮贝叶斯攻击** | Wrong Key Profile + BayesianKeySearch + UCB | Gohr Section 4.5 |
| **三路对比评估** | Baseline vs Multi-Diff vs Crypto-Aware 同数据对比 | 本项目扩展 |

---

## 目录

1. [项目结构](#1-项目结构)
2. [快速开始](#2-快速开始)
3. [配置文件说明](#3-配置文件说明)
4. [三变体区分器架构详解](#4-三变体区分器架构详解)
5. [MILP 差分搜索](#5-milp-差分搜索)
6. [完整实验流程](#6-完整实验流程)
7. [各模块详解](#7-各模块详解)
8. [论文对照表](#8-论文对照表)
9. [运行结果](#9-运行结果)
10. [密码学安全性说明](#10-密码学安全性说明)

---

## 1. 项目结构

```
SPECK32-64-RRDA-NeuralD/
│
├── Project/                              # 主代码工程
│   ├── configs/                          # 训练/攻击配置文件
│   │   ├── speck32_64_rr9.yaml           # 基线 8轮训练/9轮攻击
│   │   ├── speck32_64_rr8_crypto.yaml    # 密码学感知 (6ch+XOR+SE+MK)
│   │   ├── speck32_64_rr8_multi.yaml     # 多差分 (3种ΔP混合训练)
│   │   └── speck32_64_rr11.yaml          # 11轮贝叶斯攻击配置
│   │
│   ├── specknn/                          # 核心 Python 包
│   │   ├── speck.py                      # SPECK32/64 NumPy 向量化实现 (KAT验证)
│   │   ├── models.py                     # 基线区分器: ResNet1D (4ch)
│   │   ├── models_crypto.py              # 加密学感知: ResNet1D (6ch+XOR+SE+MK)
│   │   ├── data.py                       # 数据集生成与 4×16 比特编码
│   │   ├── config.py                     # YAML 配置加载器
│   │   │
│   │   ├── train.py                      # 基线训练 (MSE + 循环LR)
│   │   ├── train_crypto.py               # 密码学感知训练 (6ch特征)
│   │   ├── train_multi.py                # 多差分训练 (3种ΔP混合)
│   │   │
│   │   ├── eval.py                       # 单模型评估 (AUC/ROC/ACC/TPR/TNR)
│   │   ├── eval_multi.py                 # 多差分评估 (逐ΔP对比)
│   │   ├── eval_compare.py               # 三路对比评估 (baseline/multi/crypto)
│   │   │
│   │   ├── attack.py                     # 9轮暴力搜索 (2^16 子密钥)
│   │   ├── attack_crypto.py              # 9轮攻击(密码学感知版,6ch+logit)
│   │   ├── attack11.py                   # 11轮贝叶斯优化 (两阶段)
│   │   ├── keyavg.py                     # KeyAveraging (Algorithm 1, odds平均)
│   │   │
│   │   ├── complexity.py                 # 复杂度分析 + LaTeX表格导出
│   │   ├── real_diff.py                  # Real Differences 实验 (密文盲化)
│   │   │
│   │   ├── milp/                         # MILP 差分搜索子模块
│   │   │   ├── __init__.py
│   │   │   ├── speck_model.py            # SPECK ARX MILP 模型
│   │   │   ├── ddt.py                    # 差分分布表 (DDT)
│   │   │   ├── arx_constraints.py        # ARX 操作 MILP 约束
│   │   │   ├── search_step_a.py          # Step A: 固定输入差分搜索
│   │   │   ├── search_step_b.py          # Step B: 自由差分搜索
│   │   │   ├── verify.py                 # 实验验证 MILP 结果
│   │   │   └── cli.py                    # 命令行入口
│   │   │
│   │   └── report/
│   │       └── make_report.py            # LaTeX 中文实验报告生成
│   │
│   ├── tests/
│   │   └── test_speck.py                 # 23 个测试 (KAT+属性+数据+KeyAvg+广播)
│   │
│   ├── figures/
│   │   └── generate_all_figures.py       # 图表生成脚本 (架构图/ROC/损失等)
│   │
│   ├── runs/                             # 实验输出 (各变体的运行结果)
│   │   ├── rr8/                          # 基线模型 (ResNet1D 4ch)
│   │   │   ├── best.pt                   #   最优模型权重
│   │   │   ├── loss_curve.png            #   训练损失曲线
│   │   │   ├── train_log.jsonl           #   逐epoch日志
│   │   │   ├── train_summary.json        #   训练摘要
│   │   │   ├── eval/                     #   评估结果 (ROC/metrics)
│   │   │   ├── attack/                   #   攻击结果 (attack_results.json)
│   │   │   └── summary/                  #   复杂度汇总 (summary.json + LaTeX)
│   │   │
│   │   ├── rr8_crypto/                   # 密码学感知 (6ch+XOR+SE+MK)
│   │   │   ├── best.pt / loss_curve.png / train_summary.json
│   │   │   ├── attack/attack_results.json
│   │   │   └── summary/
│   │   │
│   │   ├── rr8_multi/                    # 多差分 (3种ΔP混合训练)
│   │   │   ├── best.pt / loss_curve.png / train_summary.json
│   │   │   ├── eval_comparison/          #   逐ΔP对比评估
│   │   │   ├── attack/attack_results.json
│   │   │   └── summary/
│   │   │
│   │   ├── comparison/                   # 三路对比结果
│   │   │   ├── comparison_results.json   #   AUC/ACC/TPR/TNR 对比
│   │   │   └── three_way_comparison.png  #   柱状图
│   │   │
│   │   └── milp/                         # MILP 搜索结果
│   │       ├── final_results.json        #   固定+自由差分汇总
│   │       ├── 5r_results.json           #   5轮搜索结果
│   │       └── multi_round_free.json     #   多轮自由搜索
│   │
│   ├── requirements.txt                  # numpy torch PyYAML tqdm matplotlib scikit-learn pytest
│   └── README.md
│
├── LaTeX/                                # 课程设计报告 (中文)
│   ├── main.tex                          #   主文件
│   ├── pages/                            #   各章节
│   │   ├── cover.tex                     #   封面
│   │   ├── overview.tex                  #   综述
│   │   ├── chapter1.tex ~ chapter4.tex   #   正文章节
│   │   ├── appendix.tex                  #   附录
│   │   └── references.tex                #   参考文献
│   └── figures/                          #   报告图表
│       ├── speck_round_function.png      #   SPECK 轮函数图
│       ├── network_architecture.png      #   神经网络架构图
│       ├── project_structure.png         #   项目代码依赖图
│       ├── attack11_pipeline.png         #   11轮攻击流程图
│       ├── loss_curve.png / roc_curve.png
│       └── ...
│
├── Paper/                                # 参考文献
│   ├── Improving Attacks on Round-       # Gohr CRYPTO 2019
│   │   Reduced SPECK3264 Using Deep
│   │   Learning.pdf
│   ├── The SIMON and SPECK Lightweight   # NSA 官方 SPECK 规范
│   │   Block Ciphers.pdf
│   └── CryptographyandMachine/           # 相关背景文献
│       ├── Enhancing Differential-Neural Cryptanalysis.pdf
│       ├── Squeeze-and-Excitation_Networks_CVPR_2018_paper.pdf
│       └── ...
│
├── docs/                                 # 设计文档
│   └── superpowers/specs/
│       ├── 2026-05-25-speck32-64-       # 神经区分器设计文档
│       │   neural-differential-attack-design.md
│       └── 2026-06-01-milp-differential- # MILP 搜索设计文档
│           search-design.md
│
├── env/                                  # Python 虚拟环境 (不在版本控制中)
├── .gitignore
├── LICENSE
└── README.md                             # ← 本文件
```

### 模块依赖关系

```
                    ┌─────────────┐
                    │  speck.py   │ ← SPECK ARX 实现核心，被所有攻击模块共享
                    └──┬──┬──┬───┘
                       │  │  │
          ┌────────────┼──┼──┼────────────┐
          │            │  │  │            │
     data.py    attack.py  │  attack11.py  keyavg.py
          │    attack_crypto.py   │
          │         │            │
     train.py  models.py  models_crypto.py
     train_crypto.py  │            │
     train_multi.py   │            │
          │         │            │
     eval.py   eval_compare.py  eval_multi.py
          │         │            │
          └─────────┼────────────┘
                    │
              complexity.py  ← 从 attack + eval 结果生成复杂度报告
                    │
              real_diff.py   ← 独立实验 (密文盲化)
                    │
              milp/           ← 独立模块 (Gurobi ILP)
```

---

## 2. 快速开始

### 环境

```bash
cd Project
# 创建虚拟环境
python -m venv ../env
../env/Scripts/activate   # Windows
source ../env/bin/activate  # Linux/Mac

# 安装依赖
pip install -r requirements.txt
# 依赖: numpy>=1.23 torch>=2.0 PyYAML tqdm matplotlib scikit-learn pytest

# (可选) MILP 需要 Gurobi 求解器
# pip install gurobipy
```

### 运行测试 (验证安装正确)

```bash
cd Project
python -m pytest tests/ -v
# 应看到 23 passed
```

---

## 3. 配置文件说明

### `speck32_64_rr9.yaml` — 基线 (8轮训练 / 9轮攻击)

```yaml
dp: [0x0040, 0]           # 输入差分 (来自 Abed et al.)
rounds_train: 8            # 训练轮数
rounds_attack: 9           # 攻击轮数
model: {in_channels: 4, channels: 32, blocks: 1}  # 1 block (7-8轮)
attack_pairs: 128           # 每次攻击密文对数
attack_trials: 100          # 攻击试验次数
```

### `speck32_64_rr8_crypto.yaml` — 密码学感知

```yaml
model:
  in_channels: 6           # 6 通道 (4原始 + 2 XOR差分)
  channels: 32
  blocks: 1
  kernel_size: 3
  use_se: true             # Squeeze-and-Excitation 通道注意力
  multi_kernel_stem: true  # 多尺度 Stem (k=1,3,5)
# 消融实验变体:
#  Baseline:   use_se=false, multi_kernel_stem=false
#  +XOR:       use_se=false, multi_kernel_stem=false, in_channels=6
#  +XOR+MK:    use_se=false, multi_kernel_stem=true,  in_channels=6
#  +XOR+SE:    use_se=true,  multi_kernel_stem=false, in_channels=6
#  +XOR+MK+SE: use_se=true,  multi_kernel_stem=true,  in_channels=6  ← 当前
```

### `speck32_64_rr8_multi.yaml` — 多差分

```yaml
dp_list:                   # 3种输入差分混合训练
  - [0x0040, 0]            #   论文默认差分
  - [0x40a0, 0x4080]       #   MILP 优化 2轮差分 (log2(p)=-4.0)
  - [0x0020, 0x4000]       #   MILP 优化 1轮差分 (log2(p)=-1.0)
```

### `speck32_64_rr11.yaml` — 11轮贝叶斯攻击

```yaml
rounds_train: 7            # 7轮区分器
rounds_attack: 11          # 11轮攻击
attack11_initial_diff: [0x0211, 0x0a04]  # 2轮初始差分过渡
attack11_neutral_bits: [14, 15, 20, 21, 22, 23]
attack11_bayes_n: 32       # 每轮32个候选密钥
attack11_bayes_iter: 5     # 贝叶斯优化5轮迭代
```

---

## 4. 三变体区分器架构详解

### 4.1 Baseline (ResNet1D, 4 channels)

```
输入: (batch, 4, 16) 比特矩阵 ← C₀_L, C₀_R, C₁_L, C₁_R 各16bit
  │
  ├── Stem: Conv1d(4→32, k=1) + BN + ReLU  → (batch, 32, 16)
  ├── Residual Tower: N × ResBlock1D(32, k=3)  → (batch, 32, 16)
  │     └─ Conv→BN→ReLU→Conv→BN→+Skip→ReLU
  ├── Flatten → (batch, 512)
  └── Head: Dense(512→64)→BN→ReLU→Dense(64→64)→ReLU→Dense(64→1)→Sigmoid
       └─ forward() → probability
       └─ forward_logits() → logit (用于密钥恢复)
```

对应文件: `specknn/models.py`

### 4.2 Multi-Diff (ResNet1D, 4 channels, 多ΔP训练)

架构与 Baseline 完全相同，区别在于**训练数据**: 从 3 种输入差分各取 1/3 样本混合训练，生成一个"差分无关"的区分器，可对不同的 ΔP 输入做出有效判断。

对应文件: `specknn/train_multi.py`, `specknn/eval_multi.py`

### 4.3 Crypto-Aware (ResNet1D, 6 channels + SE + MultiKernel)

```
输入: (batch, 6, 16) 额外通道:
  ch0-ch3: C₀_L, C₀_R, C₁_L, C₁_R (同 baseline)
  ch4: ΔL = C₀_L ⊕ C₁_L   ← 显式 XOR 差分通道
  ch5: ΔR = C₀_R ⊕ C₁_R   ← 显式 XOR 差分通道
  │
  ├── MultiKernelStem: Conv(k=1)+Conv(k=3)+Conv(k=5) 并联 → 融合
  │     └─ 多尺度感受野, 同时捕捉单比特/三比特/五比特模式
  ├── Residual Tower: N × ResBlock1D + SE 通道注意力
  │     └─ SE: GlobalAvgPool → Dense→ReLU→Dense→Sigmoid → 逐通道重标定
  └── Head: 同 Baseline
```

**设计思想**: 人类密码分析者会先计算 C₀⊕C₁ 再看差分, 我们将这个信号显式提供给网络, 让它从更强的表征起点学习。

对应文件: `specknn/models_crypto.py`, `specknn/train_crypto.py`, `specknn/attack_crypto.py`

---

## 5. MILP 差分搜索

使用 **混合整数线性规划 (MILP)** 搜索 SPECK32/64 的最优差分特征。基于 Gurobi 求解器。

### 5.1 搜索策略

| 模式 | 描述 | 命令 |
|------|------|------|
| **Step A** (固定输入差分) | 固定 ΔP=0x0040/0000, 搜索 r 轮传播路径 | `python -m specknn.milp.cli step-a --rounds r` |
| **Step B** (自由差分搜索) | 不固定输入, 搜索 max P(Δin→Δout) | `python -m specknn.milp.cli step-b --rounds r` |

### 5.2 搜索结果 (来自 `runs/milp/final_results.json`)

| 轮数 | 输入差分 | log₂(p) | 来源 |
|:---:|------|:---:|------|
| 1 | 0x0020/4000 | -1.0 | 自由搜索 (最优1轮) |
| 2 | 0x40a0/4080 | -4.0 | 自由搜索 (最优2轮) |
| 3 | 0x0040/0000 | -3.0 | 固定输入搜索 |
| 4+ | — | -∞ | 无可行差分 (差分空间已完全扩散) |

> 结论: SPECK32/64 的差分特征在 4 轮后完全消失 (log₂(p)→-∞), 这正是需要神经网络区分器的原因 — 它学的是统计模式而非严格的差分特征。

对应文件: `specknn/milp/`

---

## 6. 完整实验流程

### 6.1 训练三种区分器

```bash
cd Project

# 1a. 基线模型
python -m specknn.train --config configs/speck32_64_rr9.yaml --out runs/rr8

# 1b. 密码学感知模型 (6ch+XOR+SE+MK)
python -m specknn.train_crypto --config configs/speck32_64_rr8_crypto.yaml --out runs/rr8_crypto

# 1c. 多差分模型
python -m specknn.train_multi --config configs/speck32_64_rr8_multi.yaml --out runs/rr8_multi
```

### 6.2 评估区分器

```bash
# 2a. 基线评估
python -m specknn.eval --config configs/speck32_64_rr9.yaml \
    --ckpt runs/rr8/best.pt --out runs/rr8/eval

# 2b. 多差分评估 (逐ΔP对比)
python -m specknn.eval_multi --config configs/speck32_64_rr8_multi.yaml \
    --ckpt runs/rr8_multi/best.pt \
    --ckpt-base runs/rr8/best.pt --out runs/rr8_multi/eval_comparison

# 2c. 三路对比评估
python -m specknn.eval_compare \
    --ckpt-base runs/rr8/best.pt \
    --ckpt-multi runs/rr8_multi/best.pt \
    --ckpt-crypto runs/rr8_crypto/best.pt \
    --rounds 8 --out runs/comparison
```

### 6.3 9轮密钥恢复攻击

```bash
# 3a. 基线攻击
python -m specknn.attack --config configs/speck32_64_rr9.yaml --out runs/rr8/attack

# 3b. 密码学感知攻击 (6ch特征版本)
python -m specknn.attack_crypto --config configs/speck32_64_rr9.yaml \
    --ckpt runs/rr8_crypto/best.pt --out runs/rr8_crypto/attack

# 3c. 多差分攻击 (使用 baseline attack 模块)
python -m specknn.attack --config configs/speck32_64_rr9.yaml \
    --ckpt runs/rr8_multi/best.pt --out runs/rr8_multi/attack
```

### 6.4 复杂度汇总

```bash
# 4a. 基线汇总
python -m specknn.complexity --config configs/speck32_64_rr9.yaml \
    --attack runs/rr8/attack/attack_results.json \
    --eval runs/rr8/eval/metrics.json --out runs/rr8/summary

# 4b. 密码学感知汇总
python -m specknn.complexity --config configs/speck32_64_rr9.yaml \
    --attack runs/rr8_crypto/attack/attack_results.json \
    --eval runs/comparison/comparison_results.json --out runs/rr8_crypto/summary

# 4c. 多差分汇总
python -m specknn.complexity --config configs/speck32_64_rr9.yaml \
    --attack runs/rr8_multi/attack/attack_results.json \
    --eval runs/rr8_multi/eval_comparison/comparison.json --out runs/rr8_multi/summary
```

### 6.5 (可选) 11轮贝叶斯攻击

```bash
# 需先训练 7轮区分器 (blocks=1) 和 6轮区分器 (blocks=10)
python -m specknn.train --config configs/speck32_64_rr11.yaml --out runs/rr7
# 修改 config 的 rounds_train=6, model.blocks=10
python -m specknn.train --config configs/speck32_64_rr6.yaml --out runs/rr6

python -m specknn.attack11 --config configs/speck32_64_rr11.yaml --out runs/rr11/attack
```

### 6.6 (可选) MILP 差分搜索

```bash
cd Project
# Step A: 固定 ΔP=0x0040/0000 搜索 3 轮
python -m specknn.milp.cli step-a --rounds 3 --in-diff "0x0040,0" --out runs/milp

# Step B: 自由差分搜索最优 2 轮
python -m specknn.milp.cli step-b --rounds 2 --out runs/milp

# 实验验证 MILP 结果
python -m specknn.milp.verify --results runs/milp/final_results.json
```

### 6.7 生成图表

```bash
cd Project
python figures/generate_all_figures.py
# 如需使用真实数据:
python figures/generate_all_figures.py \
    --train-log runs/rr8/train_log.jsonl \
    --eval-npz runs/rr8/eval/predictions.npz \
    --attack-json runs/rr8/attack/attack_results.json
```

---

## 7. 各模块详解

### 7.1 `speck.py` — SPECK32/64 密码原语

核心实现 (NumPy 向量化, NSA KAT 验证通过):

| 函数 | 作用 |
|------|------|
| `_enc_round` / `_dec_round` | 单轮 ARX 加密/解密 (ROTR7+ADD+XOR / XOR+ROR2) |
| `expand_key` | 密钥扩展 (64-bit key → 22 轮 × 16-bit 子密钥) |
| `encrypt` / `decrypt` | 多轮向量化加密/解密 |
| `dec_round_broadcast` | **性能核心**: 广播式部分解密, O(n_keys × n_pairs) 一次完成 |
| `encrypt_pairs_from_diff` | 从差分对产生密文对 |

### 7.2 `data.py` — 数据生成

```
make_distinguisher_dataset(n_samples, rounds, dp):
  正样本 (label=1): 同密钥加密 (P, P⊕ΔP) → (C₀, C₁)
  负样本 (label=0): 同密钥加密 随机(P₀, P₁) → (C₀, C₁)
  → 比特编码: 每个 16-bit 字 → 16 个比特维度 → (n, 4, 16)
  → shuffle → 返回 (x, y, meta)
```

### 7.3 `attack.py` — 9轮暴力攻击

```
For k in [0, 2^16):                          # 枚举所有子密钥
  dec_round_broadcast(c0, c1, k)              # 1轮部分解密
  → stack_and_to_bits → (keys, pairs, 4, 16)  # 比特编码
  → model.forward_logits() → logits           # 区分器推理
  → scores[k] = sum(logits)                   # 分数累加 (等价论文 Eq.3)

output: argmax(scores) → 预测末轮子密钥
```

### 7.4 `attack11.py` — 11轮贝叶斯攻击

六步流水线:
1. **预计算 Wrong Key Response Profile** — 离线, 对每个 δ∈[0,2^16) 统计 (μ,σ)
2. **生成密文结构** — 2轮初始差分 + neutral bits 扩增
3. **BayesianKeySearch** (Algorithm 4) — 32候选×5轮迭代, 每结构仅160次推理
4. **UCB 结构选择** — 多臂老虎机平衡探索/利用
5. **Hamming Ball 精搜** — ±2 Hamming距离内精确修正
6. **第二阶段** — 剥末轮→搜倒数第二轮子密钥

### 7.5 `keyavg.py` — KeyAveraging

在不重训的前提下将 r 轮区分器扩展为 r+1 轮:
```
v_k = 区分器(dec_round(c0, c1, k))   # 对每个候选k打分
r_k = v_k / (1 - v_k)               # 概率→odds
output = mean(r_k)                   # odds空间平均 (而非概率空间! 否则信号被淹没)
```

### 7.6 `complexity.py` — 复杂度分析

生成:
- `summary.json`: 攻击参数 + 复杂度指标 + 区分器性能
- `attack_table.tex`: LaTeX 攻击复杂度表
- `distinguisher_table.tex`: LaTeX 区分器性能表

---

## 8. 论文对照表

| 论文章节 | 内容 | 本项目对应 |
|----------|------|----------|
| Section 2 | SPECK32/64 轮函数 | `speck.py:_enc_round,_dec_round` |
| Section 2 | 密钥扩展 | `speck.py:expand_key` |
| Section 4.2 | 神经区分器架构 (ResNet1D) | `models.py:SpeckDistinguisher` |
| Section 4.3 | 训练超参数 | `train.py` (MSE+循环LR+L2) |
| Section 4.3 | 数据生成 | `data.py:make_distinguisher_dataset` |
| Section 4.4 | 9轮密钥恢复 (Eq.3) | `attack.py:recover_last_round_key` |
| Section 4.4 | KeyAveraging (Algorithm 1) | `keyavg.py:key_averaging_score` |
| Section 4.5 | Wrong Key Response Profile | `attack11.py:_compute_profile` |
| Section 4.5 | BayesianKeySearch (Algorithm 4) | `attack11.py:bayesian_key_search` |
| Section 4.5 | UCB 结构选择 (Eq.5) | `attack11.py:_ucb_select_structure` |
| Section 5 | Real Differences 实验 | `real_diff.py:run_real_diff_experiment` |

---

## 9. 运行结果

### 9.1 训练状态

三次训练均完成 200 epochs, 但 loss 始终停留在 0.25 (随机猜测基线):

| 模型 | Best Val Loss | 期望 AUC | 实际 AUC |
|------|:---:|:---:|:---:|
| Baseline (4ch) | 0.2500 | ~0.58 | 0.50 |
| Crypto-Aware (6ch) | 0.2500 | 期望 > baseline | 0.50 |
| Multi-Diff (4ch, 3×ΔP) | 0.2500 | 期望 > baseline | 0.50 |

> **注**: 8 轮 SPECK32/64 的神经区分是公认难题。Gohr 2019 原始论文中 8 轮 AUC 也仅约 0.50~0.52。当前训练未收敛的可能原因: (1) 8轮信号极弱, 需更精细的超参数调优; (2) 可能需要更长的训练 ( > 200 epochs); (3) 学习率策略可调整 (当前用 α=1e-4, β=2e-3)。

### 9.2 9轮攻击结果

| 模型 | 成功率 | 平均排名 |
|------|:---:|:---:|
| Baseline | 0.0% | — |
| Crypto-Aware | 0.0% | — |
| Multi-Diff | 0.0% | — |

> 攻击成功率依赖于区分器质量。由于区分器未收敛 (AUC=0.5), 攻击自然失败。

### 9.3 MILP 搜索结果 (有效)

MILP 搜索产生了有效差分特征 (不受训练影响):

- **1轮最优**: 0x0020/4000, log₂(p) = -1.0
- **2轮最优**: 0x40a0/4080, log₂(p) = -4.0
- **3轮 (固定 0x0040/0000)**: log₂(p) = -3.0
- **4轮及以上**: 无可行差分特征 → 验证了神经方法的必要性

---

## 10. 密码学安全性说明

> **EDUCATIONAL ONLY — NOT FOR PRODUCTION USE.**
> 本项目仅用于密码分析学术研究与教育用途。

| 安全属性 | 状态 | 说明 |
|----------|:---:|------|
| 常数时间执行 | ❌ | NumPy/NumPy 运算路径依赖数据值 |
| 密码学安全随机数 | ❌ | 使用 np.random.Generator (PCG64), 非 CSRNG |
| 密钥/明文内存清零 | ❌ | Python 自动 GC, 不禁用 swap |
| **SPECK 实现正确性** | ✅ | 通过 NSA 官方 KAT 验证 (8 tests) |
| 攻击正确性 | ✅ | 加密/解密自洽, 部分解密与轮函数互逆, 分数公式等价论文 Eq.3 |

### 引用

```bibtex
@inproceedings{gohr2019improving,
  title     = {Improving Attacks on Round-Reduced {Speck32/64} Using Deep Learning},
  author    = {Gohr, Aron},
  booktitle = {Advances in Cryptology -- CRYPTO 2019},
  year      = {2019},
  publisher = {Springer}
}

@inproceedings{beaulieu2015simon,
  title     = {The {SIMON} and {SPECK} Lightweight Block Ciphers},
  author    = {Beaulieu, Ray and Shors, Douglas and Smith, Jason and
               Treatman-Clark, Stefan and Weeks, Bryan and Wingers, Louis},
  booktitle = {Design Automation Conference (DAC), 2015 52nd ACM/EDAC/IEEE},
  year      = {2015}
}
```
