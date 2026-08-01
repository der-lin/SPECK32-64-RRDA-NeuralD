---
tags:
  - paper
  - cryptography
  - neural-distinguisher
  - differential-cryptanalysis
  - SPECK32-64
  - Gohr-CRYPTO-2019
created: 2026-06-06
source: "Improving Attacks on Round-Reduced Speck32/64 Using Deep Learning"
aliases:
  - Gohr 2019
  - 神经区分器奠基论文
---

# Gohr 2019: Improving Attacks on Round-Reduced Speck32/64 Using Deep Learning

> **Aron Gohr, CRYPTO 2019**
> 论文文件: `Paper/Improving Attacks on Round-Reduced SPECK3264 Using Deep Learning.pdf`

---

## 为什么这篇论文是项目的基石

Gohr 2019 是第一篇将**深度神经网络**作为差分密码分析的**区分信号来源**的论文。它提出了一个完整的、端到端的攻击框架：训练神经网络区分密文对是否来自特定输入差分传播，然后将该区分器嵌入经典密钥恢复流程。

论文的核心贡献不是"用了神经网络"本身，而是证明了神经网络可以捕获**传统差分特征无法捕获的统计残差**——当确定性差分特征在 4+ 轮消失后，神经网络仍能从密文对的联合分布中提取可区分的信号。

---

## §3. High-Level View of the Attack — 全局攻击流水线

### 学到的核心知识

**攻击的嵌入结构**：神经区分器不是独立的密码分析工具，而是被嵌入到经典差分攻击框架中的**可微分统计模块**。整个攻击遵循三层架构：

```
┌──────────────────────────────────────────────┐
│              经典差分攻击框架                 │
│                                              │
│  1. 选择输入差分 ΔP                           │
│  2. 收集密文对 (C₀, C₁)                       │
│  3. 枚举候选末轮子密钥 k                       │
│  4. 部分解密: C → D_k                          │
│  5. 统计打分: score(k) = Σ signal(D_k)        │  ← 这一步的 signal
│  6. argmax → 恢复密钥                          │     被神经网络替代
└──────────────────────────────────────────────┘
```

**传统 vs 神经的本质差异**：

| | 传统差分分析 | 神经区分器方法 |
|---|---|---|
| 信号来源 | 人工设计的差分特征 (显式) | 神经网络学习的隐式特征 |
| 打分函数 | 匹配预期输出差分 → +1 | model.forward_logits(密文对) |
| 对差分簇效应 | 无法建模 (单条路径) | 隐式聚合 (网络自动学习多路径统计) |

### 对本项目的启示

这一架构决定了整个项目的代码结构：
- `speck.py`: 密码原语 + 部分解密 (`dec_round_broadcast`)
- `models.py`: 神经区分器 (产生 signal)
- `attack.py`: 密钥恢复循环 (枚举 2^16 密钥 + signal 累加)

三者必须严格解耦，因为区分器是可替换的——这是"三种变体对比"实验设计的理论基础。

---

## §4.1. Key Averaging (Algorithm 1) — **全文最关键**

### 学到的核心知识

**Gohr 没有直接训练 8 轮区分器。** 他训练的是 7 轮区分器 (AUC ≈ 0.60)，然后用 KeyAveraging 将其扩展为等效 8 轮。

**KeyAveraging 的数学机制**：

```
输入: r-round 模型 M, (r+1)-round 密文对 (C₀, C₁)

For k in [0, 2^16):                          # 枚举末轮子密钥
    D₀, D₁ = dec_round(C₀, C₁, k)            # 剥 1 轮 → r-round 状态
    v_k = M(D₀, D₁)                          # 模型打分 (概率)
    r_k = v_k / (1 - v_k)                    # 概率 → odds 空间

output = mean(r_k)                            # odds 空间平均
score = output / (1 + output)                 # odds → 概率
```

**为什么要在 odds 空间 (而非概率空间) 上平均？**

这是 KeyAveraging 最精妙的设计决策：

| 平均空间 | 问题 |
|----------|------|
| 概率空间 | 概率被压缩在 [0,1]，低置信度的噪声 (∼0.5) 和正确密钥信号 (∼0.55) 在平均后被均匀化——信号丢失 |
| odds 空间 | odds = p/(1-p) 在 p>0.5 时单调放大。正确密钥的单次"弱信号" (odds=1.2) 在 65536 次平均后存活，错误密钥的噪声 (odds≈1.0) 在平均后收敛到 1.0 |

**密码学直觉**：KeyAveraging 本质上是对"错误密钥随机化"假设的统计利用——正确子密钥剥 1 轮后保留差分特征（模型给出高 odds），错误子密钥剥 1 轮后产生随机化状态（模型给出 odds≈1.0）。在 odds 空间上对全空间求平均，正确密钥的强信号突出，错误密钥的弱信号被均匀化。

### 对本项目的启示

这是 **A8 (11轮攻击) 的修复关键**：

- 11 轮攻击的 Profile 预计算中，Stage 1 需要 7 轮模型评估 8 轮状态 → 1 轮深度缺口
- KeyAveraging 精确桥接此缺口：$r \to r+1$ 轮
- **数学保证**：扩展效果完全由 r 轮区分器的 AUC 决定 (我们 7 轮 AUC=0.6551 > Gohr 的 0.60)
- **瓶颈**：每次评估需 $2^{16}$ 次额外推理，Profile 预计算量大

> [!important] 关键教训
> 项目的初始失败 (直接训练 8 轮区分器) 是因为忽略了这个细节。Gohr 论文的 9 轮攻击实际路径是:
> 7 轮区分器 → KeyAveraging → 等效 8 轮 → 剥 1 轮 → 9 轮攻击
> 而不是: 8 轮区分器 → 剥 1 轮 → 9 轮攻击

---

## §4.2. Network Architecture — 残差网络架构

### 学到的核心知识

**输入编码**: 密文对 $(C_0, C_1)$ 的 4 个 16-bit 字逐比特展开为 $(4, 16)$ 矩阵。不是字级输入，而是比特级——这让 Conv1d 的 kernel 可以在比特维度上做卷积，直接捕捉进位链传播效应。

**架构三模块**:

```
输入 (B, 4, 16)
  │
  ├── Stem: Conv1d(4→32, k=1) + BN + ReLU
  │     └─ k=1 保证逐比特独立处理 (不预设跨比特交互)
  │
  ├── Residual Tower: N × ResBlock1D(32, k=3)
  │     └─ Conv→BN→ReLU→Conv→BN→+Skip→ReLU
  │     └─ k=3 建模 3 比特邻域交互 (对应进位链窗口)
  │
  └── Head: Flatten(512) → 64 → 64 → 1 → Sigmoid
        └─ 两个 forward: forward() → 概率, forward_logits() → logit
```

**深度规则 (反直觉)**:

| 训练轮数 | 残差块数 N | 原因 |
|:---:|:---:|------|
| 5-6 轮 | **10 blocks** | 差分信号强 → 大模型捕捉精细特征 |
| 7-8 轮 | **1 block** | 差分信号极弱 → 大模型记忆噪声而非信号 |

> [!warning] 核心洞察
> **加密轮数越深，网络需要越浅。** 深层加密后真/伪密文对的统计差异极其微弱，过多参数会拟合有限样本中的随机波动（过拟合噪声）。1 个残差块 ≈ 极端结构正则化，强制网络只学习最全局、最稳健的差分特征。

### 对本项目的启示

本项目的三种变体 (Baseline, Multi-Diff, Crypto-Aware) 均遵循此架构。Crypto-Aware 的 6 通道 + SE + MultiKernel Stem 是此架构的密码学增强，但本质仍是 ResNet1D。

---

## §4.3. Training — 训练策略

### 学到的核心知识

| 超参数 | 值 | 密码学理由 |
|--------|-----|-----------|
| 训练集 | $10^7$ 样本 | 差分信号极弱，需海量数据学习微观统计模式 |
| Batch size | 5000 | 大批量稳定梯度估计方差 |
| Epochs | 200 | Cyclic LR 周期 $n=9$，共 20 个完整周期 |
| 损失函数 | **MSE** (非交叉熵) | 交叉熵在 $\hat{y}\to 0$ 或 $\hat{y}\to 1$ 时梯度仍存在，迫使输出极端化。但在密钥恢复中，正确子密钥可能仅对应 $\hat{y}=0.53$——MSE 允许这种"不极端但有序"的中间概率，改善下游密钥恢复的排名质量 |
| 优化器 | Adam + Cyclic LR | $\alpha=10^{-4}$, $\beta=2\times 10^{-3}$, 周期 $2n=10$ epochs |
| L2 正则化 | $10^{-5}$ | 轻微权重约束 |

**MSE vs 交叉熵的深层分析**：

$$L_{MSE} = (y - \hat{y})^2, \quad \frac{\partial L}{\partial z} = 2(\hat{y}-y) \cdot \hat{y} \cdot (1-\hat{y})$$

当 $\hat{y} \approx 0.5$ 时（信号微弱时），$\hat{y}(1-\hat{y}) = 0.25$（最大梯度），MSE 的梯度不会因输出接近 0.5 而消失。MSE 的问题是：对于 8 轮，信号本身就不存在，梯度方向近乎随机——"信号淹没在梯度噪声中"。

### 对本项目的启示

本项目的 5/6/7 轮训练严格遵循此超参数集合并成功（甚至超越了 Gohr 报告的 AUC）。8 轮在此配置下失败，说明问题不在超参数选择，而在 8 轮的数据中根本没有可学习的信号。

---

## §4.4. 9-Round Key Recovery — 前向 logit 求和

### 学到的核心知识

**Equation (3) — 密钥打分公式**:

$$S(k) = \sum_{i=1}^{N} \text{logit}_k^{(i)}$$

其中 $\text{logit}_k^{(i)} = \sigma^{-1}(v_{k,i}) = \log\frac{v_{k,i}}{1-v_{k,i}}$。

**正确性依赖于两个假设**：

1. **正确密钥假设**: $k = k^*$ → 部分解密精确逆转末轮 → 保留差分传播特征的 $r_{train}$ 轮密文 → 区分器输出 logit > 0
2. **错误密钥假设**: $k \neq k^*$ → 部分解密引入错误轮密钥 → 在统计上等价于随机扰动 → 区分器输出 logit ≈ 0

**N 的作用——不直观但至关重要**：

N 不是"精度参数"——它是**统计显著性缩放因子**。正确密钥的分数以 $N \cdot \mu_{correct}$ 线性增长，错误密钥的分数以 $\sqrt{N} \cdot \sigma$ 波动。因此：
$$N_{min} \propto \left(\frac{\sigma}{\mu_{correct} - \mu_{wrong}}\right)^2 \cdot \log(65536)$$

当 $\mu_{correct} = \mu_{wrong}$ (即 AUC=0.5) 时，$N_{min} \to \infty$——**任何数量的数据都无法补偿无区分能力的区分器**。

### 对本项目的启示

这是 A7 (8轮攻击, 84%成功) 的数学基础：7 轮区分器 AUC=0.6551，意味着 $\mu_{correct} > \mu_{wrong}$。通过增加 N (128→256 pairs)，我们放大了这个差异，使成功率从 56% 提升到 84%。

---

## §4.5. 11-Round Attack — 贝叶斯攻击 + Wrong Key Profile

### 学到的核心知识

**为什么需要贝叶斯优化**: 11 轮攻击需恢复 32 bits 子密钥 ($k_9, k_{10}$)，暴力搜索 $2^{32}$ 在计算上不可行。

**六步流水线**:

```
Step 1: 预计算 Wrong Key Response Profile (离线)
        μ[δ], σ[δ] for δ ∈ [0, 2^16)
        
Step 2: 生成密文结构
        2 轮初始差分特征 + Neural Bits 扩增 (64 对/结构)
        
Step 3: BayesianKeySearch (Algorithm 4)
        32 候选 × 5 轮迭代 = 160 次观测
        
Step 4: UCB 多结构调度 (Equation 5)
        多臂老虎机: 动态分配计算预算
        
Step 5: Hamming Ball 精搜
        最优密钥 ±2 Hamming 距离局部搜索
        
Step 6: Stage 2 — 剥离末轮，恢复倒数第二轮密钥
```

**Wrong Key Response Profile 的数学**:

$$\mu[\delta] = \mathbb{E}[ \text{logit}(D(R_k^{-1}(C; k_{true} \oplus \delta))) ]$$
$$\sigma^2[\delta] = \mathbb{V}[ \text{logit}(D(R_k^{-1}(C; k_{true} \oplus \delta))) ]$$

Profile 的核心性质:
- $\delta=0$ (正确密钥): $\mu[0]$ 是全局最大值
- $\delta>0$: $\mu[\delta]$ 随 Hamming 权重单调递减 (不完全严格)
- $\sigma^2[\delta]$: 方差越大的 $\delta$ 在 Bayesian 评分中权重越低

**BayesianKeySearch 的核心**: $\lambda_k$ 评分

$$\lambda_k = \sum_{i=1}^{n} \frac{(\bar{z}_{k_i} - \mu[k_i \oplus k])^2}{\sigma^2[k_i \oplus k]}$$

这是加权的负对数似然——小的 $\lambda_k$ 意味着已有观测数据支持"$k$ 是真密钥"的假设。BayesianKeySearch 利用此评分在 $2^{16}$ 空间中高效筛选候选区域。

### 对本项目的启示

这是 A8 失败的技术根因。11 轮攻击的两阶段各存在 1 轮深度缺口：
- Stage 1: 7 轮模型评估 8 轮状态
- Stage 2: 6 轮模型评估 7 轮状态

当模型评估超出训练深度的状态时，区分能力退化，$\mu[\delta]$ 对所有 $\delta$ 变得不可区分，$\lambda_k$ 评分退化为随机。

**两个修复方向**:
1. **训通 8 轮区分器** → 直接消除 Stage 1 缺口，但 Gohr 本人也仅达 AUC≈0.584
2. **KeyAveraging Profile** → 数学上严格修复 (见 §4.1)，但计算代价大

---

## §6. Why Neural Distinguishers Work

### 学到的核心知识

**最关键的洞察**：神经区分器学到的**不是差分比特模式本身**，而是**wrong-key response 分布**。

Gohr 通过 Real Differences 实验证明：当密文对的值被随机盲化后 (保持 XOR 差分不变)，区分器的准确率从 72% 降至 49% (随机水平)。这意味着：

> 区分器并不纯粹基于 XOR 差分，而是学习了**密文绝对值的分布模式**——这些模式在人造差分消失后仍能提供统计区分信号。

**这个洞察的密码学意义**：
- 神经网络捕捉的不是单条差分路径，而是**所有并行差分路径的聚合统计效应** (差分簇效应)
- 这解释了为什么神经区分器能工作于 4+ 轮 (传统特征已消失) 但仍限于 7-8 轮 (统计残差也最终消散)
- 8 轮是"统计残差也消失"的边界

### 对本项目的启示

我们的 Real Differences 实验 (6 轮区分器) 也复现了此现象: 原始对 72.13% → 盲化对 48.92%。这验证了 Gohr 的观察——区分器学的不是"纯差分"，而是更丰富 (也更脆弱) 的密文分布统计。

---

## 核心教训汇总

| # | 教训 | 来源 |
|---|------|------|
| 1 | Gohr 没有直接训 8 轮区分器——他用 7 轮 + KeyAveraging | §4.1 |
| 2 | KeyAveraging 必须在 **odds 空间** (非概率空间) 上平均 | §4.1 |
| 3 | 加密轮数越深，网络需要越浅 (1 block vs 10 blocks) | §4.2 |
| 4 | MSE 优于交叉熵，因为它允许不极端但有序的中间概率输出 | §4.3 |
| 5 | 8 轮区分器训练是"全文最困难部分"——Gohr 本人也仅达 AUC≈0.584 | §4.3 |
| 6 | 前向 logit 求和 (Eq.3) 等价于对数似然比累加 | §4.4 |
| 7 | $N_{min} \to \infty$ when AUC=0.5——零区分能力无法用数据补偿 | §4.4 |
| 8 | 11 轮贝叶斯攻击将复杂度从 $O(2^{32})$ 降至 $O(10^6)$ 次推理 | §4.5 |
| 9 | 神经区分器学的是密文分布统计，而非纯 XOR 差分 | §6 |

---

## 与项目代码的对照

| 论文 | 代码 | 状态 |
|------|------|:--:|
| Algorithm 1 (KeyAveraging) | `keyavg.py` | ✅ 已实现 |
| Section 4.2 (Architecture) | `models.py` / `models_crypto.py` | ✅ 已实现 |
| Section 4.3 (Training) | `train.py` / `train_crypto.py` / `train_multi.py` | ✅ 已实现 |
| Section 4.4 (9-Round Attack) | `attack.py` | ✅ 已实现 |
| Section 4.5 (11-Round Attack) | `attack11.py` | ✅ 已实现 (受限于深度缺口) |
| Section 5 (Real Differences) | `real_diff.py` | ✅ 已实现 |
| Equation 3 (Logit Sum) | `attack.py:recover_last_round_key()` | ✅ 已实现 |
| Profile computation | `attack11.py:compute_wrong_key_profile()` | ✅ 已实现 (配置已修复) |

---

## 相关笔记

- [[reason_solution]] — 8 轮训练失败分析与改进方案
- [[LaTeX 实验报告]] — 课程设计报告 (含完整实验数据)
- [[MILP 差分搜索]] — MILP 独立验证"确定性差分特征在 4+ 轮消失"
- [[SPECK32-64 规范]] — NSA 官方 SPECK 规范 + KAT 向量
