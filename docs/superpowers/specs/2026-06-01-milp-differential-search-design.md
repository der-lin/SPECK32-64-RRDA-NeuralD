# MILP 自动化差分搜索 for SPECK32/64 — 设计文档

**Goal:** 为 SPECK32/64 实现 MILP 自动化差分特征搜索，输出不同轮数下的最优差分路径及概率

**Approach:** 两步法——Step A 用截断差分模型快速搜索多轮（目标：最小活跃加法器），Step B 对 Top-K 路径用 XOR 差分分布表做精确概率优化

**Solver:** python-mip (CBC)

## 模块结构

```
Project/specknn/milp/
├── __init__.py              # 模块入口
├── speck_model.py           # SPECK 轮函数 MILP 建模（组装约束）
├── arx_constraints.py       # ARX 三运算的线性不等式（XOR/旋转/模加法）
├── ddt.py                   # XOR 差分分布表（模 2^16 加法）预计算
├── search_step_a.py         # Step A：最小化活跃加法器（截断差分）
├── search_step_b.py         # Step B：精确概率目标（Top-K 精修 + DDT 加权）
├── verify.py                # 实验验证：实际加密统计 vs MILP 预测概率
└── cli.py                   # CLI 入口
```

## 技术要点

### XOR 差分约束
标准 MILP 线性化：辅助变量 d ∈ {0,1}，约束 a+b+c ≥ 2d, d ≥ a, d ≥ b, d ≥ c

### 循环移位
仅变量索引重排，无额外约束

### 模加法（决定性约束）
使用 1-bit 全加器差分枚举 + 不等式。对每个比特位 i：
- 枚举 (Δa, Δb, Δc_in, Δc_out) ∈ {0,1}^4 的有效转移
- 预计算凸包不等式，生成 MILP 约束

### Step A 目标
min Σ g_j（每轮加法的活跃标志变量）

### Step B 目标
用 DDT 查表得精确 XOR 差分概率，max Σ log2(p_i)

### 验证
对 MILP 找到的差分路径，用实际 SPECK 加密统计验证概率
