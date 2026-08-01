# SPECK32/64（缩减轮）差分-神经攻击：设计说明

## 目标

在仓库根目录下新增 `Project/`，实现并复现实验：

- 分组密码：SPECK32/64（分组 32bit，密钥 64bit，字长 16bit）
- 攻击对象：缩减 9 轮版本（Round-Reduced）
- 攻击方式：神经区分器辅助的差分密钥恢复（Differential-Neural Cryptanalysis）
- 输出：可复现代码、实验产物（日志/曲线/表格）、LaTeX 报告（可编译为 PDF）

## 关键设定

### 数据与标签

- 选定输入差分 ΔP（可配置）
- 正样本（label=1）：随机明文对 (P, P⊕ΔP)，使用随机密钥加密 r 轮得到密文对 (C, C')
- 负样本（label=0）：随机独立明文对 (P0, P1)，使用随机密钥加密 r 轮得到密文对
- 特征：将 (C, C') 拆为 4 个 16bit 字并二进制展开，形成 64 维 bit 向量（输入到 1D Conv/ResNet）

### 训练/攻击轮数关系

- 训练神经区分器：r_train = 8 轮
- 密钥恢复攻击目标：r_attack = 9 轮
- 攻击阶段对每个末轮子密钥候选 k 进行 1 轮部分解密，将密文对还原到 8 轮输出，再用区分器打分

## 攻击流程（概览）

1. 训练阶段
   - 生成 8 轮样本集 (X, y)
   - 训练神经区分器 D(X) 输出 logit/prob
   - 评估 AUC/ROC、Accuracy、TPR@FPR
2. 攻击阶段（9 轮）
   - 收集 N 个目标密文对（来源同样为输入差分 ΔP 的加密对）
   - 枚举末轮 16bit 子密钥候选 k∈{0..2^16-1}
   - 对每个 k 做 1 轮逆轮函数部分解密，得到 8 轮输出对
   - 将每个对输入区分器，累计分数 S(k)=Σ score_i(k)
   - 取 argmax_k S(k) 作为预测末轮子密钥；统计成功率

## 复杂度口径

- 数据复杂度：N（使用的密文对数量）以及生成 N 对所需的查询/加密次数
- 时间复杂度（主项）：2^16 × N × (C_partial_decrypt + C_nn_infer)
- 统计验证：不同 N 下的成功率曲线，反推达到目标成功率所需 N，并与理论分析对齐

## 代码结构（约定）

- `Project/specknn/speck.py`：SPECK32/64 实现（向量化）、轮密钥、部分解密
- `Project/specknn/data.py`：样本生成、二进制编码、数据保存/加载
- `Project/specknn/models.py`：ResNet1D 区分器
- `Project/specknn/train.py`：训练入口（读取 YAML 配置）
- `Project/specknn/eval.py`：评估、生成 ROC/曲线与指标 JSON
- `Project/specknn/attack.py`：9 轮密钥恢复实验与统计
- `Project/specknn/complexity.py`：复杂度汇总、表格导出
- `Project/report/`：LaTeX 报告与自动注入实验产物的脚本

## 报告输出（LaTeX）

报告按课程模板四个基本项组织：

1. 攻击目标介绍
2. 攻击原理介绍（差分 + 神经区分器 + 结合方式）
3. 攻击过程记录（配置、数据规模、训练过程、攻击打分与中间统计）
4. 攻击结果及分析（成功率、复杂度理论推导、实验统计验证）

