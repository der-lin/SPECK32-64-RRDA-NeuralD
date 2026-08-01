# LaTeX 实验报告

## 编译方法

```bash
# 需要安装 TeX Live 或 MiKTeX（支持 xelatex）
# 推荐使用 TeX Live 2024+

cd LaTeX
xelatex main.tex
xelatex main.tex  # 运行两次以生成正确的交叉引用
```

或者在 VS Code 中使用 LaTeX Workshop 插件，选择 `xelatex` 编译器。

## 目录结构

```
LaTeX/
├── main.tex           # 主文档入口
├── pages/
│   ├── cover.tex      # 封面（含评分表）
│   ├── overview.tex   # 课程报告概述 + 实验内容
│   ├── chapter1.tex   # 第一章：攻击目标介绍
│   ├── chapter2.tex   # 第二章：攻击原理介绍
│   ├── chapter3.tex   # 第三章：攻击过程记录
│   ├── chapter4.tex   # 第四章：攻击结果及分析
│   ├── references.tex # 参考文献
│   └── appendix.tex   # 实验评语（教师填写）
├── figures/           # 图片（由 Project/figures/ 脚本生成）
└── README.md
```

## 图片生成

图片生成脚本位于 `Project/figures/generate_all_figures.py`。

### 生成占位图片（无需运行实验）

```bash
python Project/figures/generate_all_figures.py
```

### 用真实实验数据更新图片

```bash
# 1. 先运行训练和评估
python -m specknn.train --config configs/speck32_64_rr9.yaml --out runs/rr8
python -m specknn.eval --config configs/speck32_64_rr9.yaml \
    --ckpt runs/rr8/best.pt --out runs/rr8/eval
python -m specknn.attack --config configs/speck32_64_rr9.yaml --out runs/rr8/attack

# 2. 用真实数据重新生成图片
python Project/figures/generate_all_figures.py \
    --train-log runs/rr8/train_log.jsonl \
    --eval-npz runs/rr8/eval/predictions.npz \
    --attack-json runs/rr8/attack/attack_results.json
```

## 需要的图片列表

| 图片 | 生成脚本 | 说明 |
|------|---------|------|
| `speck_round_function.png` | `generate_all_figures.py` | SPECK 轮函数加解密示意图 |
| `network_architecture.png` | `generate_all_figures.py` | ResNet1D 神经区分器架构 |
| `project_structure.png` | `generate_all_figures.py` | 项目代码结构与依赖 |
| `score_distribution.png` | `generate_all_figures.py` | 密钥得分分布（需实际数据） |
| `success_vs_pairs.png` | `generate_all_figures.py` | 成功率 vs. 密文对数（需实际数据） |
| `loss_curve.png` | `train.py` 自动生成 | 训练/验证损失曲线 |
| `roc_curve.png` | `eval.py` 自动生成 | ROC 曲线 |
| `attack11_pipeline.png` | `generate_all_figures.py` | 11 轮攻击贝叶斯优化管线 |
| `auc_comparison.png` | `generate_all_figures.py` | 不同轮数区分器 AUC 对比（需实际数据） |

## 填写个人信息

编辑 `pages/cover.tex` 中的以下内容：
- `学号`
- `姓名`
- `专业 (班)`

## 填写实验数据

搜索报告中的 `<运行>` 标记，将占位文本替换为实际实验得到的数值。
