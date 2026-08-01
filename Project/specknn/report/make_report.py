from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Optional


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError("json must be an object")
    return obj


def _maybe_copy(src: Optional[str], dst_dir: Path) -> Optional[str]:
    if not src:
        return None
    p = Path(src)
    if not p.exists():
        return None
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / p.name
    shutil.copyfile(p, dst)
    return dst.name


def _render_tex(summary: Dict[str, Any], assets: Dict[str, Optional[str]]) -> str:
    dp = summary.get("dp", [64, 0])
    r_train = int(summary["rounds_train"])
    r_attack = int(summary["rounds_attack"])
    n_pairs = int(summary["attack_pairs"])
    success_rate = float(summary["success_rate"])

    has_roc = assets.get("roc_curve") is not None
    has_loss = assets.get("loss_curve") is not None

    roc_fig = ""
    if has_roc:
        roc_fig = r"""
\begin{figure}[ht]
\centering
\includegraphics[width=0.65\linewidth]{assets/%s}
\caption{神经区分器 ROC 曲线}
\end{figure}
""" % (
            assets["roc_curve"]
        )

    loss_fig = ""
    if has_loss:
        loss_fig = r"""
\begin{figure}[ht]
\centering
\includegraphics[width=0.65\linewidth]{assets/%s}
\caption{训练/验证损失曲线}
\end{figure}
""" % (
            assets["loss_curve"]
        )

    auc = None
    acc = None
    dm = summary.get("distinguisher_metrics")
    if isinstance(dm, dict):
        auc = dm.get("auc")
        acc = dm.get("accuracy")

    metrics_text = ""
    if auc is not None and acc is not None:
        metrics_text = f"区分器在评估集上的 AUC={float(auc):.4f}，Accuracy={float(acc):.4f}。"

    tex = r"""
\documentclass[UTF8,a4paper]{ctexart}
\usepackage{geometry}
\usepackage{amsmath}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{hyperref}
\geometry{left=2.2cm,right=2.2cm,top=2.2cm,bottom=2.2cm}

\title{基于神经区分器的 SPECK32/64 缩减轮差分攻击实验与复杂度分析}
\author{}
\date{}

\begin{document}
\maketitle

\section{攻击目标介绍}
本文研究对象为 SPECK32/64 分组密码（分组长度 32 bit，密钥长度 64 bit，字长 16 bit），目标为其缩减到 $r_{attack}=%d$ 轮版本的密钥恢复攻击。实验采用输入差分 $\Delta P=(0x%04X, 0x%04X)$，通过神经区分器辅助差分统计，实现对末轮 16-bit 子密钥的恢复，并给出攻击复杂度的理论推导与实验验证。

\section{攻击原理介绍}
\subsection{差分攻击基本思想}
差分攻击利用明文差分在迭代轮函数中传播的非随机性，通过收集一定数量的差分对并对密钥候选进行统计打分，最终使正确密钥在统计量上显著优于错误密钥。

\subsection{神经区分器}
神经区分器学习将密文对映射到“是否来自目标输入差分传播”的置信度。训练时构造二分类数据集：正样本由 $(P,P\oplus \Delta P)$ 加密得到，负样本由随机独立明文对加密得到。输入使用密文对的比特展开特征，输出为 logit/概率。

\subsection{差分-神经密钥恢复}
为攻击 $r_{attack}$ 轮，先训练 $r_{train}=%d$ 轮区分器。攻击阶段枚举末轮 16-bit 子密钥 $k$，对密文做 1 轮部分解密得到 $r_{train}$ 轮输出，再将其输入区分器，累计分数 $S(k)=\sum_i \mathrm{logit}_i(k)$。正确子密钥期望获得更高分数，从而可被排序选出。

\section{攻击过程记录}
\subsection{实验配置}
训练轮数 $r_{train}=%d$，攻击轮数 $r_{attack}=%d$，每次攻击使用密文对数 $N=%d$，重复试验得到成功率统计。

\subsection{训练与评估}
%s
%s
%s

\section{攻击结果及分析}
\subsection{攻击结果}
实验统计得到末轮子密钥恢复成功率为 %.4f。

\subsection{复杂度理论分析与实验验证}
本实验中枚举空间为 $2^{16}$。对每个候选子密钥均需对 $N$ 个密文对做一次部分解密并进行一次区分器推理，因此主项时间复杂度为
\[
T \approx 2^{16}\cdot N \cdot (C_{pd}+C_{nn}).
\]
其中 $C_{pd}$ 为 1 轮部分解密代价，$C_{nn}$ 为一次神经网络推理代价。实验中统计量与复杂度口径汇总见表。

\begin{table}[ht]
\centering
\input{attack_table.tex}
\caption{攻击与复杂度汇总}
\end{table}

\begin{table}[ht]
\centering
\input{distinguisher_table.tex}
\caption{区分器评估指标}
\end{table}

\section{参考文献}
可参考仓库 Paper 目录中的相关论文，例如关于神经区分器辅助缩减轮 SPECK32/64 的攻击研究。

\end{document}
""" % (
        r_attack,
        int(dp[0]) & 0xFFFF,
        int(dp[1]) & 0xFFFF,
        r_train,
        r_train,
        r_attack,
        n_pairs,
        metrics_text,
        loss_fig,
        roc_fig,
        success_rate,
    )
    return tex


def make_report(summary_path: Path, out_dir: Path, train_summary_path: Optional[Path]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(summary_path)
    summary = _load_json(summary_path)
    assets_dir = out_dir / "assets"

    roc = None
    dm = summary.get("distinguisher_metrics")
    if isinstance(dm, dict):
        p = dm.get("paths")
        if isinstance(p, dict):
            roc = p.get("roc_curve")

    loss = None
    if train_summary_path is not None and train_summary_path.exists():
        ts = _load_json(train_summary_path)
        p = ts.get("paths")
        if isinstance(p, dict):
            loss = p.get("loss_curve")

    assets = {
        "roc_curve": _maybe_copy(roc, assets_dir),
        "loss_curve": _maybe_copy(loss, assets_dir),
    }

    tex = _render_tex(summary=summary, assets=assets)
    (out_dir / "report.tex").write_text(tex, encoding="utf-8")

    src_dir = summary_path.parent
    for name in ["attack_table.tex", "distinguisher_table.tex"]:
        p = src_dir / name
        if p.exists():
            shutil.copyfile(p, out_dir / name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--train-summary", type=str, default="")
    args = ap.parse_args()

    make_report(
        summary_path=Path(args.summary),
        out_dir=Path(args.out),
        train_summary_path=Path(args.train_summary) if args.train_summary else None,
    )


if __name__ == "__main__":
    main()

