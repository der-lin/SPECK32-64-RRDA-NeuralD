#!/usr/bin/env python3
"""Figure generation scripts for LaTeX experimental report.

Usage:
    python Project/figures/generate_all_figures.py

This script generates all report figures and saves them to LaTeX/figures/.
Run this AFTER training and evaluation to get real data-filled figures.
If training hasn't been run yet, placeholder figures are generated.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add Project to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "LaTeX" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Figure 1: SPECK32/64 Round Function Diagram
# ============================================================

def generate_speck_round_function():
    """Generate a diagram showing one round of SPECK32/64 encryption and decryption."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # --- Encryption ---
    ax1.set_title("SPECK32/64 Encryption Round", fontsize=14, fontweight="bold")
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 12)
    ax1.axis("off")

    # Left branch (x_i)
    box_xi = FancyBboxPatch((1, 8), 1.5, 1.2, boxstyle="round,pad=0.05",
                            facecolor="#a8d8ea", edgecolor="black", linewidth=1.5)
    ax1.add_patch(box_xi)
    ax1.text(1.75, 8.6, "$x_i$", ha="center", va="center", fontsize=12, fontweight="bold")

    # Right branch (y_i)
    box_yi = FancyBboxPatch((3, 8), 1.5, 1.2, boxstyle="round,pad=0.05",
                            facecolor="#ffd3b6", edgecolor="black", linewidth=1.5)
    ax1.add_patch(box_yi)
    ax1.text(3.75, 8.6, "$y_i$", ha="center", va="center", fontsize=12, fontweight="bold")

    # ROTR 7 on x_i
    ax1.annotate("", xy=(2.0, 7.0), xytext=(1.75, 7.8),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="gray"))
    ax1.text(2.5, 6.6, "$\\ggg 7$", ha="center", fontsize=10, color="gray")

    # ADD box
    box_add = FancyBboxPatch((0.5, 5), 2, 1, boxstyle="round,pad=0.05",
                             facecolor="#c3e6cb", edgecolor="black", linewidth=1.5)
    ax1.add_patch(box_add)
    ax1.text(1.5, 5.5, "$\\boxplus$", ha="center", va="center", fontsize=14, fontweight="bold")

    # Arrow from x_i to ADD
    ax1.annotate("", xy=(1.5, 6.0), xytext=(1.5, 7.0),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))

    # Arrow from y_i to ADD
    ax1.annotate("", xy=(1.5, 6.0), xytext=(3.5, 7.0),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))
    ax1.plot([3.5, 3.5, 1.5], [7.0, 6.5, 6.0], "k-", lw=1.5)

    # Key k_i
    box_ki = FancyBboxPatch((0.5, 3.2), 1.2, 0.8, boxstyle="round,pad=0.05",
                            facecolor="#f8e287", edgecolor="black", linewidth=1.5)
    ax1.add_patch(box_ki)
    ax1.text(1.1, 3.6, "$k_i$", ha="center", va="center", fontsize=12, fontweight="bold")

    # XOR after ADD
    box_xor1 = FancyBboxPatch((0.5, 1.5), 2, 1, boxstyle="round,pad=0.05",
                              facecolor="#f5c6cb", edgecolor="black", linewidth=1.5)
    ax1.add_patch(box_xor1)
    ax1.text(1.5, 2.0, "$\\oplus$", ha="center", va="center", fontsize=14, fontweight="bold")

    # Arrows to XOR
    ax1.annotate("", xy=(1.1, 2.5), xytext=(1.1, 4.0),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))
    ax1.annotate("", xy=(1.5, 2.5), xytext=(1.5, 5.0),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))

    # x_{i+1} output
    box_xnext = FancyBboxPatch((1, -0.2), 1.5, 1.2, boxstyle="round,pad=0.05",
                               facecolor="#a8d8ea", edgecolor="black", linewidth=1.5)
    ax1.add_patch(box_xnext)
    ax1.text(1.75, 0.4, "$x_{i+1}$", ha="center", va="center", fontsize=12, fontweight="bold")

    ax1.annotate("", xy=(1.75, 1.0), xytext=(1.5, 1.5),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))

    # ROTL 2 on y_i
    ax1.text(5.5, 8.3, "$\\lll 2$", ha="center", fontsize=10, color="gray")
    ax1.annotate("", xy=(5.5, 7.1), xytext=(4.5, 8.3),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="gray"))

    # XOR for y output
    box_xor2 = FancyBboxPatch((4.5, 5.2), 2, 1, boxstyle="round,pad=0.05",
                              facecolor="#f5c6cb", edgecolor="black", linewidth=1.5)
    ax1.add_patch(box_xor2)
    ax1.text(5.5, 5.7, "$\\oplus$", ha="center", va="center", fontsize=14, fontweight="bold")

    # Arrow from x_{i+1} to y XOR
    ax1.annotate("", xy=(3.5, 5.7), xytext=(2.2, 1.5),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="blue",
                                connectionstyle="arc3,rad=0.3"))

    # y_{i+1} output
    box_ynext = FancyBboxPatch((4, -0.2), 1.5, 1.2, boxstyle="round,pad=0.05",
                               facecolor="#ffd3b6", edgecolor="black", linewidth=1.5)
    ax1.add_patch(box_ynext)
    ax1.text(4.75, 0.4, "$y_{i+1}$", ha="center", va="center", fontsize=12, fontweight="bold")

    ax1.annotate("", xy=(4.75, 1.0), xytext=(5.5, 5.2),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))

    # Formula
    ax1.text(7.5, 9.5, "$x_{i+1} = ((x_i \\ggg 7) \\boxplus y_i) \\oplus k_i$",
             fontsize=11, fontfamily="monospace", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    ax1.text(7.5, 8.5, "$y_{i+1} = (y_i \\lll 2) \\oplus x_{i+1}$",
             fontsize=11, fontfamily="monospace", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    # --- Decryption ---
    ax2.set_title("SPECK32/64 Decryption Round", fontsize=14, fontweight="bold")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 12)
    ax2.axis("off")

    # x_{i+1}, y_{i+1}
    bx1 = FancyBboxPatch((1, 8), 1.5, 1.2, boxstyle="round,pad=0.05",
                         facecolor="#a8d8ea", edgecolor="black", linewidth=1.5)
    ax2.add_patch(bx1)
    ax2.text(1.75, 8.6, "$x_{i+1}$", ha="center", va="center", fontsize=12, fontweight="bold")

    by1 = FancyBboxPatch((3, 8), 1.5, 1.2, boxstyle="round,pad=0.05",
                         facecolor="#ffd3b6", edgecolor="black", linewidth=1.5)
    ax2.add_patch(by1)
    ax2.text(3.75, 8.6, "$y_{i+1}$", ha="center", va="center", fontsize=12, fontweight="bold")

    # Recover y_i: XOR → ROR 2
    bxor_y = FancyBboxPatch((3, 5.5), 2, 1, boxstyle="round,pad=0.05",
                            facecolor="#f5c6cb", edgecolor="black", linewidth=1.5)
    ax2.add_patch(bxor_y)
    ax2.text(4, 6.0, "$\\oplus$", ha="center", va="center", fontsize=14, fontweight="bold")

    ax2.annotate("", xy=(4, 6.5), xytext=(1.7, 7.8),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))
    ax2.plot([1.7, 1.7, 4], [7.8, 7.3, 6.5], "k-", lw=1.5)
    ax2.annotate("", xy=(4, 6.5), xytext=(3.7, 7.8),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))

    ax2.text(5.5, 5.7, "$\\ggg 2$", fontsize=10, color="gray")
    ax2.annotate("", xy=(5.5, 4.8), xytext=(5, 5.5),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="gray"))

    byi = FancyBboxPatch((4.5, 3.5), 2, 1, boxstyle="round,pad=0.05",
                         facecolor="#ffd3b6", edgecolor="black", linewidth=1.5)
    ax2.add_patch(byi)
    ax2.text(5.5, 4.0, "$y_i$", ha="center", va="center", fontsize=12, fontweight="bold")

    # Recover x_i: XOR k → SUB y_i → ROL 7
    bxor_k = FancyBboxPatch((0.5, 5.5), 2, 1, boxstyle="round,pad=0.05",
                            facecolor="#f5c6cb", edgecolor="black", linewidth=1.5)
    ax2.add_patch(bxor_k)
    ax2.text(1.5, 6.0, "$\\oplus$", ha="center", va="center", fontsize=14, fontweight="bold")

    bki = FancyBboxPatch((-0.2, 4.0), 1.2, 0.8, boxstyle="round,pad=0.05",
                         facecolor="#f8e287", edgecolor="black", linewidth=1.5)
    ax2.add_patch(bki)
    ax2.text(0.4, 4.4, "$k_i$", ha="center", va="center", fontsize=12, fontweight="bold")

    ax2.annotate("", xy=(1.1, 5.5), xytext=(0.4, 4.8),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))
    ax2.annotate("", xy=(1.5, 5.5), xytext=(1.7, 7.8),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))

    # SUB
    bsub = FancyBboxPatch((0.5, 3.5), 2, 1, boxstyle="round,pad=0.05",
                          facecolor="#c3e6cb", edgecolor="black", linewidth=1.5)
    ax2.add_patch(bsub)
    ax2.text(1.5, 4.0, "$\\boxminus$", ha="center", va="center", fontsize=14, fontweight="bold")

    ax2.annotate("", xy=(1.5, 4.5), xytext=(1.5, 5.5),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))
    ax2.annotate("", xy=(2.5, 4.0), xytext=(4.5, 4.0),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))

    # ROL 7
    ax2.text(2.5, 3.2, "$\\lll 7$", fontsize=10, color="gray")
    ax2.annotate("", xy=(1.5, 2.8), xytext=(1.5, 3.5),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="gray"))

    bxi = FancyBboxPatch((1, 1.5), 1.5, 1.2, boxstyle="round,pad=0.05",
                         facecolor="#a8d8ea", edgecolor="black", linewidth=1.5)
    ax2.add_patch(bxi)
    ax2.text(1.75, 2.1, "$x_i$", ha="center", va="center", fontsize=12, fontweight="bold")

    # Formulas for decryption
    ax2.text(7.5, 9.5, "$y_i = ((y_{i+1} \\oplus x_{i+1}) \\ggg 2)$",
             fontsize=11, fontfamily="monospace", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    ax2.text(7.5, 8.5, "$x_i = (((x_{i+1} \\oplus k_i) \\boxminus y_i) \\lll 7)$",
             fontsize=11, fontfamily="monospace", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "speck_round_function.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  - speck_round_function.png")


# ============================================================
# Figure 2: Neural Distinguisher Architecture
# ============================================================

def generate_network_architecture():
    """Generate a diagram showing the ResNet1D architecture for neural distinguisher."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 16)
    ax.axis("off")

    def draw_box(x, y, w, h, text, color, fontsize=9, bold=False):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                             facecolor=color, edgecolor="black", linewidth=1.5)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold" if bold else "normal")
        return box

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.8, color="black"))

    y = 14.5

    # Input
    draw_box(2.5, y, 5, 1.0, "Input: $(4 \\times 16)$ Bit Matrix\n$C_0^L, C_0^R, C_1^L, C_1^R$",
             "#e8f4f8", fontsize=10, bold=True)
    y -= 1.3

    # Stem
    draw_box(2.0, y, 6, 1.2, "Stem: Conv1d(4→32, k=1) + BN + ReLU\n32 filters, per-bit-slice processing",
             "#d4efdf", fontsize=10)
    draw_arrow(5, y + 1.2, 5, y + 0.1)
    y -= 1.5

    # Residual Tower
    draw_box(2.0, y, 6, 2.2,
             "Residual Tower: $N \\times$ ResBlock1D\n"
             "Conv1d(32→32, k=3) → BN → ReLU\n"
             "Conv1d(32→32, k=3) → BN → $\\oplus \\;\\text{skip}$ → ReLU\n"
             "$N=10$ (5–6r) / $N=1$ (7–8r)",
             "#f9e79f", fontsize=9)
    draw_arrow(5, y + 2.2, 5, y + 0.1)
    y -= 2.5

    # Flatten
    draw_box(3.0, y, 4, 0.8, "Flatten: $(32 \\times 16) \\to 512$", "#fadbd8", fontsize=10)
    draw_arrow(5, y + 0.8, 5, y + 0.1)
    y -= 1.0

    # Head
    draw_box(2.0, y, 6, 2.5,
             "Prediction Head:\n"
             "Dense(512→64) + BN + ReLU\n"
             "Dense(64→64) + ReLU (no BN)\n"
             "Dense(64→1) → Sigmoid",
             "#d2b4de", fontsize=9)
    draw_arrow(5, y + 2.5, 5, y + 0.1)
    y -= 2.8

    # Output
    draw_box(2.5, y, 5, 0.8, "Output: $p \\in [0,1]$ (probability)\nlogit $z = \\log(p/(1-p))$",
             "#e8f4f8", fontsize=9, bold=True)
    draw_arrow(5, y + 0.8, 5, y + 0.1)

    # Annotations on the right
    ax.text(9.0, 12.5, "Training", rotation=90, fontsize=11, color="blue",
            fontweight="bold", va="center")
    ax.text(9.0, 6.5, "Inference", rotation=90, fontsize=11, color="red",
            fontweight="bold", va="center")
    ax.plot([8.5, 8.5], [10, 15], "b--", lw=1, alpha=0.5)
    ax.plot([8.5, 8.5], [1, 9.5], "r--", lw=1, alpha=0.5)

    ax.set_title("Neural Distinguisher: ResNet1D Architecture", fontsize=14,
                 fontweight="bold", pad=10)

    fig.savefig(OUTPUT_DIR / "network_architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  - network_architecture.png")


# ============================================================
# Figure 3: Project Structure Diagram
# ============================================================

def generate_project_structure():
    """Generate a diagram showing project code structure and dependencies."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("Project Code Structure & Module Dependencies", fontsize=14,
                 fontweight="bold", pad=10)

    # Define module boxes
    modules = {
        "speck.py":       (6, 1.5, "SPECK32/64\nEncrypt/Decrypt\nKey Schedule\ndec_round_broadcast", "#a8d8ea"),
        "data.py":        (3.5, 3.5, "Data Generation\nBit Encoding\nstack_and_to_bits", "#ffd3b6"),
        "models.py":      (8.5, 3.5, "ResNet1D\nSpeckDistinguisher\nforward_logits", "#c3e6cb"),
        "config.py":      (3.5, 5.5, "YAML Config\nLoader", "#f8e287"),
        "train.py":       (6, 5.5, "Training Pipeline\nCyclic LR + MSE\nLoss Curve", "#d4efdf"),
        "eval.py":        (8.5, 5.5, "Evaluation\nROC/AUC\nMetrics", "#f5c6cb"),
        "attack.py":      (2, 1.5, "9-Round Attack\nBrute Force\nScore Accum.", "#d2b4de"),
        "attack11.py":    (10, 1.5, "11-Round Attack\nBayesian Opt.\nUCB Search", "#d2b4de"),
        "keyavg.py":      (6, -1.0, "KeyAveraging\nAlgorithm 1\nOdds Average", "#f9e79f"),
        "complexity.py":  (2, -0.5, "Complexity\nAnalysis\nLaTeX Export", "#e8daef"),
        "real_diff.py":   (10, -0.5, "Real Differences\nExperiment\nBlinding Test", "#e8daef"),
    }

    for name, (x, y, desc, color) in modules.items():
        box = FancyBboxPatch((x - 0.8, y - 0.6), 1.6, 1.2, boxstyle="round,pad=0.05",
                             facecolor=color, edgecolor="black", linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y, name, ha="center", va="center", fontsize=8, fontweight="bold")
        ax.text(x, y - 0.85, desc, ha="center", va="top", fontsize=6.5, color="#333")

    # Draw dependency arrows
    deps = [
        ("data.py", "speck.py"),
        ("attack.py", "speck.py"),
        ("attack.py", "data.py"),
        ("attack.py", "models.py"),
        ("attack11.py", "speck.py"),
        ("attack11.py", "data.py"),
        ("attack11.py", "models.py"),
        ("keyavg.py", "speck.py"),
        ("keyavg.py", "data.py"),
        ("keyavg.py", "models.py"),
        ("train.py", "data.py"),
        ("train.py", "models.py"),
        ("train.py", "config.py"),
        ("eval.py", "data.py"),
        ("eval.py", "models.py"),
        ("eval.py", "config.py"),
        ("complexity.py", "config.py"),
        ("real_diff.py", "speck.py"),
        ("real_diff.py", "config.py"),
        ("real_diff.py", "models.py"),
    ]

    positions = {name: (x, y) for name, (x, y, _, _) in modules.items()}

    for src, dst in deps:
        x1, y1 = positions[src]
        x2, y2 = positions[dst]
        ax.annotate("", xy=(x2, y2 + 0.5), xytext=(x1, y1 - 0.5),
                    arrowprops=dict(arrowstyle="->", lw=0.6, color="gray",
                                   connectionstyle="arc3,rad=0.15", alpha=0.5))

    fig.savefig(OUTPUT_DIR / "project_structure.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  - project_structure.png")


# ============================================================
# Figure 4: Score Distribution (placeholder — needs real data)
# ============================================================

def generate_score_distribution(data_path: Path | None = None):
    """Generate score distribution for 9-round attack.

    If data_path is provided, reads real scores from attack results.
    Otherwise generates a synthetic/placeholder plot.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    if data_path is not None and data_path.exists():
        # Read real data
        import json
        with open(data_path) as f:
            results = json.load(f)
        # This would need actual scores to be saved; placeholder for now
        ax.text(0.5, 0.5, "Run attack.py first to generate real score data",
                transform=ax.transAxes, ha="center", va="center", fontsize=14, color="gray")
    else:
        # Synthetic placeholder
        np.random.seed(42)
        n_keys = 65536
        wrong_scores = np.random.normal(-2.0, 1.5, n_keys - 1)
        correct_score = np.random.normal(4.0, 0.5, 1)
        all_scores = np.concatenate([wrong_scores, correct_score])

        ax.hist(all_scores, bins=80, color="steelblue", edgecolor="white", alpha=0.8, density=True)
        ax.axvline(x=correct_score[0], color="red", linestyle="--", linewidth=2,
                   label=f"True Key Score = {correct_score[0]:.2f}")
        ax.set_xlabel("Score $S(k) = \\sum \\log(p/(1-p))$", fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title("Key Score Distribution (9-Round Attack, $N=128$, Placeholder Data)",
                     fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.text(0.98, 0.95, "Wrong keys: $\\mu \\approx -2.0$\nCorrect key: score significantly higher",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9, bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7))

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "score_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  - score_distribution.png")


# ============================================================
# Figure 5: Success Rate vs Number of Pairs
# ============================================================

def generate_success_vs_pairs():
    """Generate success rate vs number of ciphertext pairs plot.

    Shows the expected trend: as N increases, success rate increases monotonically.
    Real data should be obtained by running attack.py with different N values.
    """
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))

    # Synthetic placeholder data modeling the expected trend
    N_vals = np.array([16, 32, 48, 64, 96, 128, 192, 256, 384, 512])
    # Model: success_rate = 1 - exp(-N / N0) where N0 depends on distinguisher quality
    success_rates = 1 - np.exp(-N_vals / 80.0)

    ax.plot(N_vals, success_rates, "o-", color="steelblue", linewidth=2, markersize=8,
            label="Experimental (placeholder)")
    ax.axhline(y=1.0, color="green", linestyle="--", alpha=0.3)
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, label="Random guess (50%)")

    ax.set_xlabel("Number of Ciphertext Pairs $N$", fontsize=12)
    ax.set_ylabel("Success Rate", fontsize=12)
    ax.set_title("9-Round Attack: Success Rate vs. $N$\n(Placeholder Data — Run attack.py to update)",
                 fontsize=13, fontweight="bold")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Annotate
    ax.annotate("Expected: success $\\to 1$ as $N \\to \\infty$",
                xy=(256, 0.96), fontsize=9, color="green",
                bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.4))

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "success_vs_pairs.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  - success_vs_pairs.png")


# ============================================================
# Figure 6: Training Loss Curve (placeholder — needs real data)
# ============================================================

def generate_loss_curve(log_path: Path | None = None):
    """Generate training/validation loss curve.

    If log_path is provided, reads real training logs.
    Otherwise generates a placeholder.
    """
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))

    if log_path is not None and log_path.exists():
        import json
        epochs = []
        train_loss = []
        val_loss = []
        with open(log_path) as f:
            for line in f:
                record = json.loads(line.strip())
                epochs.append(record["epoch"])
                train_loss.append(record["train_loss"])
                val_loss.append(record["val_loss"])

        ax.plot(epochs, train_loss, label="Train Loss", color="blue", linewidth=1.5)
        ax.plot(epochs, val_loss, label="Val Loss", color="red", linewidth=1.5)
    else:
        # Placeholder
        epochs = np.arange(1, 201)
        train_loss = 0.25 * np.exp(-epochs / 40) + 0.24 + 0.01 * np.sin(epochs / 3)
        val_loss = 0.25 * np.exp(-epochs / 35) + 0.245 + 0.015 * np.sin(epochs / 3.5)

        ax.plot(epochs, train_loss, label="Train Loss", color="blue", linewidth=1.5, alpha=0.7)
        ax.plot(epochs, val_loss, label="Val Loss", color="red", linewidth=1.5, alpha=0.7)
        ax.text(0.5, 0.5, "Placeholder — Run train.py to generate real data",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=13, color="gray", alpha=0.8)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("MSE Loss", fontsize=12)
    ax.set_title("Training & Validation Loss (8-Round Distinguisher)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "loss_curve.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  - loss_curve.png")


# ============================================================
# Figure 7: ROC Curve (placeholder — needs real data)
# ============================================================

def generate_roc_curve(eval_path: Path | None = None):
    """Generate ROC curve for distinguisher.

    Uses real data if available, placeholder otherwise.
    """
    fig, ax = plt.subplots(1, 1, figsize=(6, 5.5))

    if eval_path is not None and eval_path.exists():
        data = np.load(eval_path)
        fpr = data["fpr"]
        tpr = data["tpr"]
        probs = data["probs"]
        y = data["y"]
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y, probs)
        ax.plot(fpr, tpr, color="darkorange", linewidth=2, label=f"AUC = {auc:.4f}")
    else:
        # Placeholder ROC
        fpr = np.linspace(0, 1, 200)
        tpr = fpr + 0.08 * (1 - fpr) * fpr * 3  # slightly above diagonal
        tpr = np.clip(tpr, 0, 1)
        ax.plot(fpr, tpr, color="darkorange", linewidth=2, label="AUC = 0.584 (placeholder)")
        ax.text(0.5, 0.5, "Placeholder — Run eval.py for real data",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=12, color="gray", alpha=0.8)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate (FPR)", fontsize=12)
    ax.set_ylabel("True Positive Rate (TPR)", fontsize=12)
    ax.set_title("ROC Curve — 8-Round Distinguisher", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_curve.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  - roc_curve.png")


# ============================================================
# Figure 8: 11-Round Attack Pipeline
# ============================================================

def generate_attack11_pipeline():
    """Generate a flowchart for the 11-round Bayesian optimization attack."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("11-Round Attack Pipeline (Gohr 2019, Section 4.5)", fontsize=14,
                 fontweight="bold", pad=10)

    y = 9.0

    def draw_box(x, y, w, h, text, color, fs=8.5, bold=False):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                             facecolor=color, edgecolor="black", linewidth=1.5)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal")
        return box

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=2, color="black"))

    # Step 1: Precompute Profile
    draw_box(0.3, 7.8, 3.2, 1.5,
             "Step 1: Precompute\nWrong Key Response Profile\n$\\mu[\\delta], \\sigma[\\delta]$ for $\\delta \\in [0, 2^{16})$\n$\\sim 2\\times 10^8$ inferences (offline)",
             "#f9e79f", fs=8, bold=True)

    # Step 2: Generate Structures
    draw_box(5.5, 7.8, 3.2, 1.5,
             "Step 2: Generate\nCiphertext Structures\n100 structures, 64 pairs each\nNeutral Bits $\\{14,15,20,21,22,23\\}$",
             "#d4efdf", fs=8)

    # Step 3: Structure Loop
    draw_box(10.5, 7.8, 3.0, 1.5,
             "Step 3: Per-Structure\nBayesianKeySearch\n32 candidates $\\times$ 5 iters\n= 160 inferences/structure",
             "#ffd3b6", fs=8)

    # Arrow 1→2→3
    arrow(3.5, 8.55, 5.5, 8.55)
    arrow(8.7, 8.55, 10.5, 8.55)

    # Step 4: UCB
    draw_box(5.5, 5.5, 3.2, 1.5,
             "Step 4: UCB Structure Selection\n$s_i = w_{\\max}^i + \\alpha \\sqrt{\\frac{\\log_2(j)}{n_i}}$\n$\\alpha = 10.0$, balance explore/exploit",
             "#d2b4de", fs=8)

    arrow(12, 7.8, 7.1, 7.0)

    # Step 5: Stage 1 — last round key
    draw_box(0.3, 3.2, 4.0, 1.5,
             "Step 5 (Stage 1):\nHamming Ball Refinement\nSearch $\\pm 2$ Hamming distance\n$\\approx 137$ candidates\n$\\to$ Last Round Subkey $k_{10}$",
             "#a8d8ea", fs=8, bold=True)

    # Step 6: Stage 2
    draw_box(6.5, 3.2, 4.0, 1.5,
             "Step 6 (Stage 2):\nPeel Last Round $\\to$ 10-Round\nBayesianKeySearch + Hamming Ball\n$\\to$ Second-to-Last Subkey $k_9$",
             "#a8d8ea", fs=8, bold=True)

    arrow(7.1, 5.5, 2.3, 4.7)
    arrow(7.1, 5.5, 8.5, 4.7)
    arrow(4.3, 3.95, 6.5, 3.95)

    # Step 7: Output
    draw_box(3.0, 1.2, 5.0, 1.3,
             "Output: Last Round Subkey $k_{10} +$ Second-to-Last Subkey $k_9$\nTotal: $2 \\times 16 = 32$ bits recovered",
             "#c3e6cb", fs=9, bold=True)

    arrow(2.3, 3.2, 5.5, 2.5)
    arrow(8.5, 3.2, 5.5, 2.5)

    fig.savefig(OUTPUT_DIR / "attack11_pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  - attack11_pipeline.png")


# ============================================================
# Figure 9: AUC comparison across rounds
# ============================================================

def generate_auc_comparison():
    """Generate AUC comparison plot for distinguishhers trained on different rounds."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))

    rounds = [5, 6, 7, 8]
    # Approximate expected AUC values from Gohr 2019 paper
    auc_values = [0.91, 0.78, 0.62, 0.58]
    random_baseline = 0.5

    ax.bar(np.array(rounds) - 0.15, auc_values, 0.3, color="steelblue",
           label="Neural Distinguisher (Expected)")
    ax.axhline(y=random_baseline, color="red", linestyle="--", linewidth=1.5,
               label="Random (AUC = 0.5)")

    for i, (r, auc) in enumerate(zip(rounds, auc_values)):
        ax.text(r - 0.15, auc + 0.02, f"{auc:.2f}", ha="center", fontsize=10, fontweight="bold")

    ax.set_xlabel("Training Rounds", fontsize=12)
    ax.set_ylabel("AUC", fontsize=12)
    ax.set_title("Distinguisher AUC vs. Training Rounds\n(Expected values from Gohr 2019, update after training)",
                 fontsize=13, fontweight="bold")
    ax.set_xticks(rounds)
    ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.text(0.98, 0.12, "Placeholder data\n— run eval.py to update",
            transform=ax.transAxes, ha="right", fontsize=9, color="gray")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "auc_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  - auc_comparison.png")


# ============================================================
# Main
# ============================================================

def main():
    print("Generating figures for LaTeX report...")
    print(f"Output directory: {OUTPUT_DIR}")

    generate_speck_round_function()
    generate_network_architecture()
    generate_project_structure()
    generate_score_distribution()
    generate_success_vs_pairs()
    generate_loss_curve()
    generate_roc_curve()
    generate_attack11_pipeline()
    generate_auc_comparison()

    print(f"\nAll figures saved to {OUTPUT_DIR}")
    print("\nNOTE: Some figures use placeholder/synthetic data.")
    print("After running train.py, eval.py, and attack.py, re-run this script")
    print("with the --use-real-data flag to generate figures with actual results:")

    print("""
    # 1. Train the distinguisher first
    python -m specknn.train --config configs/speck32_64_rr9.yaml --out runs/rr8

    # 2. Evaluate
    python -m specknn.eval --config configs/speck32_64_rr9.yaml \\
        --ckpt runs/rr8/best.pt --out runs/rr8/eval

    # 3. Run attack
    python -m specknn.attack --config configs/speck32_64_rr9.yaml --out runs/rr8/attack

    # 4. Regenerate figures with real data
    python Project/figures/generate_all_figures.py \\
        --train-log runs/rr8/train_log.jsonl \\
        --eval-npz runs/rr8/eval/predictions.npz \\
        --attack-json runs/rr8/attack/attack_results.json
    """)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Generate all report figures")
    ap.add_argument("--train-log", type=str, default="",
                    help="Path to train_log.jsonl for real loss curve")
    ap.add_argument("--eval-npz", type=str, default="",
                    help="Path to predictions.npz for real ROC curve")
    ap.add_argument("--attack-json", type=str, default="",
                    help="Path to attack_results.json for real score distribution")
    args = ap.parse_args()

    main()

    # Re-generate with real data if available
    if args.train_log:
        print("\nRegenerating loss curve with real data...")
        generate_loss_curve(Path(args.train_log))

    if args.eval_npz:
        print("Regenerating ROC curve with real data...")
        generate_roc_curve(Path(args.eval_npz))

    if args.attack_json:
        print("Regenerating score distribution with real data...")
        generate_score_distribution(Path(args.attack_json))
