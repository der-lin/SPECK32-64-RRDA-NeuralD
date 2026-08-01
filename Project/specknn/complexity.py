"""Complexity analysis for SPECK32/64 neural differential attacks.

Computes attack complexity metrics following paper Section 4.4 and 4.5.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from .config import load_config


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError("json must be an object")
    return obj


def summarize(
    cfg: Dict[str, Any],
    attack: Dict[str, Any],
    eval_metrics: Optional[Dict[str, Any]],
    out_dir: Path,
) -> Path:
    """Summarize attack results and complexity (9-round attack)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rounds_train = int(cfg.get("rounds_train", attack.get("rounds_train", 8)))
    rounds_attack = int(cfg.get("rounds_attack", attack.get("rounds_attack", 9)))
    n_pairs = int(attack["attack_pairs"])
    trials = int(attack["trials"])
    success_rate = float(attack["success_rate"])
    avg_rank = float(attack["avg_rank"])

    # Complexity model (paper Section 4.4)
    key_bits = 16
    candidate_keys = 2 ** key_bits
    nn_evals = candidate_keys * n_pairs

    summary: Dict[str, Any] = {
        "rounds_train": rounds_train,
        "rounds_attack": rounds_attack,
        "dp": attack.get("dp", cfg.get("dp")),
        "attack_pairs": n_pairs,
        "trials": trials,
        "success_rate": success_rate,
        "avg_rank": avg_rank,
        "complexity_model": {
            "key_bits_guessed": key_bits,
            "candidate_keys": candidate_keys,
            "nn_inferences": int(nn_evals),
            "partial_decrypt_rounds": 1,
            "method": "full brute-force over 2^16 subkeys",
        },
    }
    if eval_metrics is not None:
        summary["distinguisher_metrics"] = eval_metrics

    out_path = out_dir / "summary.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # LaTeX table
    tex_lines = [
        "\\begin{tabular}{l r}",
        "\\hline",
        "指标 & 数值 \\\\",
        "\\hline",
        f"训练轮数 $r_{{\\text{{train}}}}$ & {rounds_train} \\\\",
        f"攻击轮数 $r_{{\\text{{attack}}}}$ & {rounds_attack} \\\\",
        f"每次攻击使用密文对数 $N$ & {n_pairs} \\\\",
        f"试验次数 & {trials} \\\\",
        f"成功率 & {success_rate:.4f} \\\\",
        f"平均排名 & {avg_rank:.2f} \\\\",
        f"候选子密钥数 $2^{{{key_bits}}}$ & {candidate_keys} \\\\",
        f"网络推理次数 $2^{{{key_bits}}} \\cdot N$ & {nn_evals} \\\\",
        "\\hline",
        "\\end{tabular}",
    ]
    (out_dir / "attack_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    if eval_metrics is not None:
        auc = float(eval_metrics.get("auc", 0.0))
        acc = float(eval_metrics.get("accuracy", 0.0))
        tpr = float(eval_metrics.get("tpr", 0.0))
        tnr = float(eval_metrics.get("tnr", 0.0))
        tex_lines = [
            "\\begin{tabular}{l r}",
            "\\hline",
            "指标 & 数值 \\\\",
            "\\hline",
            f"AUC & {auc:.4f} \\\\",
            f"Accuracy & {acc:.4f} \\\\",
            f"TPR & {tpr:.4f} \\\\",
            f"TNR & {tnr:.4f} \\\\",
            "\\hline",
            "\\end{tabular}",
        ]
        (out_dir / "distinguisher_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    return out_path


def summarize_attack11(
    cfg: Dict[str, Any],
    attack11: Dict[str, Any],
    out_dir: Path,
) -> Path:
    """Summarize 11-round attack complexity (paper Section 4.5)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_structures = int(attack11.get("n_structures", 100))
    pairs_per_struct = int(attack11.get("pairs_per_structure", 64))
    total_pairs = int(attack11.get("total_chosen_plaintexts", n_structures * pairs_per_struct))
    results_found = int(attack11.get("results_found", 0))
    last_key_correct = int(attack11.get("last_key_correct", 0))
    second_key_correct = int(attack11.get("second_key_correct", 0))

    # BayesianKeySearch: n_candidates * n_iterations keys tried per structure
    # Each key involves one distinguisher inference per pair in structure
    bayes_n = int(cfg.get("attack11_bayes_n", 32))
    bayes_iter = int(cfg.get("attack11_bayes_iter", 5))
    max_iter = int(cfg.get("attack11_max_iter", 500))

    keys_per_structure = bayes_n * bayes_iter
    nn_evals_per_structure = keys_per_structure * pairs_per_struct
    total_nn_evals = nn_evals_per_structure * max_iter

    summary = {
        "rounds_attack": 11,
        "method": "Neural multiple differential + Bayesian optimization",
        "data_complexity": {
            "chosen_plaintexts_total": total_pairs,
            "n_structures": n_structures,
            "pairs_per_structure": pairs_per_struct,
        },
        "computational_complexity": {
            "nn_inferences_per_structure": int(nn_evals_per_structure),
            "total_nn_inferences_upper_bound": int(total_nn_evals),
            "keys_tried_per_structure": keys_per_structure,
            "bayesian_iterations": bayes_iter,
            "candidates_per_iteration": bayes_n,
            "max_search_iterations": max_iter,
        },
        "attack_results": {
            "structures_with_key_found": results_found,
            "last_key_correct": last_key_correct,
            "second_key_correct": second_key_correct,
        },
    }

    out_path = out_dir / "attack11_summary.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    tex_lines = [
        "\\begin{tabular}{l r}",
        "\\hline",
        "指标 & 数值 \\\\",
        "\\hline",
        "攻击轮数 & 11 \\\\",
        f"选择明文总数 & {total_pairs} \\\\",
        f"密文结构数 & {n_structures} \\\\",
        f"每结构密文对数 & {pairs_per_struct} \\\\",
        f"每结构尝试密钥数 & {keys_per_structure} \\\\",
        f"上限推理次数 & {total_nn_evals} \\\\",
        "\\hline",
        "\\end{tabular}",
    ]
    (out_dir / "attack11_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--attack", type=str, required=True)
    ap.add_argument("--eval", type=str, default="")
    ap.add_argument("--attack11", type=str, default="")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    out_dir = Path(args.out)

    attack = _load_json(Path(args.attack))
    eval_metrics = _load_json(Path(args.eval)) if args.eval else None
    summarize(cfg=cfg, attack=attack, eval_metrics=eval_metrics, out_dir=out_dir)

    if args.attack11:
        attack11 = _load_json(Path(args.attack11))
        out11_dir = out_dir / "attack11"
        summarize_attack11(cfg=cfg, attack11=attack11, out_dir=out11_dir)


if __name__ == "__main__":
    main()
