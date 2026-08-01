"""Multi-differential distinguisher evaluation and comparison.

EDUCATIONAL ONLY — NOT FOR PRODUCTION USE.

Evaluates multi-diff-trained distinguisher on EACH differential separately
and compares against single-diff baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .config import load_config
from .data import make_distinguisher_dataset, make_multidiff_dataset
from .models import ModelConfig


def _load_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    mc = ckpt.get("model_cfg", {})
    model_cfg = ModelConfig(
        in_channels=int(mc.get("in_channels", 4)),
        channels=int(mc.get("channels", 32)),
        blocks=int(mc.get("blocks", 1)),
        kernel_size=int(mc.get("kernel_size", 3)),
        dropout=float(mc.get("dropout", 0.0)),
    )
    model = model_cfg.build().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _predict_probs(model, x: np.ndarray, device, batch_size: int) -> np.ndarray:
    ds = TensorDataset(torch.from_numpy(x))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False)
    probs = []
    with torch.no_grad():
        for (xb,) in dl:
            out = model(xb.to(device)).detach().cpu().numpy()
            probs.append(out)
    return np.concatenate(probs, axis=0)


def evaluate_on_diff(
    model,
    dp: Tuple[int, int],
    rounds: int,
    n_eval: int,
    seed: int,
    device,
    batch_size: int,
) -> Dict[str, Any]:
    """Evaluate distinguisher on a SINGLE input differential."""
    x, y, _ = make_distinguisher_dataset(
        n_samples=n_eval, rounds=rounds, dp=dp, seed=seed
    )
    probs = _predict_probs(model, x=x, device=device, batch_size=batch_size)
    auc = float(roc_auc_score(y, probs))
    yhat = (probs >= 0.5).astype(np.uint8)
    acc = float(accuracy_score(y, yhat))
    tpr = float(np.mean(probs[y >= 0.5] >= 0.5))
    tnr = float(np.mean(probs[y < 0.5] < 0.5))
    return {
        "dp": [int(dp[0]), int(dp[1])],
        "auc": auc, "accuracy": acc, "tpr": tpr, "tnr": tnr,
        "n": int(len(y)),
    }


def evaluate_on_mixed(
    model,
    dp_list: list,
    rounds: int,
    n_eval: int,
    seed: int,
    device,
    batch_size: int,
) -> Dict[str, Any]:
    """Evaluate on mixed data from ALL differentials combined."""
    x, y, _ = make_multidiff_dataset(
        n_samples=n_eval, rounds=rounds, dp_list=dp_list, seed=seed
    )
    probs = _predict_probs(model, x=x, device=device, batch_size=batch_size)
    auc = float(roc_auc_score(y, probs))
    yhat = (probs >= 0.5).astype(np.uint8)
    acc = float(accuracy_score(y, yhat))
    tpr = float(np.mean(probs[y >= 0.5] >= 0.5))
    tnr = float(np.mean(probs[y < 0.5] < 0.5))
    return {
        "dp_list": [[int(d[0]), int(d[1])] for d in dp_list],
        "auc": auc, "accuracy": acc, "tpr": tpr, "tnr": tnr,
        "n": int(len(y)),
    }


def compare_distinguishers(
    model_single,
    model_multi,
    dp_list: list,
    rounds: int,
    n_eval: int,
    seed: int,
    device,
    batch_size: int,
    out_dir: Path,
) -> Dict:
    """Compare single-diff vs multi-diff distinguisher performance."""
    results = {}
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, dp in enumerate(dp_list):
        res_s = evaluate_on_diff(model_single, dp, rounds, n_eval, seed + idx, device, batch_size)
        res_m = evaluate_on_diff(model_multi, dp, rounds, n_eval, seed + idx, device, batch_size)
        dp_key = f"d{idx}_0x{dp[0]:04x}_0x{dp[1]:04x}"
        results[dp_key] = {"single_diff": res_s, "multi_diff": res_m}

    # Mixed evaluation for both
    res_s_mix = evaluate_on_mixed(model_single, dp_list, rounds, n_eval, seed + 99, device, batch_size)
    res_m_mix = evaluate_on_mixed(model_multi, dp_list, rounds, n_eval, seed + 99, device, batch_size)
    results["mixed"] = {"single_diff": res_s_mix, "multi_diff": res_m_mix}

    # Summary table
    print(f"\n{'='*75}")
    print(f"  Distinguisher Comparison: Single-diff vs Multi-diff ({rounds}-round)")
    print(f"{'='*75}")
    print(f"  {'Test Set':<22} {'Single AUC':>10} {'Multi AUC':>10} {'ΔAUC':>10}")
    print(f"  {'-'*22} {'-'*10} {'-'*10} {'-'*10}")

    for key, val in results.items():
        sa = val["single_diff"]["auc"]
        ma = val["multi_diff"]["auc"]
        delta = ma - sa
        marker = " ↑" if delta > 0.001 else " ↓" if delta < -0.001 else " ="
        print(f"  {key:<22} {sa:10.4f} {ma:10.4f} {delta:+10.4f}{marker}")

    # Bar chart comparison
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    labels = []
    single_vals = []
    multi_vals = []
    for key, val in results.items():
        labels.append(key)
        single_vals.append(val["single_diff"]["auc"])
        multi_vals.append(val["multi_diff"]["auc"])

    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, single_vals, w, label="Single-diff", color="steelblue")
    ax.bar(x + w/2, multi_vals, w, label="Multi-diff", color="darkorange")
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=1, label="Random (AUC=0.5)")
    ax.set_ylabel("AUC")
    ax.set_title(f"Single-diff vs Multi-diff Distinguisher ({rounds}-round SPECK32/64)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.legend()
    ax.set_ylim(0.45, 1.0)
    plt.tight_layout()
    fig.savefig(out_dir / "auc_comparison_multi.png", dpi=200)
    plt.close(fig)

    with (out_dir / "comparison.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results


def _device_from_cfg(cfg):
    d = cfg.get("device", "auto")
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-single", type=str, required=True,
                    help="Config for single-diff model")
    ap.add_argument("--config-multi", type=str, required=True,
                    help="Config for multi-diff model")
    ap.add_argument("--ckpt-single", type=str, required=True)
    ap.add_argument("--ckpt-multi", type=str, required=True)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--n-eval", type=int, default=200000)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    cfg_s = load_config(Path(args.config_single))
    cfg_m = load_config(Path(args.config_multi))
    out_dir = Path(args.out) if args.out else Path("runs/rr8_multi/eval_comparison")

    device = _device_from_cfg(cfg_m)
    batch_size = int(cfg_m.get("batch_size", 8192))
    seed = int(cfg_m.get("seed", 12345)) + 500

    model_single = _load_model(Path(args.ckpt_single), device)
    model_multi = _load_model(Path(args.ckpt_multi), device)

    dp_list = [(int(d[0]), int(d[1])) for d in cfg_m.get("dp_list", [[0x0040, 0]])]

    compare_distinguishers(
        model_single=model_single,
        model_multi=model_multi,
        dp_list=dp_list,
        rounds=args.rounds,
        n_eval=args.n_eval,
        seed=seed,
        device=device,
        batch_size=batch_size,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
