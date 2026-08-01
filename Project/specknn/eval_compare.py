"""Three-way comparison: baseline vs multi-diff vs crypto-aware.

EDUCATIONAL ONLY — NOT FOR PRODUCTION USE.

Evaluates all three distinguisher variants on the same test data
and produces a comparison report + figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .config import load_config
from .data import make_distinguisher_dataset
from .models import ModelConfig as BaseModelConfig
from .models_crypto import CryptoModelConfig, cipherpair_to_crypto_features


def _load_base_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    mc = ckpt.get("model_cfg", {})
    cfg = BaseModelConfig(
        in_channels=int(mc.get("in_channels", 4)),
        channels=int(mc.get("channels", 32)),
        blocks=int(mc.get("blocks", 1)),
        kernel_size=int(mc.get("kernel_size", 3)),
        dropout=float(mc.get("dropout", 0.0)),
    )
    from .models import SpeckDistinguisher
    model = cfg.build().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _load_crypto_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    mc = ckpt.get("model_cfg", {})
    cfg = CryptoModelConfig(
        in_channels=int(mc.get("in_channels", 6)),
        channels=int(mc.get("channels", 32)),
        blocks=int(mc.get("blocks", 1)),
        kernel_size=int(mc.get("kernel_size", 3)),
        dropout=float(mc.get("dropout", 0.0)),
        use_se=bool(mc.get("use_se", True)),
        multi_kernel_stem=bool(mc.get("multi_kernel_stem", True)),
    )
    model = cfg.build().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _predict_base(model, x, device, bs):
    ds = TensorDataset(torch.from_numpy(x))
    dl = DataLoader(ds, batch_size=bs, shuffle=False)
    probs = []
    with torch.no_grad():
        for (xb,) in dl:
            probs.append(model(xb.to(device)).detach().cpu().numpy())
    return np.concatenate(probs)


def _predict_crypto(model, x, device, bs):
    ds = TensorDataset(torch.from_numpy(x))
    dl = DataLoader(ds, batch_size=bs, shuffle=False)
    probs = []
    with torch.no_grad():
        for (xb,) in dl:
            xb_crypto = cipherpair_to_crypto_features(xb.to(device), xb.to(device))
            if hasattr(model, 'forward_logits'):
                logits = model.forward_logits(xb_crypto).detach().cpu().numpy()
                probs.append(1.0 / (1.0 + np.exp(-logits)))
            else:
                probs.append(model(xb_crypto).detach().cpu().numpy())
    return np.concatenate(probs)


def run_comparison(
    ckpt_base: Path,
    ckpt_multi: Path,
    ckpt_crypto: Path,
    rounds: int,
    dp: tuple,
    n_eval: int,
    seed: int,
    device,
    batch_size: int,
    out_dir: Path,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading models...")
    base = _load_base_model(ckpt_base, device)
    multi = _load_base_model(ckpt_multi, device)
    crypto = _load_crypto_model(ckpt_crypto, device)

    print(f"Generating {n_eval:,} test samples ({rounds}r, dp=0x{dp[0]:04x}/0x{dp[1]:04x})...")
    x, y, _ = make_distinguisher_dataset(n_samples=n_eval, rounds=rounds, dp=dp, seed=seed)

    models = {"Baseline (ResNet1D)": base,
              "Multi-Diff (ResNet1D)": multi,
              "Crypto-Aware (+XOR+SE+MK)": crypto}

    results = {}
    for name, model in models.items():
        print(f"  Evaluating: {name}...")
        if name == "Crypto-Aware (+XOR+SE+MK)":
            probs = _predict_crypto(model, x, device, batch_size)
        else:
            probs = _predict_base(model, x, device, batch_size)

        auc = float(roc_auc_score(y, probs))
        yhat = (probs >= 0.5).astype(np.uint8)
        acc = float(accuracy_score(y, yhat))
        tpr = float(np.mean(probs[y >= 0.5] >= 0.5))
        tnr = float(np.mean(probs[y < 0.5] < 0.5))

        results[name] = {"auc": auc, "accuracy": acc, "tpr": tpr, "tnr": tnr}
        print(f"    AUC={auc:.4f}  Acc={acc:.4f}  TPR={tpr:.4f}  TNR={tnr:.4f}")

    # Comparison table
    print(f"\n{'='*70}")
    print(f"  Three-way Distinguisher Comparison ({rounds}-round SPECK32/64)")
    print(f"{'='*70}")
    print(f"  {'Model':<25} {'AUC':>8} {'Accuracy':>10} {'TPR':>8} {'TNR':>8}")
    print(f"  {'-'*25} {'-'*8} {'-'*10} {'-'*8} {'-'*8}")
    for name, r in results.items():
        print(f"  {name:<25} {r['auc']:8.4f} {r['accuracy']:10.4f} {r['tpr']:8.4f} {r['tnr']:8.4f}")

    # Bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    names = list(results.keys())
    aucs = [results[n]["auc"] for n in names]
    accs = [results[n]["accuracy"] for n in names]
    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w/2, aucs, w, label="AUC", color="steelblue")
    ax.bar(x + w/2, accs, w, label="Accuracy", color="darkorange")
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=1, label="Random")
    ax.set_ylabel("Score")
    ax.set_title(f"Distinguisher Comparison ({rounds}-round SPECK32/64)")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" (+XOR+SE+MK)", "\n(+XOR+SE+MK)")
                         .replace(" (ResNet1D)", "\n(ResNet1D)")
                        for n in names], fontsize=8)
    ax.legend()
    ax.set_ylim(0.45, 0.75)
    plt.tight_layout()
    fig.savefig(out_dir / "three_way_comparison.png", dpi=200)
    plt.close()

    with (out_dir / "comparison_results.json").open("w") as f:
        json.dump(results, f, indent=2)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-base", type=str, required=True)
    ap.add_argument("--ckpt-multi", type=str, required=True)
    ap.add_argument("--ckpt-crypto", type=str, required=True)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--dp", type=str, default="0x0040,0x0000")
    ap.add_argument("--n-eval", type=int, default=500000)
    ap.add_argument("--out", type=str, default="runs/comparison")
    args = ap.parse_args()

    dp_parts = args.dp.split(",")
    dp = (int(dp_parts[0], 16), int(dp_parts[1], 16))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 8192
    seed = 12345 + 10000

    run_comparison(
        ckpt_base=Path(args.ckpt_base),
        ckpt_multi=Path(args.ckpt_multi),
        ckpt_crypto=Path(args.ckpt_crypto),
        rounds=args.rounds,
        dp=dp,
        n_eval=args.n_eval,
        seed=seed,
        device=device,
        batch_size=batch_size,
        out_dir=Path(args.out),
    )


if __name__ == "__main__":
    main()
