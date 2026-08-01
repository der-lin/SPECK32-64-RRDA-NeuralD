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
from .data import load_dataset_npz, make_distinguisher_dataset
from .models import ModelConfig


def _load_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location=device)
    mc = ckpt.get("model_cfg", {})
    model_cfg = ModelConfig(
        in_channels=int(mc.get("in_channels", 4)),
        channels=int(mc.get("channels", 32)),
        blocks=int(mc.get("blocks", 10)),
        kernel_size=int(mc.get("kernel_size", 3)),
        dropout=float(mc.get("dropout", 0.0)),
    )
    model = model_cfg.build().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _predict_probs(model: torch.nn.Module, x: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    """Predict probabilities (model outputs sigmoid values)."""
    ds = TensorDataset(torch.from_numpy(x))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False)
    probs = []
    with torch.no_grad():
        for (xb,) in tqdm(dl, desc="predict", leave=False):
            xb = xb.to(device)
            out = model(xb).detach().cpu().numpy()
            probs.append(out)
    return np.concatenate(probs, axis=0)


def evaluate(
    ckpt_path: Path,
    x: np.ndarray,
    y: np.ndarray,
    out_dir: Path,
    device: torch.device,
    batch_size: int,
) -> Dict[str, Any]:
    """Evaluate distinguisher: AUC, accuracy, ROC curve."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model = _load_model(ckpt_path, device=device)
    probs = _predict_probs(model, x=x, device=device, batch_size=batch_size)
    try:
        auc = float(roc_auc_score(y, probs))
    except ValueError:
        # All predictions identical (e.g., model collapsed to constant)
        auc = 0.5
    yhat = (probs >= 0.5).astype(np.uint8)
    acc = float(accuracy_score(y, yhat))
    fpr, tpr, thr = roc_curve(y, probs)

    roc_path = out_dir / "roc_curve.png"
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.legend()
    plt.tight_layout()
    plt.savefig(roc_path, dpi=160)
    plt.close()

    # True positive rate and true negative rate
    tpr_val = float(np.mean(probs[y >= 0.5] >= 0.5))
    tnr_val = float(np.mean(probs[y < 0.5] < 0.5))

    metrics = {
        "auc": auc,
        "accuracy": acc,
        "tpr": tpr_val,
        "tnr": tnr_val,
        "n": int(len(y)),
        "paths": {"roc_curve": str(roc_path)},
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    np.savez_compressed(out_dir / "predictions.npz", probs=probs, y=y, fpr=fpr, tpr=tpr, thr=thr)
    return metrics


def _device_from_cfg(cfg: Dict[str, Any]) -> torch.device:
    d = cfg.get("device", "auto")
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(d))


def _parse_dp(cfg: Dict[str, Any]) -> Tuple[int, int]:
    dp = cfg.get("dp", [0x0040, 0])
    if not (isinstance(dp, list) and len(dp) == 2):
        raise ValueError("dp must be a list of two integers")
    return int(dp[0]), int(dp[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--dataset", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    out_dir = Path(args.out) if args.out else Path(cfg.get("out_dir", "runs/eval"))
    device = _device_from_cfg(cfg)
    batch_size = int(cfg.get("batch_size", 8192))

    if args.dataset:
        x, y, _ = load_dataset_npz(Path(args.dataset))
    else:
        rounds = int(cfg["rounds_train"])
        seed = int(cfg.get("seed", 12345)) + 2
        n_eval = int(cfg.get("n_eval", 200000))
        dp = _parse_dp(cfg)
        x, y, _ = make_distinguisher_dataset(n_samples=n_eval, rounds=rounds, dp=dp, seed=seed)

    evaluate(
        ckpt_path=Path(args.ckpt),
        x=x,
        y=y,
        out_dir=out_dir,
        device=device,
        batch_size=batch_size,
    )


if __name__ == "__main__":
    main()
