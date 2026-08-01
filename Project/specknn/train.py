from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .config import load_config
from .data import load_dataset_npz, make_distinguisher_dataset, save_dataset_npz
from .models import ModelConfig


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


def _model_cfg(cfg: Dict[str, Any]) -> ModelConfig:
    mc = cfg.get("model", {})
    if not isinstance(mc, dict):
        raise ValueError("model must be a mapping")
    return ModelConfig(
        in_channels=int(mc.get("in_channels", 4)),
        channels=int(mc.get("channels", 32)),
        blocks=int(mc.get("blocks", 10)),
        kernel_size=int(mc.get("kernel_size", 3)),
        dropout=float(mc.get("dropout", 0.0)),
    )


def _cyclic_lr(epoch: int, alpha: float, beta: float, n: int) -> float:
    """Cyclic learning rate schedule (paper Section 4.3).

    l_i = alpha + ((n - i) mod (n+1)) / n * (beta - alpha)
    with alpha=1e-4, beta=2e-3, n=9.
    """
    mod_val = (n - epoch) % (n + 1)
    return alpha + (mod_val / n) * (beta - alpha)


def train_from_config(cfg: Dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dp = _parse_dp(cfg)
    rounds = int(cfg["rounds_train"])
    seed = int(cfg.get("seed", 12345))

    # Paper: 10^7 training samples, 10^6 validation samples
    n_train = int(cfg.get("n_train", 10_000_000))
    n_val = int(cfg.get("n_val", 1_000_000))

    train_npz = out_dir / "train_dataset.npz"
    val_npz = out_dir / "val_dataset.npz"

    if train_npz.exists() and val_npz.exists():
        print(f"Loading cached datasets from {out_dir}")
        x_train, y_train, _ = load_dataset_npz(train_npz)
        x_val, y_val, _ = load_dataset_npz(val_npz)
    else:
        print(f"Generating {n_train:,} training samples ({rounds} rounds, dp=({dp[0]:#06x},{dp[1]:#06x}))...")
        x_train, y_train, meta_train = make_distinguisher_dataset(
            n_samples=n_train, rounds=rounds, dp=dp, seed=seed
        )
        print(f"Generating {n_val:,} validation samples...")
        x_val, y_val, meta_val = make_distinguisher_dataset(
            n_samples=n_val, rounds=rounds, dp=dp, seed=seed + 1
        )
        save_dataset_npz(train_npz, x_train, y_train, meta_train)
        save_dataset_npz(val_npz, x_val, y_val, meta_val)

    device = _device_from_cfg(cfg)
    model_cfg = _model_cfg(cfg)
    model = model_cfg.build().to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters")

    # Paper training hyperparameters
    batch_size = int(cfg.get("batch_size", 5000))
    epochs = int(cfg.get("epochs", 200))
    lr_alpha = float(cfg.get("lr_alpha", 1e-4))
    lr_beta = float(cfg.get("lr_beta", 2e-3))
    lr_cycle_n = int(cfg.get("lr_cycle_n", 9))
    weight_decay = float(cfg.get("weight_decay", 1e-5))

    # Paper: MSE loss + L2 regularization (c=10^-5)
    # Model outputs sigmoid probabilities, so MSE is appropriate
    loss_fn = nn.MSELoss()

    ds_train = TensorDataset(
        torch.from_numpy(x_train),  # (n, 4, 16)
        torch.from_numpy(y_train),
    )
    ds_val = TensorDataset(
        torch.from_numpy(x_val),
        torch.from_numpy(y_val),
    )
    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, drop_last=False,
                          num_workers=int(cfg.get("num_workers", 2)), pin_memory=(device.type == "cuda"),
                          persistent_workers=(int(cfg.get("num_workers", 2)) > 0))
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, drop_last=False,
                        num_workers=int(cfg.get("num_workers", 2)), pin_memory=(device.type == "cuda"),
                        persistent_workers=(int(cfg.get("num_workers", 2)) > 0))

    optim = torch.optim.Adam(model.parameters(), lr=lr_alpha, weight_decay=weight_decay)

    # Automatic Mixed Precision (AMP) for GPU speedup
    use_amp = device.type == "cuda" and cfg.get("use_amp", True)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    log_path = out_dir / "train_log.jsonl"
    best_path = out_dir / "best.pt"
    best_val = float("inf")

    history: Dict[str, list] = {"train_loss": [], "val_loss": [], "lr": []}
    for epoch in range(1, epochs + 1):
        # Set cyclic learning rate
        lr = _cyclic_lr(epoch - 1, alpha=lr_alpha, beta=lr_beta, n=lr_cycle_n)
        for param_group in optim.param_groups:
            param_group["lr"] = lr

        model.train()
        train_loss = 0.0
        n_seen = 0
        for xb, yb in tqdm(dl_train, desc=f"train epoch {epoch}", leave=False):
            xb = xb.to(device)
            yb = yb.to(device)
            optim.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                probs = model(xb)
                loss = loss_fn(probs, yb)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            bsz = xb.shape[0]
            train_loss += float(loss.detach().cpu()) * bsz
            n_seen += bsz
        train_loss /= max(1, n_seen)

        model.eval()
        val_loss = 0.0
        n_seen = 0
        with torch.no_grad():
            for xb, yb in tqdm(dl_val, desc=f"val epoch {epoch}", leave=False):
                xb = xb.to(device)
                yb = yb.to(device)
                probs = model(xb)
                loss = loss_fn(probs, yb)
                bsz = xb.shape[0]
                val_loss += float(loss.detach().cpu()) * bsz
                n_seen += bsz
        val_loss /= max(1, n_seen)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(lr)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": lr,
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_cfg": asdict(model_cfg),
                    "cfg": cfg,
                    "epoch": epoch,
                    "val_loss": val_loss,
                },
                best_path,
            )

    # Loss curve plot
    fig_path = out_dir / "loss_curve.png"
    plt.figure(figsize=(6, 4))
    plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("loss (MSE)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=160)
    plt.close()

    with (out_dir / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "best_val_loss": best_val,
                "rounds_train": rounds,
                "dp": [int(dp[0]), int(dp[1])],
                "seed": seed,
                "model_cfg": asdict(model_cfg),
                "paths": {
                    "best_checkpoint": str(best_path),
                    "loss_curve": str(fig_path),
                    "log": str(log_path),
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return best_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    out_dir = Path(args.out) if args.out else Path(cfg.get("out_dir", "runs/train"))
    train_from_config(cfg=cfg, out_dir=out_dir)


if __name__ == "__main__":
    main()
