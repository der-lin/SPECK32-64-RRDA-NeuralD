"""Multi-differential neural distinguisher training.

EDUCATIONAL ONLY — NOT FOR PRODUCTION USE.

Trains a single SpeckDistinguisher on ciphertext pairs from MULTIPLE
input differentials, creating a "diff-agnostic" distinguisher that
generalizes across different ΔP choices.
"""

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
from .data import load_dataset_npz, make_multidiff_dataset, save_dataset_npz
from .models import ModelConfig


def _device_from_cfg(cfg: Dict[str, Any]) -> torch.device:
    d = cfg.get("device", "auto")
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(d))


def _parse_dp_list(cfg: Dict[str, Any]) -> list:
    dp_list = cfg.get("dp_list", [[0x0040, 0]])
    return [(int(dp[0]), int(dp[1])) for dp in dp_list]


def _model_cfg(cfg: Dict[str, Any]) -> ModelConfig:
    mc = cfg.get("model", {})
    return ModelConfig(
        in_channels=int(mc.get("in_channels", 4)),
        channels=int(mc.get("channels", 32)),
        blocks=int(mc.get("blocks", 1)),
        kernel_size=int(mc.get("kernel_size", 3)),
        dropout=float(mc.get("dropout", 0.0)),
    )


def _cyclic_lr(epoch: int, alpha: float, beta: float, n: int) -> float:
    mod_val = (n - epoch) % (n + 1)
    return alpha + (mod_val / n) * (beta - alpha)


def train_multidiff(cfg: Dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dp_list = _parse_dp_list(cfg)
    rounds = int(cfg["rounds_train"])
    seed = int(cfg.get("seed", 12345))

    n_train = int(cfg.get("n_train", 10_000_000))
    n_val = int(cfg.get("n_val", 1_000_000))

    print(f"Multi-diff training ({rounds} rounds, {len(dp_list)} diffs):")
    for dp in dp_list:
        print(f"  ΔP = (0x{dp[0]:04x}, 0x{dp[1]:04x})")

    train_npz = out_dir / "train_dataset.npz"
    val_npz = out_dir / "val_dataset.npz"

    if train_npz.exists() and val_npz.exists():
        print(f"Loading cached multi-diff datasets from {out_dir}")
        x_train, y_train, _ = load_dataset_npz(train_npz)
        x_val, y_val, _ = load_dataset_npz(val_npz)
    else:
        print(f"\nGenerating {n_train:,} training samples...")
        x_train, y_train, meta_train = make_multidiff_dataset(
            n_samples=n_train, rounds=rounds, dp_list=dp_list, seed=seed
        )
        print(f"Generating {n_val:,} validation samples...")
        x_val, y_val, meta_val = make_multidiff_dataset(
            n_samples=n_val, rounds=rounds, dp_list=dp_list, seed=seed + 1
        )
        save_dataset_npz(train_npz, x_train, y_train, meta_train)
        save_dataset_npz(val_npz, x_val, y_val, meta_val)

    device = _device_from_cfg(cfg)
    model_cfg = _model_cfg(cfg)
    model = model_cfg.build().to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters")

    batch_size = int(cfg.get("batch_size", 5000))
    epochs = int(cfg.get("epochs", 200))
    lr_alpha = float(cfg.get("lr_alpha", 1e-4))
    lr_beta = float(cfg.get("lr_beta", 2e-3))
    lr_cycle_n = int(cfg.get("lr_cycle_n", 9))
    weight_decay = float(cfg.get("weight_decay", 1e-5))

    loss_fn = nn.MSELoss()
    ds_train = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    ds_val = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val))
    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, drop_last=False,
                          num_workers=int(cfg.get("num_workers", 2)), pin_memory=(device.type == "cuda"),
                          persistent_workers=(int(cfg.get("num_workers", 2)) > 0))
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, drop_last=False,
                        num_workers=int(cfg.get("num_workers", 2)), pin_memory=(device.type == "cuda"),
                        persistent_workers=(int(cfg.get("num_workers", 2)) > 0))

    optim = torch.optim.Adam(model.parameters(), lr=lr_alpha, weight_decay=weight_decay)
    use_amp = device.type == "cuda" and cfg.get("use_amp", True)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    best_path = out_dir / "best.pt"
    best_val = float("inf")
    history: Dict[str, list] = {"train_loss": [], "val_loss": [], "lr": []}

    for epoch in range(1, epochs + 1):
        lr = _cyclic_lr(epoch - 1, alpha=lr_alpha, beta=lr_beta, n=lr_cycle_n)
        for pg in optim.param_groups:
            pg["lr"] = lr

        model.train()
        tl = 0.0
        ns = 0
        for xb, yb in tqdm(dl_train, desc=f"train {epoch}", leave=False):
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = loss_fn(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            bs = xb.shape[0]
            tl += float(loss.detach().cpu()) * bs
            ns += bs
        tl /= max(1, ns)

        model.eval()
        vl = 0.0
        ns = 0
        with torch.no_grad():
            for xb, yb in tqdm(dl_val, desc=f"val {epoch}", leave=False):
                xb, yb = xb.to(device), yb.to(device)
                loss = loss_fn(model(xb), yb)
                bs = xb.shape[0]
                vl += float(loss.detach().cpu()) * bs
                ns += bs
        vl /= max(1, ns)

        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["lr"].append(lr)

        if vl < best_val:
            best_val = vl
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_cfg": asdict(model_cfg),
                "cfg": cfg,
                "epoch": epoch,
                "val_loss": vl,
            }, best_path)

    # Loss curve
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
        json.dump({
            "best_val_loss": best_val,
            "rounds_train": rounds,
            "dp_list": [[int(d[0]), int(d[1])] for d in dp_list],
            "seed": seed,
            "model_cfg": asdict(model_cfg),
            "paths": {"best_checkpoint": str(best_path), "loss_curve": str(fig_path)},
        }, f, ensure_ascii=False, indent=2)

    return best_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    cfg = load_config(Path(args.config))
    out_dir = Path(args.out) if args.out else Path(cfg.get("out_dir", "runs/rr8_multi"))
    train_multidiff(cfg=cfg, out_dir=out_dir)


if __name__ == "__main__":
    main()
