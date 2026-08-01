"""Crypto-aware neural distinguisher training.

EDUCATIONAL ONLY — NOT FOR PRODUCTION USE.

Trains the CryptoSpeckDistinguisher which uses explicit XOR diff channels
and optional SE attention blocks.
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
from .data import make_distinguisher_dataset, save_dataset_npz
from .models_crypto import CryptoModelConfig, cipherpair_to_crypto_features
from .speck import SpeckInstance, encrypt, expand_key, key_words_from_u64, random_keys_u64, random_plaintexts


def _device_from_cfg(cfg):
    d = cfg.get("device", "auto")
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(d))


def _parse_dp(cfg):
    dp = cfg.get("dp", [0x0040, 0])
    return int(dp[0]), int(dp[1])


def _model_cfg(cfg):
    mc = cfg.get("model", {})
    return CryptoModelConfig(
        in_channels=int(mc.get("in_channels", 6)),
        channels=int(mc.get("channels", 32)),
        blocks=int(mc.get("blocks", 1)),
        kernel_size=int(mc.get("kernel_size", 3)),
        dropout=float(mc.get("dropout", 0.0)),
        use_se=bool(mc.get("use_se", True)),
        multi_kernel_stem=bool(mc.get("multi_kernel_stem", True)),
    )


def _cyclic_lr(epoch: int, alpha, beta, n):
    mod_val = (n - epoch) % (n + 1)
    return alpha + (mod_val / n) * (beta - alpha)


def make_crypto_dataset(n_samples, rounds, dp, seed, device):
    """Generate dataset with crypto-aware feature encoding.

    Uses the same positive/negative sample logic as the baseline, but
    encodes features with explicit XOR diff channels (6,16) instead of (4,16).
    """
    if n_samples <= 0 or n_samples % 2 != 0:
        raise ValueError("n_samples must be positive and even")
    n_pos = n_samples // 2
    dx, dy = np.uint16(dp[0]), np.uint16(dp[1])

    rng = np.random.default_rng(seed)
    inst = SpeckInstance(rounds=rounds)

    # Positive samples
    c0_pos, c1_pos, _ = inst.encrypt_pairs_from_diff(n=n_pos, dp=dp, rng=rng)
    # Encode with XOR diff channels
    from .data import cipherpair_to_features
    feats_pos_base = cipherpair_to_features(c0_pos, c1_pos)  # (n, 4, 16)
    feats_pos_t = torch.from_numpy(feats_pos_base)
    feats_pos = cipherpair_to_crypto_features(feats_pos_t, feats_pos_t)  # (n, 6, 16)
    y_pos = np.ones((n_pos,), dtype=np.float32)

    # Negative samples
    keys_u64 = random_keys_u64(n_pos, rng=rng)
    ks = expand_key(key_words_from_u64(keys_u64), rounds=rounds)
    p0 = random_plaintexts(n_pos, rng=rng)
    p1 = random_plaintexts(n_pos, rng=rng)
    c0_neg = encrypt(p0, ks)
    c1_neg = encrypt(p1, ks)
    feats_neg_base = cipherpair_to_features(c0_neg, c1_neg)
    feats_neg_t = torch.from_numpy(feats_neg_base)
    feats_neg = cipherpair_to_crypto_features(feats_neg_t, feats_neg_t)
    y_neg = np.zeros((n_pos,), dtype=np.float32)

    x = torch.cat([feats_pos, feats_neg], dim=0).numpy()
    y = np.concatenate([y_pos, y_neg], axis=0)

    perm = rng.permutation(n_samples)
    x = x[perm]
    y = y[perm]

    return x, y


def train_crypto(cfg, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    dp = _parse_dp(cfg)
    rounds = int(cfg["rounds_train"])
    seed = int(cfg.get("seed", 12345))
    device = _device_from_cfg(cfg)

    n_train = int(cfg.get("n_train", 10_000_000))
    n_val = int(cfg.get("n_val", 1_000_000))

    train_npz = out_dir / "train_dataset.npz"
    val_npz = out_dir / "val_dataset.npz"

    if train_npz.exists() and val_npz.exists():
        print(f"Loading cached crypto datasets from {out_dir}")
        with np.load(train_npz) as d:
            x_train, y_train = d["x"], d["y"]
        with np.load(val_npz) as d:
            x_val, y_val = d["x"], d["y"]
    else:
        print(f"Crypto-aware training ({rounds} rounds, dp=0x{dp[0]:04x}/0x{dp[1]:04x})")
        print(f"Generating {n_train:,} train + {n_val:,} val samples...")
        x_train, y_train = make_crypto_dataset(n_train, rounds, dp, seed, device)
        x_val, y_val = make_crypto_dataset(n_val, rounds, dp, seed + 1, device)
        np.savez_compressed(train_npz, x=x_train, y=y_train)
        np.savez_compressed(val_npz, x=x_val, y=y_val)
    print(f"  Train features: {x_train.shape}, Val features: {x_val.shape}")

    model_cfg = _model_cfg(cfg)
    model = model_cfg.build().to(device)
    print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Stem type: {'MultiKernel' if model_cfg.multi_kernel_stem else 'Standard'}")
    print(f"  SE blocks: {'Yes' if model_cfg.use_se else 'No'}")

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
    history = {"train_loss": [], "val_loss": [], "lr": []}

    for epoch in range(1, epochs + 1):
        lr = _cyclic_lr(epoch - 1, lr_alpha, lr_beta, lr_cycle_n)
        for pg in optim.param_groups:
            pg["lr"] = lr

        model.train()
        tl, ns = 0.0, 0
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
        vl, ns = 0.0, 0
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

    fig_path = out_dir / "loss_curve.png"
    plt.figure(figsize=(6, 4))
    plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"], label="val")
    plt.xlabel("epoch"); plt.ylabel("loss (MSE)")
    plt.legend(); plt.tight_layout()
    plt.savefig(fig_path, dpi=160); plt.close()

    with (out_dir / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump({
            "best_val_loss": best_val,
            "rounds_train": rounds,
            "dp": [int(dp[0]), int(dp[1])],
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
    out_dir = Path(args.out) if args.out else Path(cfg.get("out_dir", "runs/rr8_crypto"))
    train_crypto(cfg=cfg, out_dir=out_dir)


if __name__ == "__main__":
    main()
