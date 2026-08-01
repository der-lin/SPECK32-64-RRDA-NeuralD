"""Real Differences Experiment (paper Section 5).

Tests whether neural distinguishers exploit features beyond the ciphertext
difference distribution. Half of real ciphertext pairs are blinded by XOR-ing
both ciphertexts with a random K, making the difference distribution identical
between real and random samples. A purely differential distinguisher can do
no better than random guessing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from tqdm import tqdm

from .config import load_config
from .data import cipherpair_to_features
from .models import ModelConfig
from .speck import SpeckInstance, encrypt, expand_key, key_words_from_u64, random_keys_u64, random_plaintexts


def blind_ciphertext(
    c0: np.ndarray,
    c1: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Blind a ciphertext pair with random K (XOR both ciphertexts with K).

    Paper: "a blinding value K was generated uniformly at random...
    This value was bitwise-added to both ciphertexts to produce
    the randomized ciphertext C̃ = (C0 ⊕ K, C1 ⊕ K)."
    """
    k_val = rng.integers(0, 1 << 16, size=2, dtype=np.uint16)
    # Broadcast K across pairs
    c0_blind = c0.copy()
    c1_blind = c1.copy()
    c0_blind[0] = np.uint16(c0[0] ^ k_val[0])
    c0_blind[1] = np.uint16(c0[1] ^ k_val[1])
    c1_blind[0] = np.uint16(c1[0] ^ k_val[0])
    c1_blind[1] = np.uint16(c1[1] ^ k_val[1])
    return c0_blind, c1_blind


def run_real_diff_experiment(
    model: torch.nn.Module,
    n_samples: int,
    rounds: int,
    dp: Tuple[int, int],
    seed: int,
    device: torch.device,
    batch_size: int,
) -> Dict:
    """Run real differences experiment (paper Section 5.2).

    1. Generate n_samples/2 real ciphertext pairs
    2. Randomly select half to blind with random K
    3. Classify all pairs with the neural distinguisher
    4. Report accuracy
    """
    rng = np.random.default_rng(seed)
    inst = SpeckInstance(rounds=rounds)

    n_pos = n_samples // 2
    # Generate real ciphertext pairs
    c0_real, c1_real, _ = inst.encrypt_pairs_from_diff(n=n_pos, dp=dp, rng=rng)

    # Randomly select half for blinding
    blind_mask = rng.random(n_pos) < 0.5
    c0_all = c0_real.copy()
    c1_all = c1_real.copy()
    labels = np.ones(n_pos, dtype=np.float32)  # all "real", some blinded

    for i in range(n_pos):
        if blind_mask[i]:
            c0_pair = c0_all[:, i:i+1]
            c1_pair = c1_all[:, i:i+1]
            c0_b, c1_b = blind_ciphertext(c0_pair, c1_pair, rng)
            c0_all[:, i] = c0_b[:, 0]
            c1_all[:, i] = c1_b[:, 0]
            labels[i] = 0.0  # blinded → "random"

    x = cipherpair_to_features(c0_all, c1_all)  # (n_pos, 4, 16)

    # Evaluate
    model.eval()
    probs = []
    with torch.no_grad():
        t = torch.from_numpy(x).to(device)
        for i in range(0, t.shape[0], batch_size):
            batch = t[i : i + batch_size]
            out = model(batch).detach().cpu().numpy()
            probs.append(out)
    probs = np.concatenate(probs, axis=0)

    yhat = (probs >= 0.5).astype(np.float32)
    acc = float(np.mean((yhat == labels).astype(np.float32)))

    # Also report breakdown
    real_idx = np.where(~blind_mask)[0]
    blind_idx = np.where(blind_mask)[0]

    tpr = float(np.mean(probs[real_idx] >= 0.5))  # correctly classify unblinded as real
    tnr = float(np.mean(probs[blind_idx] < 0.5))  # correctly classify blinded as random

    return {
        "n_samples": n_pos,
        "n_blinded": int(blind_mask.sum()),
        "n_real": int((~blind_mask).sum()),
        "accuracy": acc,
        "tpr": tpr,
        "tnr": tnr,
        "rounds": rounds,
        "dp": [int(dp[0]), int(dp[1])],
    }


def _device_from_cfg(cfg: Dict) -> torch.device:
    d = cfg.get("device", "auto")
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(d))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--n-samples", type=int, default=1000000)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    out_dir = Path(args.out) if args.out else Path(cfg.get("out_dir", "runs/real_diff"))
    out_dir.mkdir(parents=True, exist_ok=True)

    device = _device_from_cfg(cfg)
    batch_size = int(cfg.get("batch_size", 8192))

    # Load model
    ckpt = torch.load(Path(args.ckpt), map_location=device)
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

    dp = cfg.get("dp", [0x0040, 0])
    dp = (int(dp[0]), int(dp[1]))
    rounds = int(cfg["rounds_train"])

    print(f"\nReal Differences Experiment ({rounds}-round distinguisher)...")
    result = run_real_diff_experiment(
        model=model,
        n_samples=args.n_samples,
        rounds=rounds,
        dp=dp,
        seed=int(cfg.get("seed", 12345)) + 8000,
        device=device,
        batch_size=batch_size,
    )
    print(f"  Accuracy: {result['accuracy']:.4f}, TPR: {result['tpr']:.4f}, TNR: {result['tnr']:.4f}")

    # Theoretical bound: 0.5 for purely differential distinguisher
    print(f"  (Purely differential distinguisher would achieve 0.5000)")
    print(f"  Improvement over random: {result['accuracy'] - 0.5:+.4f}")

    out_path = out_dir / "real_diff_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
