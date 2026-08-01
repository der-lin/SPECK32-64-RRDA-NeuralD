"""9-round key recovery attack (paper Section 4.4).

EDUCATIONAL ONLY - NOT FOR PRODUCTION USE.
See speck.py for cryptographic safety notes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from .config import load_config
from .data import stack_and_to_bits
from .models import ModelConfig, SpeckDistinguisher
from .speck import (
    FULL_ROUNDS,
    SpeckInstance,
    WORD_MASK,
    _rol,
    _ror,
    dec_round_broadcast,
    encrypt,
    expand_key,
    key_words_from_u64,
    random_keys_u64,
    random_plaintexts,
)


def _load_model(ckpt_path: Path, device: torch.device) -> SpeckDistinguisher:
    """Load model checkpoint matching the paper architecture."""
    ckpt = torch.load(ckpt_path, map_location=device)
    mc = ckpt.get("model_cfg", {})
    model_cfg = ModelConfig(
        in_channels=int(mc.get("in_channels", 4)),
        channels=int(mc.get("channels", 32)),
        blocks=int(mc.get("blocks", 10)),
        kernel_size=int(mc.get("kernel_size", 3)),
        dropout=float(mc.get("dropout", 0.0)),
    )
    model = model_cfg.build()
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def _parse_dp(cfg: Dict[str, Any]) -> Tuple[int, int]:
    dp = cfg.get("dp", [0x0040, 0])
    if not (isinstance(dp, list) and len(dp) == 2):
        raise ValueError("dp must be a list of two integers")
    return int(dp[0]), int(dp[1])


def _device_from_cfg(cfg: Dict[str, Any]) -> torch.device:
    d = cfg.get("device", "auto")
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(d))


def _words4_to_bits(w0: np.ndarray, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray) -> np.ndarray:
    """Convert 4 word arrays to (n_keys, n_pairs, 4, 16) bit features.

    Delegates to the shared ``stack_and_to_bits`` helper.
    """
    return stack_and_to_bits(w0, w1, w2, w3, axis=2)


def recover_last_round_key(
    model: SpeckDistinguisher,
    c0: np.ndarray,
    c1: np.ndarray,
    device: torch.device,
    key_chunk: int,
    pair_chunk: int,
    infer_batch_size: int,
) -> Tuple[int, np.ndarray]:
    """Recover last round subkey by brute-forcing 2^16 candidates.

    Paper Section 4.4, Eq.3: score combination using log-likelihood ratios.
    The model's forward_logits gives log(p/(1-p)) directly, so summing logits
    is equivalent (up to log/log2 scaling) to Eq.3.

    Returns:
        (best_key, scores_array) - the key with highest score, and all scores
    """
    x0, y0 = c0[0].astype(np.uint16, copy=False), c0[1].astype(np.uint16, copy=False)
    x1, y1 = c1[0].astype(np.uint16, copy=False), c1[1].astype(np.uint16, copy=False)
    n_pairs = x0.shape[0]

    keys = np.arange(0, 1 << 16, dtype=np.uint16)
    scores = np.zeros((keys.shape[0],), dtype=np.float64)

    with torch.no_grad():
        for ks in tqdm(range(0, len(keys), key_chunk), desc="key chunks"):
            ke = min(len(keys), ks + key_chunk)
            k_chunk = keys[ks:ke]
            s_chunk = np.zeros((len(k_chunk),), dtype=np.float64)

            for ps in range(0, n_pairs, pair_chunk):
                pe = min(n_pairs, ps + pair_chunk)
                bx0, by0 = x0[ps:pe], y0[ps:pe]
                bx1, by1 = x1[ps:pe], y1[ps:pe]

                # Partial decryption: (n_keys, n_pairs_slice) word arrays
                dx0, dy0 = dec_round_broadcast(bx0, by0, k_chunk)
                dx1, dy1 = dec_round_broadcast(bx1, by1, k_chunk)

                # Convert to 4x16 bit features: (n_keys, n_pairs_slice, 4, 16)
                feats = _words4_to_bits(dx0, dy0, dx1, dy1)
                nk, np_slice = feats.shape[0], feats.shape[1]
                # Flatten for batch inference: (n_keys * n_pairs_slice, 4, 16)
                flat = feats.reshape(-1, 4, 16)
                t = torch.from_numpy(flat).to(device)

                # Accumulate logits (equivalent to Eq.3 up to log(2) scaling)
                logits_list = []
                for i in range(0, t.shape[0], infer_batch_size):
                    batch = t[i : i + infer_batch_size]
                    out = model.forward_logits(batch).detach().cpu().numpy()
                    logits_list.append(out)
                logits = np.concatenate(logits_list, axis=0).reshape(nk, np_slice)
                # Sum logits across pairs: Σ log(p/(1-p)) (paper Eq.3 uses log2)
                s_chunk += logits.astype(np.float64, copy=False).sum(axis=1)

            scores[ks:ke] = s_chunk

    best_idx = int(np.argmax(scores))
    return int(keys[best_idx]), scores


def run_attack(cfg: Dict[str, Any], out_dir: Path) -> Path:
    """Run 9-round key recovery attack (paper Section 4.4)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dp = _parse_dp(cfg)
    rounds_attack = int(cfg.get("rounds_attack", 9))
    rounds_train = int(cfg.get("rounds_train", 8))
    if rounds_attack != rounds_train + 1:
        raise ValueError("this implementation expects rounds_attack = rounds_train + 1")
    if rounds_attack > FULL_ROUNDS:
        raise ValueError("rounds_attack exceeds full-round SPECK32/64")

    device = _device_from_cfg(cfg)
    ckpt_path = Path(cfg.get("ckpt_path", "runs/rr8/best.pt"))
    model = _load_model(ckpt_path=ckpt_path, device=device)

    n_pairs = int(cfg.get("attack_pairs", 128))
    trials = int(cfg.get("attack_trials", 100))
    seed = int(cfg.get("seed", 12345)) + 1000
    rng = np.random.default_rng(seed)

    key_chunk = int(cfg.get("key_chunk", 256))
    pair_chunk = int(cfg.get("pair_chunk", 1024))
    infer_batch_size = int(cfg.get("infer_batch_size", 65536))

    results: List[Dict[str, Any]] = []
    inst = SpeckInstance(rounds=rounds_attack)
    for t in range(trials):
        # Use a single random key for each trial
        keys_u64 = random_keys_u64(1, rng=rng)
        ks = expand_key(key_words_from_u64(keys_u64), rounds=rounds_attack)
        last_round_key_true = int(np.uint16(ks[-1]).item())

        # Generate plaintext pairs with chosen difference
        p0 = random_plaintexts(n_pairs, rng=rng)
        dx, dy = np.uint16(dp[0]), np.uint16(dp[1])
        p1 = np.stack([np.uint16(p0[0] ^ dx), np.uint16(p0[1] ^ dy)], axis=0)
        c0 = encrypt(p0, ks)
        c1 = encrypt(p1, ks)

        best_key, scores = recover_last_round_key(
            model=model,
            c0=c0,
            c1=c1,
            device=device,
            key_chunk=key_chunk,
            pair_chunk=pair_chunk,
            infer_batch_size=infer_batch_size,
        )

        # Rank of true key: how many keys scored higher
        rank = int((scores > scores[last_round_key_true]).sum())
        results.append(
            {
                "trial": t,
                "n_pairs": n_pairs,
                "true_last_round_key": last_round_key_true,
                "best_key": int(best_key),
                "success": bool(best_key == last_round_key_true),
                "rank": rank,
            }
        )

    summary = {
        "rounds_train": rounds_train,
        "rounds_attack": rounds_attack,
        "dp": [int(dp[0]), int(dp[1])],
        "attack_pairs": n_pairs,
        "trials": trials,
        "success_rate": float(np.mean([1.0 if r["success"] else 0.0 for r in results])),
        "avg_rank": float(np.mean([r["rank"] for r in results])),
        "seed": seed,
        "ckpt_path": str(ckpt_path),
        "results": results,
    }

    out_path = out_dir / "attack_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--ckpt", type=str, default="",
                    help="Override checkpoint path (default: use cfg.ckpt_path)")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    if args.ckpt:
        cfg["ckpt_path"] = args.ckpt
    out_dir = Path(args.out) if args.out else Path(cfg.get("out_dir", "runs/attack"))
    run_attack(cfg=cfg, out_dir=out_dir)


if __name__ == "__main__":
    main()
