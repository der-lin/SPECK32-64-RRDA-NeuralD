"""9-round key recovery attack with crypto-aware distinguisher.

EDUCATIONAL ONLY - NOT FOR PRODUCTION USE.

Adapts the paper Section 4.4 attack for CryptoSpeckDistinguisher models
that use 6 input channels (4 ciphertext words + 2 XOR difference channels).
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
from .models_crypto import CryptoModelConfig
from .speck import (
    FULL_ROUNDS,
    SpeckInstance,
    _rol,
    _ror,
    dec_round_broadcast,
    encrypt,
    expand_key,
    key_words_from_u64,
    random_keys_u64,
    random_plaintexts,
)


def _load_model(ckpt_path: Path, device: torch.device):
    """Load CryptoSpeckDistinguisher checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device)
    mc = ckpt.get("model_cfg", {})
    model_cfg = CryptoModelConfig(
        in_channels=int(mc.get("in_channels", 6)),
        channels=int(mc.get("channels", 32)),
        blocks=int(mc.get("blocks", 1)),
        kernel_size=int(mc.get("kernel_size", 3)),
        dropout=float(mc.get("dropout", 0.0)),
        use_se=bool(mc.get("use_se", True)),
        multi_kernel_stem=bool(mc.get("multi_kernel_stem", True)),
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
    """Convert 4 word arrays to (n_keys, n_pairs, 4, 16) bit features."""
    return stack_and_to_bits(w0, w1, w2, w3, axis=2)


def _add_xor_channels(feats: np.ndarray) -> np.ndarray:
    """Add XOR difference channels to 4-channel bit features.

    Converts (..., 4, 16) to (..., 6, 16) by appending:
      ch4 = ch0 ⊕ ch2  (ΔL = C0_L ⊕ C1_L)
      ch5 = ch1 ⊕ ch3  (ΔR = C0_R ⊕ C1_R)

    The features are binary float32 values, so XOR is computed as
    element-wise inequality.
    """
    ch0, ch1, ch2, ch3 = (
        feats[..., 0, :],
        feats[..., 1, :],
        feats[..., 2, :],
        feats[..., 3, :],
    )
    delta_L = (ch0 != ch2).astype(np.float32)
    delta_R = (ch1 != ch3).astype(np.float32)
    delta_L = np.expand_dims(delta_L, axis=-2)  # (..., 1, 16)
    delta_R = np.expand_dims(delta_R, axis=-2)  # (..., 1, 16)
    return np.concatenate([feats, delta_L, delta_R], axis=-2)


def recover_last_round_key(
    model,
    c0: np.ndarray,
    c1: np.ndarray,
    device: torch.device,
    key_chunk: int,
    pair_chunk: int,
    infer_batch_size: int,
) -> Tuple[int, np.ndarray]:
    """Recover last round subkey by brute-forcing 2^16 candidates.

    Paper Section 4.4, Eq.3: score via summed log-likelihood ratios.
    The model's forward_logits gives log(p/(1-p)) directly.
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

                dx0, dy0 = dec_round_broadcast(bx0, by0, k_chunk)
                dx1, dy1 = dec_round_broadcast(bx1, by1, k_chunk)

                # Base features: (n_keys, n_pairs_slice, 4, 16)
                feats_4 = _words4_to_bits(dx0, dy0, dx1, dy1)
                # Add XOR channels: → (n_keys, n_pairs_slice, 6, 16)
                feats_6 = _add_xor_channels(feats_4)

                nk, np_slice = feats_6.shape[0], feats_6.shape[1]
                flat = feats_6.reshape(-1, 6, 16)
                t = torch.from_numpy(flat).to(device)

                logits_list = []
                for i in range(0, t.shape[0], infer_batch_size):
                    batch = t[i : i + infer_batch_size]
                    out = model.forward_logits(batch).detach().cpu().numpy()
                    logits_list.append(out)
                logits = np.concatenate(logits_list, axis=0).reshape(nk, np_slice)
                s_chunk += logits.astype(np.float64, copy=False).sum(axis=1)

            scores[ks:ke] = s_chunk

    best_idx = int(np.argmax(scores))
    return int(keys[best_idx]), scores


def run_attack(cfg: Dict[str, Any], out_dir: Path, ckpt_path: Path) -> Path:
    """Run 9-round key recovery attack with crypto-aware distinguisher."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dp = _parse_dp(cfg)
    rounds_attack = int(cfg.get("rounds_attack", 9))
    rounds_train = int(cfg.get("rounds_train", 8))
    if rounds_attack != rounds_train + 1:
        raise ValueError("this implementation expects rounds_attack = rounds_train + 1")
    if rounds_attack > FULL_ROUNDS:
        raise ValueError("rounds_attack exceeds full-round SPECK32/64")

    device = _device_from_cfg(cfg)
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
        keys_u64 = random_keys_u64(1, rng=rng)
        ks = expand_key(key_words_from_u64(keys_u64), rounds=rounds_attack)
        last_round_key_true = int(np.uint16(ks[-1]).item())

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
    ap.add_argument("--ckpt", type=str, required=True,
                    help="Path to crypto-aware checkpoint (e.g. runs/rr8_crypto/best.pt)")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    out_dir = Path(args.out) if args.out else Path(cfg.get("out_dir", "runs/rr8_crypto/attack"))
    run_attack(cfg=cfg, out_dir=out_dir, ckpt_path=Path(args.ckpt))


if __name__ == "__main__":
    main()
