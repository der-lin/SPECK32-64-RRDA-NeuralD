"""KeyAveraging: Extend r-round distinguisher to r+1 rounds (paper Algorithm 1).

This module implements the KeyAveraging algorithm from Gohr 2019, which
converts an r-round neural distinguisher into an (r+1)-round distinguisher
by averaging likelihood ratios over all possible last-round subkey candidates.

EDUCATIONAL ONLY - NOT FOR PRODUCTION USE.
See speck.py for cryptographic safety notes.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from .data import stack_and_to_bits
from .speck import (
    WORD_MASK,
    _rol,
    _ror,
    dec_round_broadcast,
)


def _words4_to_bits(w0: np.ndarray, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray) -> np.ndarray:
    """Convert 4 word arrays to (n, 4, 16) bit features.

    Delegates to the shared ``stack_and_to_bits`` helper.
    """
    return stack_and_to_bits(w0, w1, w2, w3, axis=1)


def key_averaging_score(
    model: torch.nn.Module,
    c0: np.ndarray,
    c1: np.ndarray,
    device: torch.device,
    key_chunk: int = 256,
    infer_batch_size: int = 65536,
) -> float:
    """Compute KeyAveraging score for a single ciphertext pair (paper Algorithm 1).

    Given an (r+1)-round ciphertext pair and an r-round distinguisher,
    returns a score in [0, 1] indicating whether the pair is from the
    real distribution.

    Algorithm:
      1. For each subkey candidate k: partially decrypt → (D0[k], D1[k])
      2. Run distinguisher → v_k (probability)
      3. Convert to odds: r_k = v_k / (1 - v_k)
      4. Average odds: r_avg = mean(r_k)
      5. Convert back: v = r_avg / (1 + r_avg)

    Args:
        model: r-round neural distinguisher (outputs sigmoid probabilities)
        c0, c1: ciphertext pairs, shape (2,) uint16
        device: torch device
        key_chunk: number of keys to process at once
        infer_batch_size: batch size for neural network inference

    Returns:
        score in [0, 1] (probability of real distribution)
    """
    x0, y0 = int(np.uint16(c0[0])), int(np.uint16(c0[1]))
    x1, y1 = int(np.uint16(c1[0])), int(np.uint16(c1[1]))

    keys = np.arange(0, 1 << 16, dtype=np.uint16)
    odds_list = []

    with torch.no_grad():
        for ks in range(0, len(keys), key_chunk):
            ke = min(len(keys), ks + key_chunk)
            kc = keys[ks:ke]  # (chunk_size,)

            # Partial decrypt
            dx0, dy0 = dec_round_broadcast(
                np.array([x0], dtype=np.uint16),
                np.array([y0], dtype=np.uint16),
                kc,
            )
            dx1, dy1 = dec_round_broadcast(
                np.array([x1], dtype=np.uint16),
                np.array([y1], dtype=np.uint16),
                kc,
            )
            # Squeeze the single-pair dimension: (chunk_size, 1) -> (chunk_size,)
            dx0, dy0 = dx0[:, 0], dy0[:, 0]
            dx1, dy1 = dx1[:, 0], dy1[:, 0]

            feats = _words4_to_bits(dx0, dy0, dx1, dy1)  # (chunk_size, 4, 16)
            t = torch.from_numpy(feats).to(device)
            # Batch inference to respect infer_batch_size
            chunk_probs = []
            for bi in range(0, t.shape[0], infer_batch_size):
                batch_t = t[bi: bi + infer_batch_size]
                chunk_probs.append(model(batch_t).detach().cpu().numpy())
            probs = np.concatenate(chunk_probs, axis=0)  # (chunk_size,)

            # Convert to odds: v / (1 - v), clamp for numerical stability
            probs = np.clip(probs, 1e-15, 1 - 1e-15)
            odds = probs / (1.0 - probs)
            odds_list.append(odds)

    all_odds = np.concatenate(odds_list, axis=0)
    avg_odds = np.mean(all_odds)
    score = avg_odds / (1.0 + avg_odds)
    return float(score)


def key_averaging_batch(
    model: torch.nn.Module,
    c0: np.ndarray,
    c1: np.ndarray,
    device: torch.device,
    key_chunk: int = 256,
    pair_chunk: int = 64,
    infer_batch_size: int = 65536,
) -> np.ndarray:
    """Batch KeyAveraging for multiple ciphertext pairs.

    Args:
        model: r-round neural distinguisher
        c0, c1: ciphertext pairs, shape (2, n_pairs) uint16
        device: torch device
        key_chunk: keys per iteration
        pair_chunk: pairs per iteration
        infer_batch_size: batch size for neural network

    Returns:
        scores, shape (n_pairs,) in [0, 1]
    """
    x0, y0 = c0[0].astype(np.uint16, copy=False), c0[1].astype(np.uint16, copy=False)
    x1, y1 = c1[0].astype(np.uint16, copy=False), c1[1].astype(np.uint16, copy=False)
    n_pairs = x0.shape[0]
    keys = np.arange(0, 1 << 16, dtype=np.uint16)

    all_scores = np.zeros(n_pairs, dtype=np.float64)

    with torch.no_grad():
        for ks in range(0, len(keys), key_chunk):
            ke = min(len(keys), ks + key_chunk)
            kc = keys[ks:ke]
            pair_odds = np.zeros(n_pairs, dtype=np.float64)

            for ps in range(0, n_pairs, pair_chunk):
                pe = min(n_pairs, ps + pair_chunk)
                bx0, by0 = x0[ps:pe], y0[ps:pe]
                bx1, by1 = x1[ps:pe], y1[ps:pe]

                # Partial decrypt: (n_keys, n_pairs_slice)
                dx0, dy0 = dec_round_broadcast(bx0, by0, kc)
                dx1, dy1 = dec_round_broadcast(bx1, by1, kc)

                nk, np_slice = dx0.shape
                feats = _words4_to_bits(
                    dx0.ravel(), dy0.ravel(), dx1.ravel(), dy1.ravel()
                )  # (nk * np_slice, 4, 16)

                # Process in inference batches
                odds = []
                t = torch.from_numpy(feats).to(device)
                for i in range(0, t.shape[0], infer_batch_size):
                    batch = t[i : i + infer_batch_size]
                    probs = model(batch).detach().cpu().numpy()
                    probs = np.clip(probs, 1e-15, 1 - 1e-15)
                    odds.append(probs / (1.0 - probs))
                odds = np.concatenate(odds, axis=0).reshape(nk, np_slice)
                pair_odds[ps:pe] += odds.sum(axis=0).astype(np.float64, copy=False)

            all_scores += pair_odds

    # Average over keys and convert back to probability
    n_keys = len(keys)
    avg_odds = all_scores / n_keys
    scores = avg_odds / (1.0 + avg_odds)
    return scores.astype(np.float64, copy=False)
