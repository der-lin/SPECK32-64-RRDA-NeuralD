"""Dataset generation for SPECK32/64 neural distinguisher training.

EDUCATIONAL ONLY - NOT FOR PRODUCTION USE.
See speck.py for cryptographic safety notes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from . import speck


def words_to_bits_matrix(words: np.ndarray) -> np.ndarray:
    """Convert (n, 4) uint16 words to (n, 4, 16) bit matrix.

    Paper: "the wi are directly interpreted as the row-vectors of a 4x16-matrix"
    """
    words = np.asarray(words, dtype=np.uint16)
    if words.ndim != 2 or words.shape[1] != 4:
        raise ValueError("words must be (n, 4)")
    shifts = np.arange(15, -1, -1, dtype=np.uint16)
    # (n, 4, 16)
    bits = np.uint8(((words[:, :, None] >> shifts[None, None, :]) & np.uint16(1)))
    return bits.astype(np.float32, copy=False)


def words_to_bits(words: np.ndarray) -> np.ndarray:
    """Convert uint16 words of shape (..., 4) to bit matrix of shape (..., 4, 16).

    Generalized version of ``words_to_bits_matrix`` that supports arbitrary
    leading dimensions (e.g. (n_keys, n_pairs, 4) for broadcast key recovery).
    """
    words = np.asarray(words, dtype=np.uint16)
    if words.shape[-1] != 4:
        raise ValueError(f"last dimension must be 4, got {words.shape[-1]}")
    shifts = np.arange(15, -1, -1, dtype=np.uint16)
    # Expand words: (..., 4, 1); broadcast shifts: (1,)*(ndim-1) + (1, 16)
    expanded = words[..., None]  # (..., 4, 1)
    shift_shape = (1,) * (words.ndim - 1) + (1, 16)
    bits = np.uint8(((expanded >> shifts.reshape(shift_shape)) & np.uint16(1)))
    return bits.astype(np.float32, copy=False)


def stack_and_to_bits(
    w0: np.ndarray, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray,
    axis: int = -1,
) -> np.ndarray:
    """Stack 4 broadcast-compatible word arrays and convert to bit features.

    Args:
        w0, w1, w2, w3: uint16 arrays of equal broadcast shape.
        axis: axis on which to stack the 4 words (default -2).

    Returns:
        Bit matrix of shape ``(*broadcast_shape, 4, 16)``.
    """
    w = np.stack([w0, w1, w2, w3], axis=axis).astype(np.uint16, copy=False)
    return words_to_bits(w)


def cipherpair_to_features(c0: np.ndarray, c1: np.ndarray) -> np.ndarray:
    """Convert ciphertext pair to 4x16 feature matrix (paper input representation).

    Returns (n, 4, 16) float32 features.
    """
    c0 = np.asarray(c0, dtype=np.uint16)
    c1 = np.asarray(c1, dtype=np.uint16)
    if c0.shape != c1.shape:
        raise ValueError("c0 and c1 must have the same shape")
    if c0.shape[0] != 2:
        raise ValueError("ciphertexts must have shape (2, n)")
    # Stack as 4 words: c0_L, c0_R, c1_L, c1_R
    words = np.stack([c0[0], c0[1], c1[0], c1[1]], axis=1)  # (n, 4)
    return words_to_bits_matrix(words)


@dataclass(frozen=True)
class DatasetMeta:
    rounds: int
    dp: Tuple[int, int]
    n_samples: int
    seed: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "rounds": int(self.rounds),
            "dp": [int(self.dp[0]), int(self.dp[1])],
            "n_samples": int(self.n_samples),
            "seed": int(self.seed),
        }


def make_distinguisher_dataset(
    n_samples: int,
    rounds: int,
    dp: Tuple[int, int],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, DatasetMeta]:
    """Generate training/validation data for the neural distinguisher.

    Paper Section 4.3: positive samples are ciphertext pairs from (P, P xor dp)
    encrypted under the same random key; negative samples are ciphertext pairs
    from two independent random plaintexts encrypted under the same random key.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if n_samples % 2 != 0:
        raise ValueError("n_samples must be even (half positive, half negative)")

    rng = np.random.default_rng(seed)
    inst = speck.SpeckInstance(rounds=rounds)
    n_pos = n_samples // 2

    # Positive samples: plaintext pairs with input difference dp
    c0_pos, c1_pos, _ = inst.encrypt_pairs_from_diff(n=n_pos, dp=dp, rng=rng)
    x_pos = cipherpair_to_features(c0_pos, c1_pos)
    y_pos = np.ones((n_pos,), dtype=np.float32)  # target = 1.0 for MSE

    # Negative samples: independent random plaintext pairs
    keys_u64 = speck.random_keys_u64(n_pos, rng=rng)
    ks = speck.expand_key(speck.key_words_from_u64(keys_u64), rounds=rounds)
    p0 = speck.random_plaintexts(n_pos, rng=rng)
    p1 = speck.random_plaintexts(n_pos, rng=rng)
    c0_neg = speck.encrypt(p0, ks)
    c1_neg = speck.encrypt(p1, ks)
    x_neg = cipherpair_to_features(c0_neg, c1_neg)
    y_neg = np.zeros((n_pos,), dtype=np.float32)  # target = 0.0 for MSE

    x = np.concatenate([x_pos, x_neg], axis=0)
    y = np.concatenate([y_pos, y_neg], axis=0)

    perm = rng.permutation(n_samples)
    x = x[perm]
    y = y[perm]

    meta = DatasetMeta(rounds=rounds, dp=dp, n_samples=n_samples, seed=seed)
    return x, y, meta


def make_multidiff_dataset(
    n_samples: int,
    rounds: int,
    dp_list: List[Tuple[int, int]],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, DatasetMeta]:
    """Generate training data with multiple input differentials.

    For each sample, randomly selects one ΔP from dp_list.
    This trains a "diff-agnostic" distinguisher that learns to recognize
    ciphertext pairs from ANY of the given input differences.

    Args:
        n_samples: Total number of samples (must be even).
        rounds: Number of SPECK encryption rounds.
        dp_list: List of (dx, dy) input differentials to use.
        seed: RNG seed.

    Returns:
        (x, y, meta) — features, labels, metadata.
    """
    if n_samples <= 0 or n_samples % 2 != 0:
        raise ValueError("n_samples must be positive and even")
    n_pos = n_samples // 2
    n_diffs = len(dp_list)
    rng = np.random.default_rng(seed)
    inst = speck.SpeckInstance(rounds=rounds)

    # Positive samples: for each sample, randomly pick one ΔP
    x_pos_chunks = []
    y_pos_chunks = []
    samples_per_diff = n_pos // n_diffs
    remainder = n_pos % n_diffs

    for idx, dp in enumerate(dp_list):
        n_cur = samples_per_diff + (1 if idx < remainder else 0)
        if n_cur == 0:
            continue
        dx, dy = np.uint16(dp[0]), np.uint16(dp[1])
        keys_u64 = speck.random_keys_u64(n_cur, rng=rng)
        ks = speck.expand_key(speck.key_words_from_u64(keys_u64), rounds=rounds)
        p0 = speck.random_plaintexts(n_cur, rng=rng)
        p1 = np.stack([np.uint16(p0[0] ^ dx), np.uint16(p0[1] ^ dy)], axis=0)
        c0 = speck.encrypt(p0, ks)
        c1 = speck.encrypt(p1, ks)
        x_pos_chunks.append(cipherpair_to_features(c0, c1))
        y_pos_chunks.append(np.ones((n_cur,), dtype=np.float32))

    x_pos = np.concatenate(x_pos_chunks, axis=0)
    y_pos = np.concatenate(y_pos_chunks, axis=0)

    # Negative samples: same as before (random independent plaintext pairs)
    keys_u64 = speck.random_keys_u64(n_pos, rng=rng)
    ks = speck.expand_key(speck.key_words_from_u64(keys_u64), rounds=rounds)
    p0 = speck.random_plaintexts(n_pos, rng=rng)
    p1 = speck.random_plaintexts(n_pos, rng=rng)
    c0 = speck.encrypt(p0, ks)
    c1 = speck.encrypt(p1, ks)
    x_neg = cipherpair_to_features(c0, c1)
    y_neg = np.zeros((n_pos,), dtype=np.float32)

    x = np.concatenate([x_pos, x_neg], axis=0)
    y = np.concatenate([y_pos, y_neg], axis=0)
    perm = rng.permutation(n_samples)
    x = x[perm]
    y = y[perm]

    meta = DatasetMeta(rounds=rounds, dp=dp_list[0], n_samples=n_samples, seed=seed)
    return x, y, meta


def save_dataset_npz(path: Path, x: np.ndarray, y: np.ndarray, meta: DatasetMeta) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Save meta fields as individual arrays to avoid pickle (allow_pickle=False safe).
    d = meta.to_dict()
    np.savez_compressed(
        path,
        x=x, y=y,
        meta_rounds=np.array(d["rounds"]),
        meta_dp=np.array(d["dp"]),
        meta_n=np.array(d["n_samples"]),
        meta_seed=np.array(d["seed"]),
    )


def load_dataset_npz(path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    with np.load(path, allow_pickle=False) as f:
        x = f["x"].astype(np.float32, copy=False)
        y = f["y"].astype(np.float32, copy=False)
        meta = {
            "rounds": int(f["meta_rounds"].item()),
            "dp": [int(f["meta_dp"][0].item()), int(f["meta_dp"][1].item())],
            "n_samples": int(f["meta_n"].item()),
            "seed": int(f["meta_seed"].item()),
        }
    return x, y, meta
