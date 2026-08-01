"""Experimental verification of MILP-found differential paths.

EDUCATIONAL ONLY — NOT FOR PRODUCTION USE.

Given a differential path found by MILP, encrypts random plaintext pairs
with the specified input difference and counts how many produce the
predicted output difference.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..speck import (
    SpeckInstance,
    encrypt,
    expand_key,
    key_words_from_u64,
    random_keys_u64,
    random_plaintexts,
)


def verify_differential(
    input_diff: Tuple[int, int],
    expected_output_diff: Tuple[int, int],
    rounds: int,
    n_pairs: int = 1_000_000,
    seed: int = 42,
) -> dict:
    """Empirically verify a differential path by encryption.

    Encrypts n_pairs of (P, P⊕ΔP) for rounds and counts how many
    produce the expected output difference.

    Args:
        input_diff: (Δx, Δy) input XOR difference.
        expected_output_diff: Expected (Δx, Δy) after rounds.
        rounds: Number of SPECK rounds.
        n_pairs: Number of plaintext pairs to test.
        seed: RNG seed for reproducibility.

    Returns:
        Dict with observed probability, expected probability, and stats.
    """
    rng = np.random.default_rng(seed)
    inst = SpeckInstance(rounds=rounds)

    dx_in, dy_in = np.uint16(input_diff[0]), np.uint16(input_diff[1])
    dx_out, dy_out = np.uint16(expected_output_diff[0]), np.uint16(expected_output_diff[1])

    matches = 0
    chunk = 50000
    n_done = 0

    while n_done < n_pairs:
        n_cur = min(chunk, n_pairs - n_done)
        keys_u64 = random_keys_u64(n_cur, rng=rng)
        ks = expand_key(key_words_from_u64(keys_u64), rounds=rounds)
        p0 = random_plaintexts(n_cur, rng=rng)
        p1 = np.stack([np.uint16(p0[0] ^ dx_in), np.uint16(p0[1] ^ dy_in)], axis=0)
        c0 = encrypt(p0, ks)
        c1 = encrypt(p1, ks)

        d_cx = np.uint16(c0[0] ^ c1[0])
        d_cy = np.uint16(c0[1] ^ c1[1])

        match_mask = (d_cx == dx_out) & (d_cy == dy_out)
        matches += int(match_mask.sum())
        n_done += n_cur

    observed_prob = matches / n_pairs

    return {
        "input_diff": (int(input_diff[0]), int(input_diff[1])),
        "expected_output_diff": (int(expected_output_diff[0]), int(expected_output_diff[1])),
        "rounds": rounds,
        "n_pairs_tested": n_pairs,
        "matches": matches,
        "observed_probability": observed_prob,
        "log2_observed_prob": np.log2(observed_prob) if observed_prob > 0 else float("-inf"),
    }


def verify_path(
    path: List[Tuple[int, int]],
    rounds: int,
    n_pairs: int = 200000,
    seed: int = 42,
) -> dict:
    """Verify a complete differential path (all rounds).

    Tests each round's output difference individually.
    """
    results = {}
    for r in range(1, rounds + 1):
        res = verify_differential(
            input_diff=path[0],
            expected_output_diff=path[r],
            rounds=r,
            n_pairs=n_pairs,
            seed=seed + r,
        )
        results[f"round_{r}"] = res

    total_matches = min(
        res["observed_probability"] for res in results.values()
    )
    return {
        "path": [(int(p[0]), int(p[1])) for p in path],
        "rounds": rounds,
        "per_round": results,
        "min_observed_prob": total_matches,
    }
