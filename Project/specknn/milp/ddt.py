"""XOR differential probability for modular addition (mod 2^16).

EDUCATIONAL ONLY — NOT FOR PRODUCTION USE.

Computes the exact XOR differential probability xdp⁺(Δa, Δb → Δz)
for 16-bit modular addition using enumeration of consistent carry chains.

Reference:
  Lipmaa & Moriai, "Efficient Algorithms for Computing Differential
  Properties of Addition", FSE 2001.
"""

from __future__ import annotations

import numpy as np

WORD_SIZE = 16
WORD_MASK = (1 << WORD_SIZE) - 1


def compute_addition_xdp_exact(da: int, db: int, dz: int) -> float:
    """Compute exact xdp⁺(Δa, Δb → Δz) by enumerating consistent carry chains.

    For modular addition z = a ⊞ b (mod 2^16), given XOR differences
    (Δa, Δb, Δz), count the fraction of (a,b) ∈ [0,2^16)^2 such that:
    ((a⊕Δa) ⊞ (b⊕Δb)) ⊕ (a ⊞ b) = Δz

    Uses dynamic programming over the carry chain. At each bit i:
    - Input diff bits: da_i, db_i ∈ {0,1}, sum diff bit: dz_i ∈ {0,1}
    - Carry state: (c, Δc) where c ∈ {0,1} is the carry into bit i,
      Δc ∈ {0,1} is the differential of the carry.
    - Equation: dz_i = da_i ⊕ db_i ⊕ Δc_i (relates sum diff to carry diff)

    The carry state transition (c_i, Δc_i) → (c_{i+1}, Δc_{i+1})
    depends on a_i, b_i (the actual bits of a and b at position i).

    Returns:
        Probability as a float in (0, 1], or 0.0 if impossible.
    """
    da = da & WORD_MASK
    db = db & WORD_MASK
    dz = dz & WORD_MASK

    # DP state: dp[i][c_prev][dc_prev] = count of (a[0..i-1], b[0..i-1]) leading to this state
    # At bit i, we transition based on da[i], db[i], dz[i] and a_i, b_i

    # For each possible carry state (c ∈ {0,1}, Δc ∈ {0,1}) at position i,
    # and each choice of (a_i, b_i) ∈ {0,1}^2,
    # compute next carry state (c_next, Δc_next) and check consistency with dz[i].

    dp = {(0, 0): 1}  # (c, Δc) → count; c[0]=0, Δc[0]=0

    for i in range(WORD_SIZE):
        da_i = (da >> i) & 1
        db_i = (db >> i) & 1
        dz_i = (dz >> i) & 1

        next_dp = {}
        for (c, dc), count in dp.items():
            for a_i in (0, 1):
                for b_i in (0, 1):
                    a2_i = a_i ^ da_i
                    b2_i = b_i ^ db_i

                    # Full adder
                    s1 = a_i ^ b_i ^ c
                    c_next1 = (a_i & b_i) | (a_i & c) | (b_i & c)

                    s2 = a2_i ^ b2_i ^ (c ^ dc)
                    c_next2 = (a2_i & b2_i) | (a2_i & (c ^ dc)) | (b2_i & (c ^ dc))

                    # Observed sum differential
                    observed_dz = s1 ^ s2
                    if observed_dz != dz_i:
                        continue  # Inconsistent with target Δz

                    # Carry differential
                    dc_next = c_next1 ^ c_next2

                    key = (c_next1, dc_next)
                    next_dp[key] = next_dp.get(key, 0) + count

        dp = next_dp
        if not dp:
            return 0.0

    # Total valid count (any carry state at end is acceptable)
    total_valid = sum(dp.values())
    total_possible = 2 ** (2 * WORD_SIZE)  # 2^32 possible (a, b) pairs

    return total_valid / total_possible


def compute_addition_xdp_empirical(
    da: int, db: int, dz: int, n_samples: int = 200_000
) -> float:
    """Estimate xdp⁺(Δa, Δb → Δz) via Monte Carlo (deterministic seed).

    Args:
        da, db, dz: 16-bit XOR differences.
        n_samples: Number of random (a,b) pairs.

    Returns:
        Estimated probability.
    """
    rng = np.random.default_rng(0x53504543)
    a_vals = rng.integers(0, 1 << WORD_SIZE, size=n_samples, dtype=np.uint16)
    b_vals = rng.integers(0, 1 << WORD_SIZE, size=n_samples, dtype=np.uint16)

    a2 = np.uint16(a_vals ^ da)
    b2 = np.uint16(b_vals ^ db)

    z1 = np.uint16((a_vals.astype(np.uint32) + b_vals.astype(np.uint32)) & WORD_MASK)
    z2 = np.uint16((a2.astype(np.uint32) + b2.astype(np.uint32)) & WORD_MASK)
    dz_obs = np.uint16(z1 ^ z2)

    matches = int((dz_obs == dz).sum())
    return matches / n_samples


def compute_path_log2_probability(path: list, rounds: int) -> tuple:
    """Compute exact log2 probability of a differential path.

    For each round's modular addition, compute xdp⁺(Δa, Δb → Δz)
    using the exact DP algorithm. Summations of log2 across rounds.

    Args:
        path: List of (Δx, Δy) tuples for rounds 0..rounds.
        rounds: Number of rounds.

    Returns:
        (total_log2_prob, per_round_log2_probs)
    """
    import math
    ALPHA = 7
    total_log2 = 0.0
    per_round = []

    for r in range(rounds):
        dx_in = path[r][0] & 0xFFFF
        dy_in = path[r][1] & 0xFFFF
        # ROTR 7 of Δx_in
        dx_rot = ((dx_in >> ALPHA) | (dx_in << (WORD_SIZE - ALPHA))) & 0xFFFF
        dz_out = path[r + 1][0] & 0xFFFF  # Δx_{r+1} = addition output

        da = dx_rot
        db = dy_in
        dz = dz_out

        p = compute_addition_xdp_exact(da, db, dz)
        if p <= 0:
            return float("-inf"), per_round + [float("-inf")]

        log2_p = math.log2(p)
        total_log2 += log2_p
        per_round.append(log2_p)

    return total_log2, per_round
