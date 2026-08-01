"""11-round key recovery attack with Bayesian optimization (paper Section 4.5).

This module implements the full 11-round attack from Gohr 2019, including:
- Wrong key response profile computation
- BayesianKeySearch (Algorithm 4)
- UCB-based ciphertext structure selection (Equation 5)
- Neutral bits for structure amplification
- Two-stage key recovery (last subkey then second-to-last)

EDUCATIONAL ONLY - NOT FOR PRODUCTION USE.
See speck.py for cryptographic safety notes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from .config import load_config
from .data import stack_and_to_bits
from .models import ModelConfig
from .speck import (
    FULL_ROUNDS,
    WORD_MASK,
    SpeckInstance,
    _rol,
    _ror,
    dec_round_broadcast,
    encrypt,
    expand_key,
    key_words_from_u64,
    partial_decrypt_last_round,
    random_keys_u64,
    random_plaintexts,
)


# ---------------------------------------------------------------------------
# Wrong key response profile
# ---------------------------------------------------------------------------

def compute_wrong_key_profile(
    model: torch.nn.Module,
    rounds_train: int,
    dp: Tuple[int, int],
    device: torch.device,
    n_samples_per_delta: int = 3000,
    infer_batch_size: int = 65536,
    out_path: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute wrong key response profile (paper Section 4.5).

    For each key difference δ ∈ [0, 2^16), encrypt pairs for (rounds_train+1)
    rounds, decrypt with wrong key k⊕δ, and measure distinguisher response.
    Returns (mu, sigma) arrays of shape (65536,).

    The profile captures the distinguisher's statistical behaviour when the
    input difference Δ has propagated for exactly ``rounds_train`` rounds
    (one round is peeled by partial decryption).

    When attacking R-round SPECK with an r-round distinguisher and a k-round
    initial differential transition, set::

        rounds_train = R - 1 - k

    to ensure the profile is computed at the same propagation depth that the
    distinguisher will see during the attack.

    This is precomputed once and reused across attacks.
    """
    from .data import cipherpair_to_features

    n_deltas = 1 << 16
    mu = np.zeros(n_deltas, dtype=np.float64)
    sigma = np.zeros(n_deltas, dtype=np.float64)

    inst = SpeckInstance(rounds=rounds_train + 1)

    for delta in tqdm(range(n_deltas), desc="wrong key profile"):
        delta_u16 = np.uint16(delta)
        responses = []

        # Generate samples in chunks
        chunk_size = 512
        n_generated = 0
        while n_generated < n_samples_per_delta:
            n_cur = min(chunk_size, n_samples_per_delta - n_generated)
            seed = delta * 10000 + n_generated
            rng = np.random.default_rng(seed)
            keys_u64 = random_keys_u64(n_cur, rng=rng)
            ks = expand_key(key_words_from_u64(keys_u64), rounds=rounds_train + 1)
            p0 = random_plaintexts(n_cur, rng=rng)
            dx, dy = np.uint16(dp[0]), np.uint16(dp[1])
            p1 = np.stack([np.uint16(p0[0] ^ dx), np.uint16(p0[1] ^ dy)], axis=0)
            c0 = encrypt(p0, ks)
            c1 = encrypt(p1, ks)

            # Decrypt last round with wrong key
            wrong_key = np.uint16(np.bitwise_xor(ks[-1], delta_u16))
            c0_pd = partial_decrypt_last_round(c0, wrong_key)
            c1_pd = partial_decrypt_last_round(c1, wrong_key)

            feats = cipherpair_to_features(c0_pd, c1_pd)  # (n, 4, 16)
            t = torch.from_numpy(feats).to(device)
            with torch.no_grad():
                logits = []
                for i in range(0, t.shape[0], infer_batch_size):
                    batch = t[i : i + infer_batch_size]
                    out = model.forward_logits(batch).detach().cpu().numpy()
                    logits.append(out)
                logits = np.concatenate(logits, axis=0)
            responses.append(logits.astype(np.float64, copy=False))
            n_generated += n_cur

        all_resp = np.concatenate(responses, axis=0)[:n_samples_per_delta]
        mu[delta] = np.mean(all_resp)
        sigma[delta] = np.std(all_resp)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, mu=mu, sigma=sigma)

    return mu, sigma


def _words4_to_bits_broadcast(w0: np.ndarray, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray) -> np.ndarray:
    """Convert 4 word arrays from broadcast operation to (n_keys, n_pairs, 4, 16) features.

    Delegates to the shared ``stack_and_to_bits`` helper.
    """
    return stack_and_to_bits(w0, w1, w2, w3, axis=2)


# ---------------------------------------------------------------------------
# BayesianKeySearch (Algorithm 4)
# ---------------------------------------------------------------------------

def bayesian_key_search(
    model: torch.nn.Module,
    c0: np.ndarray,
    c1: np.ndarray,
    mu_profile: np.ndarray,
    sigma_profile: np.ndarray,
    device: torch.device,
    n_candidates: int = 32,
    n_iterations: int = 5,
    infer_batch_size: int = 65536,
) -> List[Tuple[int, float]]:
    """Bayesian optimization for key search (paper Algorithm 4).

    Given a ciphertext structure, iteratively find the most promising
    subkey candidates by minimizing the weighted Euclidean distance
    between observed distinguisher responses and the precomputed
    wrong-key response profile.

    Args:
        model: r-round neural distinguisher
        c0, c1: ciphertext pairs in the structure, shape (2, n_pairs)
        mu_profile: wrong key response mean, shape (65536,)
        sigma_profile: wrong key response std, shape (65536,)
        device: torch device
        n_candidates: number of key candidates per iteration
        n_iterations: number of optimization iterations
        infer_batch_size: batch size for inference

    Returns:
        List of (key, score) tuples from all iterations
    """
    x0, y0 = c0[0].astype(np.uint16, copy=False), c0[1].astype(np.uint16, copy=False)
    x1, y1 = c1[0].astype(np.uint16, copy=False), c1[1].astype(np.uint16, copy=False)
    n_pairs = x0.shape[0]
    n_total_keys = 1 << 16

    # Step 1: Random initial key candidates (reproducible via dedicated RNG)
    rng = np.random.default_rng(42)
    chosen = rng.choice(n_total_keys, size=n_candidates, replace=False)
    all_results: List[Tuple[int, float]] = []
    visited: set = set()

    for iteration in range(n_iterations):
        # Step 4: Decrypt with each candidate key
        observed_means: List[float] = []
        keys_to_try = list(chosen)

        for k_cand in keys_to_try:
            if k_cand in visited:
                # Use cached result
                for (key, score) in all_results:
                    if key == k_cand:
                        observed_means.append(score)
                        break
                continue

            k_arr = np.array([k_cand], dtype=np.uint16)
            dx0, dy0 = dec_round_broadcast(x0, y0, k_arr)
            dx1, dy1 = dec_round_broadcast(x1, y1, k_arr)
            # Squeeze: (1, n_pairs) -> (n_pairs,)
            feats = _words4_to_bits_broadcast(dx0, dy0, dx1, dy1)  # (1, n_pairs, 4, 16)
            feats = feats[0]  # (n_pairs, 4, 16)

            t = torch.from_numpy(feats).to(device)
            with torch.no_grad():
                logits = []
                for i in range(0, t.shape[0], infer_batch_size):
                    batch = t[i : i + infer_batch_size]
                    if hasattr(model, 'forward_logits'):
                        out = model.forward_logits(batch).detach().cpu().numpy()
                    else:
                        probs = model(batch).detach().cpu().numpy()
                        probs = np.clip(probs, 1e-15, 1 - 1e-15)
                        out = np.log(probs / (1.0 - probs))
                    logits.append(out)
                logits = np.concatenate(logits, axis=0)

            # Mean logit score for this key
            mean_score = float(np.mean(logits))
            observed_means.append(mean_score)
            all_results.append((int(k_cand), mean_score))
            visited.add(int(k_cand))

        # Step 10-11: Score all possible keys by weighted distance to profile
        observed_means_arr = np.array(observed_means, dtype=np.float64)
        chosen_arr = np.array(keys_to_try, dtype=np.int32)

        # For each possible key k, compute λ_k = Σ_i (m_i - μ_{k_i⊕k})² / σ²_{k_i⊕k}
        lambdas = np.zeros(n_total_keys, dtype=np.float64)
        for i, (m_i, k_i) in enumerate(zip(observed_means_arr, chosen_arr)):
            delta = np.bitwise_xor(np.arange(n_total_keys, dtype=np.int32), k_i)
            mu_delta = mu_profile[delta]
            sig_delta = sigma_profile[delta]
            sig_delta = np.maximum(sig_delta, 1e-8)  # avoid division by zero
            lambdas += (m_i - mu_delta) ** 2 / (sig_delta ** 2)

        # Step 12: Select n_candidates with smallest λ (excluding visited)
        # Mask already visited
        visited_mask = np.zeros(n_total_keys, dtype=bool)
        for v in visited:
            visited_mask[v] = True
        lambdas[visited_mask] = np.inf

        chosen = np.argsort(lambdas)[:n_candidates]

    return all_results


# ---------------------------------------------------------------------------
# UCB structure selection (Equation 5)
# ---------------------------------------------------------------------------

def ucb_select_structure(
    best_scores: np.ndarray,
    visit_counts: np.ndarray,
    iteration: int,
    alpha: float,
) -> int:
    """Select ciphertext structure using UCB (paper Equation 5).

    s_i = w_max^i + α · sqrt(log2(j) / n_i)

    Args:
        best_scores: best score seen for each structure
        visit_counts: number of times each structure has been visited
        iteration: current iteration number j
        alpha: exploration parameter

    Returns:
        index of selected structure
    """
    # Avoid sqrt of zero or log of zero
    safe_counts = np.maximum(visit_counts, 1)
    ucb = best_scores + alpha * np.sqrt(np.log2(max(2, iteration)) / safe_counts)
    return int(np.argmax(ucb))


# ---------------------------------------------------------------------------
# Neutral bits structure generation
# ---------------------------------------------------------------------------

def generate_structure(
    base_p0: np.ndarray,
    base_p1: np.ndarray,
    neutral_bits: List[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a plaintext structure from a base pair using neutral bits.

    For each neutral bit, flip it in both plaintexts to create new pairs
    that should preserve the differential property.

    Args:
        base_p0, base_p1: base plaintext pair, shape (2,)
        neutral_bits: bit positions that are neutral for the differential

    Returns:
        (p0_struct, p1_struct): shape (2, 2^k) plaintext pairs
    """
    k = len(neutral_bits)
    n_struct = 1 << k
    p0_struct = np.tile(base_p0.reshape(2, 1), (1, n_struct)).copy()
    p1_struct = np.tile(base_p1.reshape(2, 1), (1, n_struct)).copy()

    for j, bit_pos in enumerate(neutral_bits):
        word_idx = bit_pos // 16
        bit_offset = bit_pos % 16
        mask = np.uint16(1 << bit_offset)
        pattern = np.tile(
            np.array([0, 1], dtype=np.uint16).repeat(1 << j),
            1 << (k - j - 1),
        )
        p0_struct[word_idx] ^= (pattern * mask).astype(np.uint16)
        p1_struct[word_idx] ^= (pattern * mask).astype(np.uint16)

    return p0_struct, p1_struct


def apply_initial_differential(
    p0: np.ndarray,
    initial_diff: Tuple[int, int],
) -> np.ndarray:
    """Apply initial difference δ to create plaintext pair."""
    p1 = p0.copy()
    p1[0] ^= np.uint16(initial_diff[0])
    p1[1] ^= np.uint16(initial_diff[1])
    return p1


# ---------------------------------------------------------------------------
# Hamming ball verification search
# ---------------------------------------------------------------------------

def hamming_ball_search(
    model: torch.nn.Module,
    c0: np.ndarray,
    c1: np.ndarray,
    key_guess: int,
    device: torch.device,
    radius: int = 2,
    infer_batch_size: int = 65536,
) -> Tuple[int, float]:
    """Local search in Hamming radius around key guess for refinement."""
    best_key = key_guess
    best_score = -float("inf")

    # Generate all keys within Hamming distance 'radius' of key_guess
    n_keys = 1 << 16
    key_int = int(key_guess)

    # We search within radius 2 of the 16-bit key
    candidates = [key_int]
    for i in range(16):
        candidates.append(key_int ^ (1 << i))
        for j in range(i + 1, 16):
            candidates.append(key_int ^ (1 << i) ^ (1 << j))

    candidates = list(set(candidates))  # deduplicate

    x0, y0 = c0[0].astype(np.uint16, copy=False), c0[1].astype(np.uint16, copy=False)
    x1, y1 = c1[0].astype(np.uint16, copy=False), c1[1].astype(np.uint16, copy=False)

    for k_cand in candidates:
        k_arr = np.array([k_cand], dtype=np.uint16)
        dx0, dy0 = dec_round_broadcast(x0, y0, k_arr)
        dx1, dy1 = dec_round_broadcast(x1, y1, k_arr)
        feats = _words4_to_bits_broadcast(dx0, dy0, dx1, dy1)
        feats = feats[0]

        t = torch.from_numpy(feats).to(device)
        with torch.no_grad():
            logits_list = []
            for i in range(0, t.shape[0], infer_batch_size):
                batch = t[i : i + infer_batch_size]
                if hasattr(model, 'forward_logits'):
                    out = model.forward_logits(batch).detach().cpu().numpy()
                else:
                    probs = model(batch).detach().cpu().numpy()
                    probs = np.clip(probs, 1e-15, 1 - 1e-15)
                    out = np.log(probs / (1.0 - probs))
                logits_list.append(out)
            logits = np.concatenate(logits_list, axis=0)

        score = float(np.mean(logits))
        if score > best_score:
            best_score = score
            best_key = int(k_cand)

    return best_key, best_score


def _peel_and_search_second(
    model_6: torch.nn.Module,
    c0: np.ndarray,
    c1: np.ndarray,
    last_key: int,
    true_second_key: int,
    mu_profile_s2: np.ndarray,
    sigma_profile_s2: np.ndarray,
    device: torch.device,
    bayes_n: int,
    bayes_iter: int,
    infer_batch_size: int = 65536,
) -> Dict[str, Any]:
    """Second-stage: peel last round and recover second-to-last subkey.

    After finding the last-round subkey k_last, use partial_decrypt_last_round
    to strip one round, then run BayesianKeySearch with the 6-round distinguisher
    on the resulting 10-round ciphertexts.
    """
    last_key_arr = np.array([last_key], dtype=np.uint16)
    peeled_c0 = partial_decrypt_last_round(c0, last_key_arr)
    peeled_c1 = partial_decrypt_last_round(c1, last_key_arr)

    results = bayesian_key_search(
        model=model_6,
        c0=peeled_c0,
        c1=peeled_c1,
        mu_profile=mu_profile_s2,
        sigma_profile=sigma_profile_s2,
        device=device,
        n_candidates=bayes_n,
        n_iterations=bayes_iter,
    )

    struct_best = max(results, key=lambda x: x[1])
    # Hamming ball refinement
    refined_key, refined_score = hamming_ball_search(
        model=model_6,
        c0=peeled_c0,
        c1=peeled_c1,
        key_guess=struct_best[0],
        device=device,
        infer_batch_size=infer_batch_size,
    )

    return {
        "second_key_guess": int(refined_key),
        "true_second_key": int(true_second_key),
        "second_key_correct": refined_key == true_second_key,
        "score_second": float(refined_score),
    }


# ---------------------------------------------------------------------------
# Main 11-round attack
# ---------------------------------------------------------------------------

def run_attack11(cfg: Dict[str, Any], out_dir: Path) -> Path:
    """Run 11-round key recovery attack (paper Section 4.5).

    Pipeline:
    1. Precompute wrong key response profiles (or load cached)
    2. Generate ciphertext structures with neutral bits
    3. For each structure: BayesianKeySearch for last subkey
    4. If score > c1: expand to second-to-last subkey recovery
    5. If score > c2: found, verify with hamming ball search
    6. UCB for structure selection

    Returns path to results JSON.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dp = cfg.get("dp", [0x0040, 0])
    dp = (int(dp[0]), int(dp[1]))

    rounds_train_7 = int(cfg.get("rounds_train", 7))
    rounds_attack = 11

    device = torch.device(
        "cuda" if torch.cuda.is_available() and cfg.get("device", "auto") != "cpu"
        else "cpu"
    )

    # Load 7-round distinguisher
    ckpt_path_7 = Path(cfg.get("ckpt_path", "runs/rr7/best.pt"))
    if not ckpt_path_7.exists():
        raise FileNotFoundError(f"7-round checkpoint not found: {ckpt_path_7}")

    ckpt = torch.load(ckpt_path_7, map_location=device)
    mc = ckpt.get("model_cfg", {})
    model_cfg_7 = ModelConfig(
        in_channels=int(mc.get("in_channels", 4)),
        channels=int(mc.get("channels", 32)),
        blocks=int(mc.get("blocks", 1)),
        kernel_size=int(mc.get("kernel_size", 3)),
        dropout=float(mc.get("dropout", 0.0)),
    )
    model_7 = model_cfg_7.build().to(device)
    model_7.load_state_dict(ckpt["model_state_dict"])
    model_7.eval()

    # Load 6-round distinguisher for second stage
    ckpt_path_6_str = cfg.get("ckpt_path_6", "runs/rr6/best.pt")
    if ckpt_path_6_str is None:
        ckpt_path_6_str = "runs/rr6/best.pt"
    ckpt_path_6 = Path(ckpt_path_6_str)
    model_6 = None
    if ckpt_path_6.exists():
        ckpt6 = torch.load(ckpt_path_6, map_location=device)
        mc6 = ckpt6.get("model_cfg", {})
        model_cfg_6 = ModelConfig(
            in_channels=int(mc6.get("in_channels", 4)),
            channels=int(mc6.get("channels", 32)),
            blocks=int(mc6.get("blocks", 10)),
            kernel_size=int(mc6.get("kernel_size", 3)),
            dropout=float(mc6.get("dropout", 0.0)),
        )
        model_6 = model_cfg_6.build().to(device)
        model_6.load_state_dict(ckpt6["model_state_dict"])
        model_6.eval()

    # Attack parameters
    n_structures = int(cfg.get("attack11_structures", 100))
    pairs_per_struct = int(cfg.get("attack11_pairs_per_struct", 64))
    c1 = float(cfg.get("attack11_c1", 0.2))
    c2 = float(cfg.get("attack11_c2", 0.5))
    ucb_alpha = float(cfg.get("attack11_ucb_alpha", 10.0))
    bayes_iter = int(cfg.get("attack11_bayes_iter", 5))
    bayes_n = int(cfg.get("attack11_bayes_n", 32))
    max_iter = int(cfg.get("attack11_max_iter", 500))
    initial_diff = cfg.get("attack11_initial_diff", [0x0211, 0x0a04])
    initial_diff = (int(initial_diff[0]), int(initial_diff[1]))
    neutral_bits_cfg = cfg.get("attack11_neutral_bits", [14, 15, 20, 21, 22, 23])
    neutral_bits = [int(b) for b in neutral_bits_cfg]
    infer_batch_size = int(cfg.get("infer_batch_size", 65536))

    seed = int(cfg.get("seed", 12345)) + 5000
    rng = np.random.default_rng(seed)

    # Load or compute wrong key response profile for Stage 1.
    # 11-round attack: 2r initial diff → Δ, then 9r encryption, peel 1r.
    # Effective propagation from Δ: 11 - 1 - 2 = 8 rounds.
    # NOTE: The 7-round model evaluates 8-round effective states here.
    # This is 1 round beyond training depth — KeyAveraging would bridge this
    # gap but carries a ~2^16 computational cost per pair evaluation.
    # Profile: rounds_train=7 matches model_7's training depth (encrypt 8r, peel 1 → 7r).
    profile_rounds_stage1 = rounds_train_7  # 7 (matches model training depth)
    profile_path = out_dir / "wrong_key_profile_stage1.npz"
    if profile_path.exists():
        data = np.load(profile_path)
        mu_profile_s1 = data["mu"]
        sigma_profile_s1 = data["sigma"]
    else:
        print(f"Computing wrong key response profile for Stage 1 "
              f"(model={rounds_train_7}r, encrypt={rounds_train_7+1}r, peel 1r → {rounds_train_7}r states)...")
        mu_profile_s1, sigma_profile_s1 = compute_wrong_key_profile(
            model=model_7,
            rounds_train=profile_rounds_stage1,
            dp=dp,
            device=device,
            n_samples_per_delta=1000,
            out_path=profile_path,
        )

    # Stage 2 profile (6-round distinguisher, after peeling 2 rounds total).
    # Effective propagation from Δ: 11 - 2 - 2 = 7 rounds.
    # NOTE: Same depth gap as Stage 1 — 6-round model evaluates 7-round effective states.
    # Profile: rounds_train=6 matches model_6's training depth (encrypt 7r, peel 1 → 6r).
    # model_6 is always a 6-round distinguisher (per rr6 config convention).
    profile_rounds_stage2 = 6
    profile_path_7 = out_dir / "wrong_key_profile_stage2.npz"
    if profile_path_7.exists():
        data7 = np.load(profile_path_7)
        mu_profile_s2 = data7["mu"]
        sigma_profile_s2 = data7["sigma"]
    elif model_6 is not None:
        print(f"Computing wrong key response profile for Stage 2 "
              f"(model=6r, encrypt=7r, peel 1r → 6r states)...")
        mu_profile_s2, sigma_profile_s2 = compute_wrong_key_profile(
            model=model_6,
            rounds_train=profile_rounds_stage2,
            dp=dp,
            device=device,
            n_samples_per_delta=1000,
            out_path=profile_path_7,
        )
    else:
        mu_profile_s2 = None
        sigma_profile_s2 = None

    # Generate ciphertext structures
    inst = SpeckInstance(rounds=rounds_attack)
    structures_c0 = []
    structures_c1 = []
    true_last_keys = []
    true_second_keys = []

    for s_idx in range(n_structures):
        # Random key
        keys_u64 = random_keys_u64(1, rng=rng)
        ks = expand_key(key_words_from_u64(keys_u64), rounds=rounds_attack)
        true_last_keys.append(int(np.uint16(ks[-1]).item()))
        true_second_keys.append(int(np.uint16(ks[-2]).item()))

        # Base plaintext pair with initial 2-round differential
        base_p0 = random_plaintexts(1, rng=rng)[:, 0]
        base_p1 = apply_initial_differential(base_p0, initial_diff)

        # Expand with neutral bits if any
        if neutral_bits:
            p0_struct, p1_struct = generate_structure(base_p0, base_p1, neutral_bits)
        else:
            p0_struct = base_p0.reshape(2, 1)
            p1_struct = base_p1.reshape(2, 1)

        # Limit to pairs_per_struct
        n_avail = min(pairs_per_struct, p0_struct.shape[1])
        p0_struct = p0_struct[:, :n_avail]
        p1_struct = p1_struct[:, :n_avail]

        c0_struct = encrypt(p0_struct, ks)
        c1_struct = encrypt(p1_struct, ks)
        structures_c0.append(c0_struct)
        structures_c1.append(c1_struct)

    # Track best per structure for UCB
    best_scores = np.full(n_structures, -float("inf"))
    visit_counts = np.zeros(n_structures, dtype=np.int32)

    # Results tracking
    all_results: List[Dict[str, Any]] = []
    best_overall_key = None
    best_overall_score = -float("inf")

    def _try_structure(s_idx: int) -> Optional[Dict[str, Any]]:
        """BayesianKeySearch on one structure, with optional stage-2 peeling."""
        results = bayesian_key_search(
            model=model_7,
            c0=structures_c0[s_idx],
            c1=structures_c1[s_idx],
            mu_profile=mu_profile_s1,
            sigma_profile=sigma_profile_s1,
            device=device,
            n_candidates=bayes_n,
            n_iterations=bayes_iter,
        )
        visit_counts[s_idx] += 1
        struct_best = max(results, key=lambda x: x[1])
        best_scores[s_idx] = max(best_scores[s_idx], struct_best[1])

        if struct_best[1] <= c1 or model_6 is None:
            return None

        refined_key, refined_score = hamming_ball_search(
            model=model_7,
            c0=structures_c0[s_idx],
            c1=structures_c1[s_idx],
            key_guess=struct_best[0],
            device=device,
        )
        if refined_score <= c2:
            return None

        entry: Dict[str, Any] = {
            "structure": s_idx,
            "last_key_guess": refined_key,
            "true_last_key": true_last_keys[s_idx],
            "last_key_correct": refined_key == true_last_keys[s_idx],
            "score_last": refined_score,
            "best_overall": False,
        }

        if model_6 is not None and mu_profile_s2 is not None:
            stage2 = _peel_and_search_second(
                model_6=model_6,
                c0=structures_c0[s_idx],
                c1=structures_c1[s_idx],
                last_key=refined_key,
                true_second_key=true_second_keys[s_idx],
                mu_profile_s2=mu_profile_s2,
                sigma_profile_s2=sigma_profile_s2,
                device=device,
                bayes_n=bayes_n,
                bayes_iter=bayes_iter,
            )
            entry.update(stage2)

        return entry

    # Phase 1: Try each structure once
    for s_idx in range(n_structures):
        entry = _try_structure(s_idx)
        if entry is not None:
            all_results.append(entry)
            if entry["score_last"] > best_overall_score:
                best_overall_score = entry["score_last"]
                best_overall_key = (entry["last_key_guess"], true_second_keys[s_idx])

    # Phase 2: UCB selection loop
    visited_set = set(range(n_structures))
    for iteration in range(len(visited_set), max_iter):
        s_idx = ucb_select_structure(best_scores, visit_counts, iteration + 1, ucb_alpha)
        entry = _try_structure(s_idx)
        if entry is not None:
            all_results.append(entry)
            if entry["score_last"] > best_overall_score:
                best_overall_score = entry["score_last"]
                best_overall_key = (entry["last_key_guess"], true_second_keys[s_idx])

    # Build summary
    correct_last = sum(1 for r in all_results if r["last_key_correct"])
    correct_second = sum(1 for r in all_results if r.get("second_key_correct", False))
    total_found = len(all_results)

    summary = {
        "rounds_attack": rounds_attack,
        "rounds_train_distinguisher": rounds_train_7,
        "dp": list(dp),
        "initial_diff_2r": list(initial_diff),
        "neutral_bits": neutral_bits,
        "n_structures": n_structures,
        "pairs_per_structure": pairs_per_struct,
        "total_chosen_plaintexts": n_structures * pairs_per_struct,
        "c1_threshold": c1,
        "c2_threshold": c2,
        "results_found": total_found,
        "last_key_correct": correct_last,
        "second_key_correct": correct_second,
        "best_last_key": best_overall_key[0] if best_overall_key else None,
        "best_score": best_overall_score,
        "trials": all_results,
    }

    out_path = out_dir / "attack11_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--profile", type=str, default="",
                    help="Path to precomputed wrong key response profile (.npz)")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    out_dir = Path(args.out) if args.out else Path(cfg.get("out_dir", "runs/attack11"))
    run_attack11(cfg=cfg, out_dir=out_dir)


if __name__ == "__main__":
    main()
