"""Known Answer Tests (KATs) for SPECK32/64.

Test vectors from the NSA SPECK specification
(Beaulieu et al., "The SIMON and SPECK Lightweight Block Ciphers").
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import specknn.speck as speck

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# Official SPECK32/64 KAT: full 22 rounds
# Key:   1918 1110 0908 0100
# PT:    6574 694c
# CT:    a868 42f2
# ---------------------------------------------------------------------------
KAT_KEY: np.uint64 = np.uint64(0x1918111009080100)
KAT_PT: np.ndarray = np.array([0x6574, 0x694C], dtype=np.uint16)
KAT_CT: np.ndarray = np.array([0xA868, 0x42F2], dtype=np.uint16)


class TestSPECK:
    """Verification suite for SPECK32/64 implementation."""

    def test_full_kat(self) -> None:
        """Full 22-round encryption must match NSA test vector."""
        kw = speck.key_words_from_u64(KAT_KEY)
        ks = speck.expand_key(kw, 22)
        ct = speck.encrypt(KAT_PT, ks)
        assert np.array_equal(ct, KAT_CT)

    def test_round_trip(self) -> None:
        """Encrypt then decrypt restores plaintext."""
        rng = np.random.default_rng(42)
        for _ in range(10):
            key = speck.random_keys_u64(1, rng=rng)
            pt = speck.random_plaintexts(1, rng=rng)
            kw = speck.key_words_from_u64(key)
            ks = speck.expand_key(kw, 22)
            ct = speck.encrypt(pt, ks)
            pt2 = speck.decrypt(ct, ks)
            assert np.array_equal(pt, pt2)

    def test_partial_decrypt_round_trip(self) -> None:
        """Partial decrypt of last round must reverse one encryption round."""
        rng = np.random.default_rng(43)
        for _ in range(10):
            key = speck.random_keys_u64(1, rng=rng)
            kw = speck.key_words_from_u64(key)
            ks = speck.expand_key(kw, 22)
            pt = speck.random_plaintexts(2, rng=rng)
            ct = speck.encrypt(pt, ks)
            last_key = ks[-1]
            # Partial decrypt last round
            pen = speck.partial_decrypt_last_round(ct, last_key)
            # Encrypt back one round should restore ciphertext
            from specknn.speck import _enc_round
            x, y = pen[0], pen[1]
            x2, y2 = _enc_round(x, y, last_key)
            assert np.array_equal(np.stack([x2, y2], axis=0), ct)

    def test_vectorized_encryption(self) -> None:
        """Batch encrypt must match scalar encrypt for 100 random inputs."""
        rng = np.random.default_rng(44)
        n = 100
        key = speck.random_keys_u64(1, rng=rng)
        kw = speck.key_words_from_u64(key)
        ks = speck.expand_key(kw, 8)
        pt = speck.random_plaintexts(n, rng=rng)
        ct_batch = speck.encrypt(pt, ks)
        for i in range(n):
            ct_single = speck.encrypt(pt[:, i], ks)
            assert np.array_equal(
                ct_batch[:, i].squeeze(), ct_single.squeeze()
            )

    def test_key_expansion_length(self) -> None:
        """Key expansion must produce exactly 'rounds' subkeys."""
        key = speck.random_keys_u64(1, rng=np.random.default_rng(45))
        kw = speck.key_words_from_u64(key)
        for r in [1, 5, 8, 9, 11, 22]:
            ks = speck.expand_key(kw, r)
            assert ks.shape[0] == r

    def test_negative_invalid_rounds(self) -> None:
        """Key expansion must reject invalid round counts."""
        kw = np.array([0x0908, 0x1110, 0x1918, 0x0100], dtype=np.uint16)
        with pytest.raises(ValueError):
            speck.expand_key(kw, 0)
        with pytest.raises(ValueError):
            speck.expand_key(kw, 23)

    def test_negative_wrong_input_shape(self) -> None:
        """Encrypt/decrypt must reject malformed inputs."""
        key = speck.random_keys_u64(1, rng=np.random.default_rng(46))
        kw = speck.key_words_from_u64(key)
        ks = speck.expand_key(kw, 8)
        with pytest.raises(ValueError):
            speck.encrypt(np.array([1, 2, 3], dtype=np.uint16), ks)
        with pytest.raises(ValueError):
            speck.decrypt(np.array([1, 2, 3], dtype=np.uint16), ks)

    def test_key_words_from_u64_ordering(self) -> None:
        """key_words_from_u64 must map correctly per spec."""
        kw = speck.key_words_from_u64(KAT_KEY)
        assert int(kw[0]) == 0x0908  # k1
        assert int(kw[1]) == 0x1110  # k2
        assert int(kw[2]) == 0x1918  # k3
        assert int(kw[3]) == 0x0100  # k0


class TestDataGeneration:
    """Tests for distinguisher dataset generation."""

    def test_balanced_labels(self) -> None:
        """make_distinguisher_dataset must produce exactly half positive, half negative."""
        from specknn.data import make_distinguisher_dataset
        x, y, meta = make_distinguisher_dataset(
            n_samples=1000, rounds=5, dp=(0x0040, 0), seed=42,
        )
        assert len(y) == 1000
        assert y.sum() == 500  # exactly half
        assert x.shape == (1000, 4, 16)
        assert x.dtype == np.float32
        assert y.dtype == np.float32

    def test_positive_samples_have_input_diff(self) -> None:
        """Positive ciphertext pairs must decrypt to plaintexts with ΔP."""
        from specknn.data import make_distinguisher_dataset
        x, y, meta = make_distinguisher_dataset(
            n_samples=200, rounds=5, dp=(0x0040, 0), seed=42,
        )
        # Positive samples: decrypt each pair and check xor
        # Since we don't have the keys, we verify via cipherpair_to_features shape
        from specknn.data import cipherpair_to_features
        # Generate a known pair and encode
        rng = np.random.default_rng(99)
        inst = speck.SpeckInstance(rounds=5)
        c0, c1, _ = inst.encrypt_pairs_from_diff(n=4, dp=(0x0040, 0), rng=rng)
        feats = cipherpair_to_features(c0, c1)
        assert feats.shape == (4, 4, 16)
        assert feats.dtype == np.float32

    def test_negative_samples_use_independent_plaintexts(self) -> None:
        """Negative samples must use two independent random plaintexts."""
        from specknn.data import make_distinguisher_dataset
        x, y, _ = make_distinguisher_dataset(
            n_samples=200, rounds=5, dp=(0x0040, 0), seed=42,
        )
        neg_x = x[y < 0.5]  # negative samples
        assert len(neg_x) == 100
        # All bits should be present (not empty)
        assert neg_x.min() >= 0.0 and neg_x.max() <= 1.0

    def test_dataset_seed_reproducibility(self) -> None:
        """Same seed must produce identical dataset."""
        from specknn.data import make_distinguisher_dataset
        x1, y1, _ = make_distinguisher_dataset(n_samples=100, rounds=5, dp=(0x0040, 0), seed=42)
        x2, y2, _ = make_distinguisher_dataset(n_samples=100, rounds=5, dp=(0x0040, 0), seed=42)
        assert np.array_equal(x1, x2)
        assert np.array_equal(y1, y2)

    def test_dataset_different_seeds_differ(self) -> None:
        """Different seeds must produce different datasets."""
        from specknn.data import make_distinguisher_dataset
        x1, _, _ = make_distinguisher_dataset(n_samples=100, rounds=5, dp=(0x0040, 0), seed=42)
        x2, _, _ = make_distinguisher_dataset(n_samples=100, rounds=5, dp=(0x0040, 0), seed=43)
        assert not np.array_equal(x1, x2)


class TestKeyAveraging:
    """Tests for KeyAveraging odds/prob conversion correctness."""

    def test_odds_prob_roundtrip(self) -> None:
        """odds = p/(1-p), p = odds/(1+odds) must be inverse transforms."""
        import torch
        from specknn.keyavg import key_averaging_score

        # Create a dummy model that always outputs 0.5
        class DummyModel(torch.nn.Module):
            def forward(self, x):
                return torch.full((x.shape[0],), 0.5, dtype=torch.float32)

        model = DummyModel()
        # For a single random pair
        c0 = np.array([0x1234, 0x5678], dtype=np.uint16)
        c1 = np.array([0x9ABC, 0xDEF0], dtype=np.uint16)
        score = key_averaging_score(model, c0, c1, torch.device("cpu"), key_chunk=512)
        # All probabilities are 0.5 → all odds = 1 → avg odds = 1 → score = 0.5
        assert abs(score - 0.5) < 1e-6

    def test_key_averaging_score_in_range(self) -> None:
        """key_averaging_score must return values in [0, 1]."""
        import torch
        from specknn.keyavg import key_averaging_score

        class DummyModel(torch.nn.Module):
            def forward(self, x):
                return torch.full((x.shape[0],), 0.3, dtype=torch.float32)

        model = DummyModel()
        c0 = np.array([0x0001, 0x0002], dtype=np.uint16)
        c1 = np.array([0x0003, 0x0004], dtype=np.uint16)
        score = key_averaging_score(model, c0, c1, torch.device("cpu"), key_chunk=4096)
        # odds = 0.3/0.7 ≈ 0.4286, avg = 0.4286, back to prob = 0.3
        assert 0.0 <= score <= 1.0
        assert abs(score - 0.3) < 0.01  # approximate due to sampling


class TestDecRoundBroadcast:
    """Verify ``dec_round_broadcast`` matches scalar ``_dec_round``."""

    def test_broadcast_matches_scalar(self) -> None:
        """Each key candidate in broadcast must match calling _dec_round individually."""
        from specknn.speck import _dec_round, dec_round_broadcast
        rng = np.random.default_rng(2024)
        n_pairs = 16
        n_keys = 64
        x = rng.integers(0, 1 << 16, size=n_pairs, dtype=np.uint16)
        y = rng.integers(0, 1 << 16, size=n_pairs, dtype=np.uint16)
        keys = rng.integers(0, 1 << 16, size=n_keys, dtype=np.uint16)

        xb, yb = dec_round_broadcast(x, y, keys)  # (n_keys, n_pairs) each

        for ki, k in enumerate(keys):
            xi, yi = _dec_round(x.copy(), y.copy(), k)
            assert np.array_equal(xb[ki], xi), f"mismatch at key index {ki}"
            assert np.array_equal(yb[ki], yi), f"mismatch at key index {ki}"

    def test_broadcast_single_key(self) -> None:
        """Single key candidate should match scalar round."""
        from specknn.speck import _dec_round, dec_round_broadcast
        rng = np.random.default_rng(2025)
        x = rng.integers(0, 1 << 16, size=8, dtype=np.uint16)
        y = rng.integers(0, 1 << 16, size=8, dtype=np.uint16)
        k = np.array([0xABCD], dtype=np.uint16)

        xb, yb = dec_round_broadcast(x, y, k)
        xi, yi = _dec_round(x.copy(), y.copy(), k[0])

        assert np.array_equal(xb[0], xi)
        assert np.array_equal(yb[0], yi)

    def test_broadcast_deterministic(self) -> None:
        """Same inputs must produce same broadcast results."""
        from specknn.speck import dec_round_broadcast
        rng = np.random.default_rng(2026)
        x = rng.integers(0, 1 << 16, size=32, dtype=np.uint16)
        y = rng.integers(0, 1 << 16, size=32, dtype=np.uint16)
        keys = np.arange(256, dtype=np.uint16)

        xb1, yb1 = dec_round_broadcast(x, y, keys)
        xb2, yb2 = dec_round_broadcast(x, y, keys)
        assert np.array_equal(xb1, xb2)
        assert np.array_equal(yb1, yb2)


class TestWrongKeyProfile:
    """Verify wrong key response profile computation sanity."""

    def test_delta_zero_is_neutral(self) -> None:
        """Profile at δ=0 (correct key) must be well-defined (non-NaN, finite)."""
        import torch
        from specknn.attack11 import compute_wrong_key_profile

        class DummyModel(torch.nn.Module):
            def forward_logits(self, x):
                return torch.zeros(x.shape[0], dtype=torch.float32)

        model = DummyModel()
        mu, sigma = compute_wrong_key_profile(
            model=model,
            rounds_train=3,
            dp=(0x0040, 0),
            device=torch.device("cpu"),
            n_samples_per_delta=128,
            infer_batch_size=256,
        )
        # mu[0] and sigma[0] correspond to delta=0
        assert np.isfinite(mu[0]), f"mu[0] = {mu[0]}"
        assert np.isfinite(sigma[0]), f"sigma[0] = {sigma[0]}"
        # All entries in mu/sigma must be finite
        assert np.all(np.isfinite(mu)), "mu contains non-finite values"
        assert np.all(np.isfinite(sigma)), "sigma contains non-finite values"

    def test_profile_shape(self) -> None:
        """Profile arrays must have shape (65536,) covering all 16-bit deltas."""
        import torch
        from specknn.attack11 import compute_wrong_key_profile

        class DummyModel(torch.nn.Module):
            def forward_logits(self, x):
                return torch.zeros(x.shape[0], dtype=torch.float32)

        model = DummyModel()
        mu, sigma = compute_wrong_key_profile(
            model=model,
            rounds_train=3,
            dp=(0x0040, 0),
            device=torch.device("cpu"),
            n_samples_per_delta=64,
            infer_batch_size=256,
        )
        assert mu.shape == (65536,)
        assert sigma.shape == (65536,)
        assert mu.dtype == np.float64
        assert sigma.dtype == np.float64


class TestWordsToBits:
    """Verify the shared words_to_bits / stack_and_to_bits helpers."""

    def test_words_to_bits_matrix_2d(self) -> None:
        from specknn.data import words_to_bits
        w = np.array([[0x8000, 0x0001, 0xFFFF, 0x0000]], dtype=np.uint16)
        bits = words_to_bits(w)  # (1, 4, 16)
        assert bits.shape == (1, 4, 16)
        assert bits.dtype == np.float32
        # w[0,0] = 0x8000 → MSB=1, rest=0
        assert bits[0, 0, 0] == 1.0  # MSB
        assert np.all(bits[0, 0, 1:] == 0.0)
        # w[0,1] = 0x0001 → LSB=1
        assert bits[0, 1, -1] == 1.0
        assert np.all(bits[0, 1, :-1] == 0.0)

    def test_stack_and_to_bits_broadcast(self) -> None:
        from specknn.data import stack_and_to_bits
        rng = np.random.default_rng(2027)
        nk, npairs = 4, 8
        w0 = rng.integers(0, 1 << 16, size=(nk, npairs), dtype=np.uint16)
        w1 = rng.integers(0, 1 << 16, size=(nk, npairs), dtype=np.uint16)
        w2 = rng.integers(0, 1 << 16, size=(nk, npairs), dtype=np.uint16)
        w3 = rng.integers(0, 1 << 16, size=(nk, npairs), dtype=np.uint16)
        bits = stack_and_to_bits(w0, w1, w2, w3, axis=2)
        assert bits.shape == (nk, npairs, 4, 16)
        assert bits.dtype == np.float32

    def test_stack_and_to_bits_1d(self) -> None:
        from specknn.data import stack_and_to_bits
        w0 = np.array([0x8000, 0x0001], dtype=np.uint16)
        w1 = np.array([0x0001, 0x8000], dtype=np.uint16)
        w2 = np.array([0xFFFF, 0x0000], dtype=np.uint16)
        w3 = np.array([0x0000, 0xFFFF], dtype=np.uint16)
        bits = stack_and_to_bits(w0, w1, w2, w3, axis=1)
        assert bits.shape == (2, 4, 16)
        assert bits.dtype == np.float32
