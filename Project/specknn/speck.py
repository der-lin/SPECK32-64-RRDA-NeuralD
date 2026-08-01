"""SPECK32/64 block cipher implementation.

EDUCATIONAL ONLY - NOT FOR PRODUCTION USE.
This implementation uses NumPy for vectorized cryptanalysis experiments.
NumPy arithmetic is NOT constant-time and must never be used in production
cryptographic code. For production, use constant-time C/ASM through
a vetted library (libsodium, OpenSSL EVP, or the NSA reference C code).

SPECK32/64 parameters (NSA specification):
  Block size: 32 bits (2 × 16-bit words)
  Key size:   64 bits (4 × 16-bit words)
  Rounds:     22
  Alpha:      7 (right rotation in round function)
  Beta:       2 (left rotation in round function)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


WORD_SIZE = 16
WORD_MASK = np.uint16((1 << WORD_SIZE) - 1)
ALPHA = 7
BETA = 2
FULL_ROUNDS = 22


def _rol(x: np.ndarray, r: int) -> np.ndarray:
    x = x.astype(np.uint16, copy=False)
    return np.uint16(((x << r) & WORD_MASK) | (x >> (WORD_SIZE - r)))


def _ror(x: np.ndarray, r: int) -> np.ndarray:
    x = x.astype(np.uint16, copy=False)
    return np.uint16((x >> r) | ((x << (WORD_SIZE - r)) & WORD_MASK))


def _add(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # Use uint16 wrapping arithmetic to avoid overflow warnings.
    # NumPy will warn about scalar overflow in unchecked addition; we handle
    # the modulo reduction explicitly via WORD_MASK.
    return np.uint16((x.astype(np.uint32, copy=False) + y.astype(np.uint32, copy=False)) & WORD_MASK)


def _sub(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # Same uint32 promotion as _add to avoid signed-overflow warnings.
    return np.uint16((x.astype(np.uint32, copy=False) - y.astype(np.uint32, copy=False)) & WORD_MASK)


def _enc_round(x: np.ndarray, y: np.ndarray, k: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = np.uint16(np.bitwise_xor(_add(_ror(x, ALPHA), y), k))
    y = np.uint16(np.bitwise_xor(_rol(y, BETA), x))
    return x, y


def _dec_round(x: np.ndarray, y: np.ndarray, k: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    y = _ror(np.uint16(np.bitwise_xor(y, x)), BETA)
    x = _rol(_sub(np.uint16(np.bitwise_xor(x, k)), y), ALPHA)
    return x, y


def key_words_from_u64(key_u64: np.ndarray) -> np.ndarray:
    """Split a uint64 key into SPECK32/64 key words.

    SPECK32/64 key schedule convention (NSA specification):
    Given a 64-bit key, the four 16-bit words (MSB to LSB) are k3, k2, k1, k0.
    The key schedule initialises: l = [k1, k2, k3],  ks[0] = k0.

    This function returns [k1, k2, k3, k0] for direct use in expand_key().
    """
    key_u64 = np.asarray(key_u64, dtype=np.uint64)
    k0 = np.uint16((key_u64 >> np.uint64(0)) & np.uint64(0xFFFF))
    k1 = np.uint16((key_u64 >> np.uint64(16)) & np.uint64(0xFFFF))
    k2 = np.uint16((key_u64 >> np.uint64(32)) & np.uint64(0xFFFF))
    k3 = np.uint16((key_u64 >> np.uint64(48)) & np.uint64(0xFFFF))
    return np.stack([k1, k2, k3, k0], axis=0)


def expand_key(key_words: np.ndarray, rounds: int) -> np.ndarray:
    if rounds <= 0:
        raise ValueError("rounds must be positive")
    if rounds > FULL_ROUNDS:
        raise ValueError("rounds exceeds full-round SPECK32/64")

    key_words = np.asarray(key_words, dtype=np.uint16)
    if key_words.shape[0] != 4:
        raise ValueError("SPECK32/64 expects 4 key words (64-bit key)")

    l = [key_words[0], key_words[1], key_words[2]]
    ks = [key_words[3]]
    for i in range(rounds - 1):
        li = np.asarray(l[i], dtype=np.uint16)
        ki = np.asarray(ks[i], dtype=np.uint16)
        new_l, new_k = _enc_round(li, ki, np.uint16(i))
        l.append(new_l)
        ks.append(new_k)
    return np.stack(ks, axis=0).astype(np.uint16, copy=False)


def encrypt(p: np.ndarray, round_keys: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.uint16)
    if p.shape[0] != 2:
        raise ValueError("plaintext shape must be (2, N) or (2,)")
    x, y = p[0], p[1]
    for k in np.asarray(round_keys, dtype=np.uint16):
        x, y = _enc_round(x, y, k)
    return np.stack([x, y], axis=0)


def decrypt(c: np.ndarray, round_keys: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.uint16)
    if c.shape[0] != 2:
        raise ValueError("ciphertext shape must be (2, N) or (2,)")
    x, y = c[0], c[1]
    for k in np.asarray(round_keys, dtype=np.uint16)[::-1]:
        x, y = _dec_round(x, y, k)
    return np.stack([x, y], axis=0)


def partial_decrypt_last_round(c: np.ndarray, last_round_key: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.uint16)
    if c.shape[0] != 2:
        raise ValueError("ciphertext shape must be (2, N) or (2,)")
    x, y = c[0], c[1]
    k = np.asarray(last_round_key, dtype=np.uint16)
    x2, y2 = _dec_round(x, y, k)
    return np.stack([x2, y2], axis=0)


def dec_round_broadcast(
    x: np.ndarray, y: np.ndarray, k: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Partial decryption of one SPECK round, broadcasting over key candidates.

    Args:
        x, y: ciphertext words, shape (n_pairs,), uint16
        k: key candidates, shape (n_keys,), uint16

    Returns:
        (x_partial, y_partial): each shape (n_keys, n_pairs), uint16
    """
    x = np.asarray(x, dtype=np.uint16)[None, :]   # (1, n_pairs)
    y = np.asarray(y, dtype=np.uint16)[None, :]   # (1, n_pairs)
    k = np.asarray(k, dtype=np.uint16)[:, None]    # (n_keys, 1)
    y_xor = np.uint16(np.bitwise_xor(y, x))       # (1, n_pairs)
    y2 = _ror(y_xor, BETA)                          # (1, n_pairs)
    x_xor_k = np.bitwise_xor(x, k)                 # (n_keys, n_pairs)
    x_sub = np.uint16((x_xor_k - y2) & WORD_MASK)  # (n_keys, n_pairs)
    x2 = _rol(x_sub, ALPHA)                         # (n_keys, n_pairs)
    y2 = np.broadcast_to(y2, x2.shape)
    return x2, y2


def random_keys_u64(n: int, rng: np.random.Generator) -> np.ndarray:
    # np.iinfo(np.uint64).max gives the correct max for uint64
    return rng.integers(0, int(np.iinfo(np.uint64).max), size=n, dtype=np.uint64, endpoint=True)


def random_plaintexts(n: int, rng: np.random.Generator) -> np.ndarray:
    x = rng.integers(0, 1 << WORD_SIZE, size=n, dtype=np.uint16)
    y = rng.integers(0, 1 << WORD_SIZE, size=n, dtype=np.uint16)
    return np.stack([x, y], axis=0)


@dataclass(frozen=True)
class SpeckInstance:
    rounds: int

    def __post_init__(self) -> None:
        if not (1 <= self.rounds <= FULL_ROUNDS):
            raise ValueError("invalid rounds for SPECK32/64")

    def encrypt_pairs_from_diff(
        self,
        n: int,
        dp: Tuple[int, int],
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        keys_u64 = random_keys_u64(n, rng=rng)
        ks = expand_key(key_words_from_u64(keys_u64), rounds=self.rounds)
        p0 = random_plaintexts(n, rng=rng)
        dx, dy = np.uint16(dp[0]), np.uint16(dp[1])
        p1 = np.stack([np.uint16(p0[0] ^ dx), np.uint16(p0[1] ^ dy)], axis=0)
        c0 = encrypt(p0, ks)
        c1 = encrypt(p1, ks)
        return c0, c1, keys_u64

