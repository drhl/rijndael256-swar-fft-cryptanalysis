"""
ks_inversion.py — Pure-Python + NumPy Single-Round-Key Inversion & Coset Helpers
for Rijndael-256 (Nb=8, Nk=8) and Rijndael-192 (Nb=6, Nk=6).

Zero external dependencies beyond NumPy and common_ciphers.py.
"""
from __future__ import annotations

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_ciphers as cc


def invert_rijndael256_ks_from_single_rk(rk_r: np.ndarray, r: int) -> bytes:
    """
    Invert the Rijndael-256 (Nb=8, Nk=8) key schedule backwards from a SINGLE
    256-bit round key K_r (shape 4x8 uint8) to the exact 256-bit master key K_0.
    """
    w = [[int(rk_r[row, col]) for row in range(4)] for col in range(8)]
    cur_idx = 8 * r
    while cur_idx > 0:
        prev = [[0] * 4 for _ in range(8)]
        for j in range(1, 8):
            temp = list(w[j - 1])
            if j == 4:
                temp = [int(cc.S_AES[b]) for b in temp]
            prev[j] = [w[j][t] ^ temp[t] for t in range(4)]
        temp0 = [int(cc.S_AES[prev[7][(t + 1) % 4]]) for t in range(4)]
        temp0[0] ^= cc.AES_RCON[cur_idx // 8 - 1]
        prev[0] = [w[0][t] ^ temp0[t] for t in range(4)]
        w = prev
        cur_idx -= 8
    return bytes(b for word in w for b in word)


def invert_rijndael192_ks_from_single_rk(rk_r: np.ndarray, r: int) -> bytes:
    """
    Invert the Rijndael-192 (Nb=6, Nk=6) key schedule backwards from a SINGLE
    192-bit round key K_r (shape 4x6 uint8) to the exact 192-bit master key K_0.
    """
    w = [[int(rk_r[row, col]) for row in range(4)] for col in range(6)]
    cur_idx = 6 * r
    while cur_idx > 0:
        prev = [[0] * 4 for _ in range(6)]
        for j in range(1, 6):
            prev[j] = [w[j][t] ^ w[j - 1][t] for t in range(4)]
        temp0 = [int(cc.S_AES[prev[5][(t + 1) % 4]]) for t in range(4)]
        temp0[0] ^= cc.AES_RCON[cur_idx // 6 - 1]
        prev[0] = [w[0][t] ^ temp0[t] for t in range(4)]
        w = prev
        cur_idx -= 6
    return bytes(b for word in w for b in word)


def verify_all() -> None:
    t0 = time.time()
    cc.run_all_official_self_tests(verbose=True)
    rng = np.random.default_rng(20260409)
    offs = cc.RIJNDAEL_SHIFT[8]  # (0, 1, 3, 4)

    print("\n" + "=" * 90)
    print("1. SINGLE-ROUND-KEY -> MASTER-KEY INVERSION (100 KEYS EACH FOR RIJNDAEL-256 & 192)")
    print("=" * 90)
    for r in (6, 7, 8, 14):
        for _ in range(100):
            mk = bytes(rng.integers(0, 256, size=32, dtype=np.uint8).tolist())
            rks = cc.rijndael_expand_key(mk, Nb=8, rounds=r)
            assert invert_rijndael256_ks_from_single_rk(rks[r], r) == mk
    for r in (5, 6, 12):
        for _ in range(100):
            mk = bytes(rng.integers(0, 256, size=24, dtype=np.uint8).tolist())
            rks = cc.rijndael_expand_key(mk, Nb=6, rounds=r)
            assert invert_rijndael192_ks_from_single_rk(rks[r], r) == mk
    print("  PASS: 400/400 Rijndael-256 & 300/300 Rijndael-192 single-RK inversions exact.")

    print("\n" + "=" * 90)
    print("2. THEOREM 2(3) S_128 4-DIAGONAL R1 ISOLATION & 2^96-COSET DECOMPOSITION")
    print("=" * 90)
    C_act = {0, 1, 3, 4}
    C_const = sorted(set(range(8)) - C_act)
    P_act_cells = [(r, (c + offs[r]) % 8) for r in range(4) for c in C_act]
    assert len(set(P_act_cells)) == 16

    mk = bytes(rng.integers(0, 256, size=32, dtype=np.uint8).tolist())
    rks2 = cc.rijndael_expand_key(mk, Nb=8, rounds=2)
    base_pt = rng.integers(0, 256, size=(4, 8), dtype=np.uint8)
    pts = np.tile(base_pt, (10000, 1, 1))
    for (r, c) in P_act_cells:
        pts[:, r, c] = rng.integers(0, 256, size=10000, dtype=np.uint8)
    out1 = cc.rijndael_encrypt_batch(pts, rks2, Nb=8, rounds=1, final_linear=True)
    for c in C_const:
        assert int(np.sum(out1[:, :, c] ^ out1[0:1, :, c])) == 0

    # Verify individual coset: fixing 12 non-diagonal bytes in cols {0,1,3,4} at R2 input
    # stays strictly inside S_128 and isolates ONLY column 0 at R2 output!
    X1_base = cc.rijndael_encrypt_batch(base_pt[None, :, :], rks2, Nb=8, rounds=1, final_linear=True)[0]
    X1_coset = np.tile(X1_base, (512, 1, 1))
    diag0 = {(0, 0), (1, 1), (2, 3), (3, 4)}
    for c in C_act:
        for r in range(4):
            if (r, c) not in diag0:
                X1_coset[:, r, c] = int(rng.integers(0, 256))
    for (r, c) in diag0:
        X1_coset[:, r, c] = rng.integers(0, 256, size=512, dtype=np.uint8)
    P_coset = cc.rijndael_decrypt_batch(X1_coset, rks2, Nb=8, rounds=1, final_linear=True)
    inact_P = [(r, c) for r in range(4) for c in range(8) if (r, c) not in set(P_act_cells)]
    for (r, c) in inact_P:
        assert np.all(P_coset[:, r, c] == base_pt[r, c])
    X2_coset = cc.rijndael_mix_columns(
        cc.rijndael_shift_rows(cc.S_AES[X1_coset], Nb=8, inv=False), inv=False
    ) ^ rks2[2]
    var_cols = [c for c in range(8) if np.any(X2_coset[:, :, c] != X2_coset[0:1, :, c])]
    assert var_cols == [0], f"Expected only col 0 varying in coset, got {var_cols}"
    print(f"  PASS: R1 constant cols {C_const} (0/160,000 diff bytes) + R2 coset isolates col {var_cols} only.")
    print(f"\n[KS INVERSION VERIFICATION DONE in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    verify_all()
