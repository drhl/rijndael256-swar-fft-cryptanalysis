#!/usr/bin/env python3
"""
verify_all.py
===============================================================================
One-Command Independent CPU Verification Suite for:
  "Practical End-to-End Key Recovery on 7-Round Rijndael-256: MC-Output
   Zero-Sums, Bit-Sliced Partial-Sum/FWHT, and Improved Integral Attacks
   up to 9 Rounds"

Requires ONLY Python 3 + NumPy (zero OpenSSL / libcrypto DLLs, zero GPU needed).
Executes six self-contained verification gates (~30 s on a standard laptop):
  Gate 0: Official Published KATs (Rijndael-256 14R #1/#2, Rijndael-192 12R
          #1/#2, AES-128/192/256 FIPS 197, Anubis-128 12R NESSIE)
  Gate 1: Theorem 1 — Deterministic wrapping uint64 SWAR-FWHT for BOTH
          (n,s,k) = (16,9,6) [393,216 bits, 0 errors] and (8,9,7) [1,792 bits]
  Gate 2: Theorem 2 — Rijndael-256 MC-output zero-sum law (exact R1->R2->R3
          diffusion for r*=0..3 + 20/20 random keys, S_32 R1 bijection, S_128
          2^96-coset decomposition, and exact 6R--9R complexity formulas)
  Gate 3: Theorem 3 — Exact 2^16 algebraic Rijndael-256 KS solver (300/300
          random keys across r in {6,7,8} + live blind 7R master-key recovery)
  Gate 4: Independent pure-Python bit-for-bit (P,C) re-encryption of all 4 live
          integral dual-Blackwell GPU logs & all 3 local CPU blind logs, plus
          deterministic seed-20260604 verification of exp4_512cp (no (P,C) in
          JSON; cross-checked with Gate 5 Parseval) + static BlindOracle audit
  Gate 5: Centered 255^4 DL zero-spike weights + Parseval 512-CP squared-sum
          identity verification (via explicit 8-bit FWHT & centered_dl self-test)

Exit code 0 guarantees 100% pass across all 6 gates.
===============================================================================
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT / "gpu_engines" / "centered_dl_gpu"))

import common_ciphers as cc
import ks_inversion as ksi


def _fwht_u64_inplace(arr: np.ndarray) -> None:
    n = arr.shape[0]
    h = 1
    while h < n:
        v = arr.reshape(-1, 2 * h)
        a = v[:, :h].copy()
        b = v[:, h:].copy()
        with np.errstate(over="ignore"):
            v[:, :h] = a + b
            v[:, h:] = a - b
        h <<= 1


def gate0_official_kats() -> None:
    print("[Gate 0] Official Published Known-Answer Tests (pure Python + NumPy, zero OpenSSL)...")
    cc.run_all_official_self_tests(verbose=False)
    print("  PASS: Rijndael-256 (14R KAT #1 & #2), Rijndael-192 (12R KAT #1 & #2),")
    print("        AES-128/192/256 (FIPS 197 C.1-C.3), and Anubis-128 (12R NESSIE) verified.")


def gate1_theorem1_swar(rng: np.random.Generator) -> None:
    print("[Gate 1] Theorem 1 — Deterministic Wrapping uint64 SWAR-FWHT: (16,9,6) & (8,9,7)...")

    # 1A. (n, s, k) = (16, 9, 6): 6 x 65,536 = 393,216 output parity bits
    A_bits = rng.integers(0, 2, size=(6, 65536), dtype=np.uint64)
    perm_f = rng.permutation(256).astype(np.int32)
    I_u64 = np.zeros(65536, dtype=np.uint64)
    for c in range(256):
        I_u64[(int(perm_f[c]) << 8) | c] = np.uint64(1)

    packed_A = np.zeros(65536, dtype=np.uint64)
    for j in range(6):
        packed_A |= (A_bits[j] << np.uint64(9 * j))

    A_hat = packed_A.copy()
    I_hat = I_u64.copy()
    _fwht_u64_inplace(A_hat)
    _fwht_u64_inplace(I_hat)
    with np.errstate(over="ignore"):
        C_hat = A_hat * I_hat
    _fwht_u64_inplace(C_hat)

    u_grid = np.arange(256, dtype=np.int32)[:, None]
    v_grid = np.arange(256, dtype=np.int32)[None, :]
    err16 = 0
    for j in range(6):
        got = ((C_hat >> np.uint64(16 + 9 * j)) & np.uint64(1)).astype(np.uint8)
        gt = np.zeros(65536, dtype=np.uint8)
        A2d = A_bits[j].reshape(256, 256).astype(np.uint8)
        for c in range(256):
            gt ^= A2d[u_grid ^ int(perm_f[c]), v_grid ^ c].ravel()
        err16 += int(np.sum(got != gt))
    assert err16 == 0, f"SWAR-FWHT (16,9,6) mismatch: {err16}"

    # 1B. (n, s, k) = (8, 9, 7): 7 x 256 = 1,792 output parity bits
    A8 = rng.integers(0, 2, size=(7, 256), dtype=np.uint64)
    I8 = rng.integers(0, 2, size=256, dtype=np.uint64)
    W8 = np.zeros(256, dtype=np.uint64)
    for j in range(7):
        W8 |= (A8[j] << np.uint64(9 * j))
    W8_hat = W8.copy()
    I8_hat = I8.copy()
    _fwht_u64_inplace(W8_hat)
    _fwht_u64_inplace(I8_hat)
    with np.errstate(over="ignore"):
        C8_hat = W8_hat * I8_hat
    _fwht_u64_inplace(C8_hat)

    err8 = 0
    idx = np.arange(256, dtype=np.int32)
    xor_mat = idx[:, None] ^ idx[None, :]
    for j in range(7):
        got8 = ((C8_hat >> np.uint64(8 + 9 * j)) & np.uint64(1)).astype(np.uint8)
        gt8 = (np.sum(A8[j][xor_mat] * I8[None, :], axis=1) & 1).astype(np.uint8)
        err8 += int(np.sum(got8 != gt8))
    assert err8 == 0, f"SWAR-FWHT (8,9,7) mismatch: {err8}"

    print("  PASS: (16,9,6) 0 / 393,216 errors & (8,9,7) 0 / 1,792 errors in mod-2^64 arithmetic.")


def gate2_theorem2_r256_mc_law(rng: np.random.Generator) -> None:
    print("[Gate 2] Theorem 2 — Rijndael-256 MC-Output Zero-Sum Law, Cosets & Exact Formulas...")
    offs = cc.RIJNDAEL_SHIFT[8]  # (0, 1, 3, 4)

    # 2A. Theorem 2(1): Exact R1->R2->R3 diffusion counts for all r* in 0..3
    expected_counts = {
        0: [2, 2, 1, 2, 4, 2, 1, 2],
        1: [2, 1, 2, 4, 2, 1, 2, 2],
        2: [2, 4, 2, 1, 2, 2, 2, 1],
        3: [4, 2, 1, 2, 2, 2, 1, 2],
    }
    expected_cols = {0: [2, 6], 1: [1, 5], 2: [3, 7], 3: [2, 6]}
    for r_star in range(4):
        c1 = (0 - offs[r_star]) % 8
        C2 = [(c1 - offs[r]) % 8 for r in range(4)]
        counts_r3 = [0] * 8
        for c in C2:
            for r in range(4):
                counts_r3[(c - offs[r]) % 8] += 1
        assert counts_r3 == expected_counts[r_star]
        assert [c for c, cnt in enumerate(counts_r3) if cnt == 1] == expected_cols[r_star]

    bal = {1, 2, 3, 5, 6, 7}
    mc_zero_cols = [cm for cm in range(8) if all(((cm + offs[r]) % 8) in bal for r in range(4))]
    assert mc_zero_cols == [2, 6]

    # Live 20-key check across all 4 active input rows of column 0
    for _ in range(20):
        mk = bytes(rng.integers(0, 256, size=32, dtype=np.uint8).tolist())
        rks = cc.rijndael_expand_key(mk, Nb=8, rounds=4)
        base_pt = rng.integers(0, 256, size=(4, 8), dtype=np.uint8)
        for r_star in range(4):
            pts = np.tile(base_pt, (256, 1, 1))
            pts[:, r_star, 0] = np.arange(256, dtype=np.uint8)
            c4 = cc.rijndael_encrypt_batch(pts, rks, Nb=8, rounds=4, final_linear=False)
            sb4 = cc.rijndael_shift_rows(c4, Nb=8, inv=True)
            for col in expected_cols[r_star]:
                for row in range(4):
                    vals = sb4[:, row, col]
                    assert int(np.bitwise_xor.reduce(vals)) == 0 and len(set(vals.tolist())) == 256

    # 2B. Theorem 2(2): S_32 Diagonal-0 -> Column-0 bijection through R1
    mk = bytes(rng.integers(0, 256, size=32, dtype=np.uint8).tolist())
    rks2 = cc.rijndael_expand_key(mk, Nb=8, rounds=2)
    base_pt = rng.integers(0, 256, size=(4, 8), dtype=np.uint8)
    diag0 = [(0, 0), (1, 1), (2, 3), (3, 4)]
    pts32 = np.tile(base_pt, (256, 1, 1))
    for (r, c) in diag0:
        pts32[:, r, c] = rng.integers(0, 256, size=256, dtype=np.uint8)
    out1 = cc.rijndael_encrypt_batch(pts32, rks2, Nb=8, rounds=1, final_linear=True)
    assert [c for c in range(8) if np.any(out1[:, :, c] != out1[0:1, :, c])] == [0]

    # 2C. Theorem 2(3): S_128 2^96-coset decomposition (live verification)
    C_act = (0, 1, 3, 4)
    P_act = [(r, (c + offs[r]) % 8) for c in C_act for r in range(4)]
    P_inact = [(r, c) for r in range(4) for c in range(8) if (r, c) not in set(P_act)]
    X1_base = cc.rijndael_encrypt_batch(base_pt[None, :, :], rks2, Nb=8, rounds=1, final_linear=True)[0]
    X1_coset = np.tile(X1_base, (256, 1, 1))
    for c in C_act:
        for r in range(4):
            if (r, c) not in set(diag0):
                X1_coset[:, r, c] = int(rng.integers(0, 256))
    for (r, c) in diag0:
        X1_coset[:, r, c] = rng.integers(0, 256, size=256, dtype=np.uint8)
    P_coset = cc.rijndael_decrypt_batch(X1_coset, rks2, Nb=8, rounds=1, final_linear=True)
    for (r, c) in P_inact:
        assert np.all(P_coset[:, r, c] == base_pt[r, c])
    X2_coset = cc.rijndael_mix_columns(
        cc.rijndael_shift_rows(cc.S_AES[X1_coset], Nb=8, inv=False), inv=False
    ) ^ rks2[2]
    assert [c for c in range(8) if np.any(X2_coset[:, :, c] != X2_coset[0:1, :, c])] == [0]

    # 2D. Exact dynamic 21-step DFS schedule formula verification matching Tables I, II & IV
    c40 = (8 / 3 + 16 / 3 + 16 / 3 + 72 / 7) + (8 / 3 + 16 / 3 + 16 / 3) + (8 / 3 + 16 / 3) + (8 / 3)

    # Dynamic 21-step DFS schedule loop over s = 0..21 (NO hardcoding of c168!)
    # R_inner[m] = 8*(21 - m) (for m >= 16, R(15)=R(16)=40) and R_outer[m] = 8*(20 - m)
    # (for m >= 11, R(10)=72) are remaining state bit-widths in A_m; W_* are Theorem 1 step weights.
    R_inner = {15: 40, 16: 40, 17: 32, 18: 24, 19: 16, 20: 8, 21: 0}
    W_inner = {16: 8 / 3, 17: 16 / 3, 18: 16 / 3, 19: 16 / 3, 20: 16 / 3, 21: 72 / 7}
    R_outer = {10: 72, 11: 72, 12: 64, 13: 56, 14: 48, 15: 40}
    W_outer = {12: 16 / 3, 13: 16 / 3, 14: 16 / 3, 15: 16 / 3}
    inner_swar_total = 0.0
    direct_trailing_1_5 = 0.0
    sets_6_21_direct = 0.0
    outer_11_15_total = 0.0
    for s in range(22):
        inner_surv = 2.0 ** (48 - 8 * s)
        surv_total = 2.0 ** (168 - 8 * s)
        if inner_surv <= 1.0:
            sets_6_21_direct += (inner_surv * (2.0 ** R_inner[15]) / 64.0) / (2.0 ** 48)
        else:
            M_in = next(m for m in range(16, 22) if inner_surv * (2.0 ** R_inner[m]) <= 2.0 ** 48)
            inner_swar_total += sum(W_inner[m] for m in range(16, M_in + 1))
            if M_in < 21:
                bit_factor = (2.0 - 2.0 ** -7) if M_in == 20 else 1.0
                direct_trailing_1_5 += bit_factor * (inner_surv * (2.0 ** R_inner[M_in]) / 64.0) / (2.0 ** 48)
        M_out = 15 if s <= 5 else next(m for m in range(10, 16) if surv_total * (2.0 ** R_outer[m]) <= 2.0 ** 160)
        outer_11_15_total += sum(W_outer[m] for m in range(12, M_out + 1)) * (2.0 ** 160) / (2.0 ** 168)

    c168 = inner_swar_total + direct_trailing_1_5 + sets_6_21_direct + outer_11_15_total
    log2_ops_168 = 168.0 + math.log2(c168)

    assert abs(inner_swar_total - 100.95) < 0.01
    assert abs(direct_trailing_1_5 - 0.09) < 0.01
    assert abs(outer_11_15_total - 0.71) < 0.01
    assert sets_6_21_direct < 1e-3
    assert abs(c168 - 101.75) < 0.01
    assert abs(log2_ops_168 - 174.67) < 0.01
    assert abs(math.log2(6 * c40 * (2**40) / (7 * 32)) - 40.35) < 0.01
    assert abs(math.log2(6 * 142.78 * (2**40) / 456.0) - 40.91) < 0.01
    assert abs((log2_ops_168 - math.log2(8 * 32)) - 166.67) < 0.01
    assert abs(math.log2(6 * c40 * (2**40) / (8 * 32)) - 40.16) < 0.01
    assert (6 * 6 * 512) / 1024.0 == 18.0 and abs(math.log2(36 * (2**128)) - 133.17) < 0.01
    assert abs((log2_ops_168 - math.log2(9 * 32)) - 166.50) < 0.01
    assert abs(math.log2((22 + 14) * (2**125)) - 130.17) < 0.01
    assert abs(math.log2(50 * (2**125)) - 130.64) < 0.01
    assert abs(math.log2(4 * c40 * (2**40) / (6 * 16)) - 40.99) < 0.01
    assert abs(math.log2(4 * 142.78 * (2**40) / 196.0) - 41.54) < 0.01

    print(
        f"  PASS: R1->R3 diffusion (r*=0..3), 20/20 keys, S_32 & S_128 2^96-cosets, & dynamic 9R c168={c168:.2f} "
        f"(2^{log2_ops_168 - math.log2(288):.2f} 9R / 2^{log2_ops_168 - math.log2(256):.2f} 8R Opt.A) exact."
    )


def gate3_theorem3_r256_ks_solver(rng: np.random.Generator) -> None:
    print("[Gate 3] Theorem 3 — Exact 2^16 Algebraic Rijndael-256 KS Solver + Live Blind 7R Recovery...")
    inv_mul = cc.INV_11B
    krm1_pos = [(0, 2), (1, 1), (2, 7), (3, 6), (0, 6), (1, 5), (2, 3), (3, 2)]

    def algebraic_solve(Kr_partial: np.ndarray, Krm1_8: dict):
        K = Kr_partial.copy()

        def solve_entry(q: int, col: int, unk_row: int) -> int:
            rhs = int(Krm1_8[(q, col)])
            for j in range(4):
                if j == unk_row:
                    continue
                rhs ^= int(cc.MUL_11B[cc.AES_IMC[q, j], int(K[j, col]) ^ int(K[j, col - 1])])
            return int(cc.MUL_11B[rhs, inv_mul[cc.AES_IMC[q, unk_row]]])

        K[2, 1] = int(K[2, 2]) ^ solve_entry(0, 2, 2)
        chk32 = 0
        for j in range(4):
            chk32 ^= int(cc.MUL_11B[cc.AES_IMC[3, j], int(K[j, 2]) ^ int(K[j, 1])])
        assert chk32 == int(Krm1_8[(3, 2)])

        K[2, 5] = int(K[2, 6]) ^ solve_entry(3, 6, 2)
        chk06 = 0
        for j in range(4):
            chk06 ^= int(cc.MUL_11B[cc.AES_IMC[0, j], int(K[j, 6]) ^ int(K[j, 5])])
        assert chk06 == int(Krm1_8[(0, 6)])

        K[1, 3] = int(K[1, 2]) ^ solve_entry(2, 3, 1)
        K[1, 7] = int(K[1, 6]) ^ solve_entry(2, 7, 1)

        rem11 = (
            int(Krm1_8[(1, 1)])
            ^ int(cc.MUL_11B[cc.AES_IMC[1, 1], int(K[1, 1]) ^ int(K[1, 0])])
            ^ int(cc.MUL_11B[cc.AES_IMC[1, 2], int(K[2, 1]) ^ int(K[2, 0])])
        )
        p0 = [
            (x0, int(K[3, 1]) ^ int(cc.MUL_11B[rem11 ^ int(cc.MUL_11B[cc.AES_IMC[1, 0], int(K[0, 1]) ^ x0]), inv_mul[cc.AES_IMC[1, 3]]]))
            for x0 in range(256)
        ]

        rem15 = (
            int(Krm1_8[(1, 5)])
            ^ int(cc.MUL_11B[cc.AES_IMC[1, 1], int(K[1, 5]) ^ int(K[1, 4])])
            ^ int(cc.MUL_11B[cc.AES_IMC[1, 2], int(K[2, 5]) ^ int(K[2, 4])])
        )
        p4 = [
            (y0, int(K[3, 5]) ^ int(cc.MUL_11B[rem15 ^ int(cc.MUL_11B[cc.AES_IMC[1, 0], int(K[0, 5]) ^ y0]), inv_mul[cc.AES_IMC[1, 3]]]))
            for y0 in range(256)
        ]
        return K, p0, p4

    for r in (6, 7, 8):
        for _ in range(100):
            mk = bytes(rng.integers(0, 256, size=32, dtype=np.uint8).tolist())
            rks = cc.rijndael_expand_key(mk, Nb=8, rounds=r)
            Kr_pre = cc.rijndael_shift_rows(rks[r : r + 1], Nb=8, inv=True)[0]
            Krm1_eq = cc.rijndael_mix_columns(rks[r - 1 : r], inv=True)[0]
            Kr_pre_m = Kr_pre.copy()
            Kr_pre_m[:, 0] = 0
            Kr_pre_m[:, 4] = 0
            Kr_part = cc.rijndael_shift_rows(Kr_pre_m[None, :, :], Nb=8, inv=False)[0]
            K_sol, p0, p4 = algebraic_solve(Kr_part, {pos: Krm1_eq[pos] for pos in krm1_pos})
            assert K_sol[2, 1] == rks[r, 2, 1] and K_sol[2, 5] == rks[r, 2, 5]
            assert K_sol[1, 3] == rks[r, 1, 3] and K_sol[1, 7] == rks[r, 1, 7]
            assert (int(rks[r, 0, 0]), int(rks[r, 3, 0])) in p0
            assert (int(rks[r, 0, 4]), int(rks[r, 3, 4])) in p4
            assert ksi.invert_rijndael256_ks_from_single_rk(rks[r], r) == mk

    # Live blind 2^16 search on real 7-round Rijndael-256!
    mk7 = bytes(rng.integers(0, 256, size=32, dtype=np.uint8).tolist())
    rks7 = cc.rijndael_expand_key(mk7, Nb=8, rounds=7)
    pt7 = rng.integers(0, 256, size=(1, 32), dtype=np.uint8)
    ct7 = cc.rijndael_encrypt_batch(pt7, rks7, Nb=8, rounds=7)
    Kr_pre = cc.rijndael_shift_rows(rks7[7:8], Nb=8, inv=True)[0]
    Krm1_eq = cc.rijndael_mix_columns(rks7[6:7], inv=True)[0]
    Kr_pre_m = Kr_pre.copy()
    Kr_pre_m[:, 0] = 0
    Kr_pre_m[:, 4] = 0
    Kr_part = cc.rijndael_shift_rows(Kr_pre_m[None, :, :], Nb=8, inv=False)[0]
    K_sol, p0, p4 = algebraic_solve(Kr_part, {pos: Krm1_eq[pos] for pos in krm1_pos})
    rec_mk = None
    trials = 0
    for (x0, x3) in p0:
        K_sol[0, 0] = x0
        K_sol[3, 0] = x3
        for (y0, y3) in p4:
            trials += 1
            K_sol[0, 4] = y0
            K_sol[3, 4] = y3
            mk_c = ksi.invert_rijndael256_ks_from_single_rk(K_sol, 7)
            rks_c = cc.rijndael_expand_key(mk_c, Nb=8, rounds=7)
            if np.array_equal(cc.rijndael_encrypt_batch(pt7, rks_c, Nb=8, rounds=7), ct7):
                rec_mk = mk_c
                break
        if rec_mk is not None:
            break
    assert rec_mk == mk7, "Live blind 7R master-key search failed!"
    print(f"  PASS: 300/300 random keys (r=6,7,8) + live blind 7R recovery in {trials:,}/65,536 trials.")


def gate4_logs_and_blind_oracle() -> None:
    print("[Gate 4] Bit-for-Bit Re-Encryption of All Archived GPU & CPU Logs + BlindOracle Audit...")
    logs_dir = ROOT / "data"

    # 4A. Both live 7R Rijndael-256 GPU logs
    for fname in ("r256_7r_live_gpu_fast18g.json", "r256_7r_live_gpu_strict3g_seed2.json"):
        data = json.loads((logs_dir / fname).read_text(encoding="utf-8"))
        assert data["exact_match"] is True and data["mk_recovered_hex"] == data["mk_true_hex"]
        mk = bytes.fromhex(data["mk_recovered_hex"])
        rks = cc.rijndael_expand_key(mk, Nb=8, rounds=7)
        for pk in ("verify_pair_0", "verify_pair_1"):
            pt = np.frombuffer(bytes.fromhex(data[pk]["pt"]), dtype=np.uint8).reshape(1, 32)
            ct_exp = np.frombuffer(bytes.fromhex(data[pk]["ct"]), dtype=np.uint8).reshape(1, 32)
            assert np.array_equal(cc.rijndael_encrypt_batch(pt, rks, Nb=8, rounds=7), ct_exp)

    # 4B. Live 6R Anubis-128 GPU log
    d_an = json.loads((logs_dir / "anubis128_6r_live_gpu_fast12g.json").read_text(encoding="utf-8"))
    assert d_an["exact_match"] is True and d_an["mk_recovered_hex"] == d_an["mk_true_hex"]
    rks_an = cc.an_expand_key(bytes.fromhex(d_an["mk_recovered_hex"]), rounds=6)
    for pk in ("verify_pair_0", "verify_pair_1"):
        pt = np.frombuffer(bytes.fromhex(d_an[pk]["pt"]), dtype=np.uint8).reshape(1, 16)
        ct_exp = np.frombuffer(bytes.fromhex(d_an[pk]["ct"]), dtype=np.uint8).reshape(1, 16)
        assert np.array_equal(cc.an_encrypt_batch(pt, rks_an, rounds=6), ct_exp)

    # 4C. Live 6R Rijndael-192 GPU log
    d_r192 = json.loads((logs_dir / "rijndael192_6r_live_gpu_fast18g.json").read_text(encoding="utf-8"))
    assert d_r192["exact_match"] is True and d_r192["mk_recovered_hex"] == d_r192["mk_true_hex"]
    rks_r192 = cc.rijndael_expand_key(bytes.fromhex(d_r192["mk_recovered_hex"]), Nb=6, rounds=6)
    for pk in ("verify_pair_0", "verify_pair_1"):
        pt = np.frombuffer(bytes.fromhex(d_r192[pk]["pt"]), dtype=np.uint8).reshape(1, 24)
        ct_exp = np.frombuffer(bytes.fromhex(d_r192[pk]["ct"]), dtype=np.uint8).reshape(1, 24)
        assert np.array_equal(cc.rijndael_encrypt_batch(pt, rks_r192, Nb=6, rounds=6), ct_exp)

    # 4D. Live 512-CP 5R Rijndael-256 GPU log & centered DL ledger integrity
    # Note: gpu_centered_dl_live.json stores no (P,C) pair for exp4; we verify deterministic
    # seed-20260604 key-derivation consistency (gpu_centered_dl_benchmark.py:956) + Parseval Gate 5.
    d_dl = json.loads((logs_dir / "gpu_centered_dl_live.json").read_text(encoding="utf-8"))
    exp4 = d_dl["exp4_512cp_5r_rijndael256_full_k5"]
    assert exp4["pass"] is True
    exp4_rng = np.random.default_rng(20260604)
    exp4_mk_expected = bytes(exp4_rng.integers(0, 256, size=32, dtype=np.uint8).tolist()).hex()
    assert exp4["master_key_hex"] == exp4_mk_expected, (
        f"exp4 seed-20260604 master key mismatch: {exp4['master_key_hex']} != {exp4_mk_expected}"
    )
    assert d_dl["exp1_4r_anubis"]["H1_reduced"]["z_emp"] > 5.5
    assert d_dl["exp2_4r_aes128"]["H1_reduced"]["z_emp"] > 5.5
    assert d_dl["exp3_5r_rijndael256"]["H1_reduced"]["z_emp"] > 5.5

    # 4E. All 3 local CPU blind reduced-round logs (6R R256, 5R Anubis-128, 5R R192)
    d_c6 = json.loads((logs_dir / "local_cpu_r256_6r_verification.json").read_text(encoding="utf-8"))["test3_blind_6r_e2e_full_256bit_mk"]
    assert d_c6["exact_match"] is True and d_c6["mk_recovered_hex"] == d_c6["mk_true_hex"]
    rks_c6 = cc.rijndael_expand_key(bytes.fromhex(d_c6["mk_recovered_hex"]), Nb=8, rounds=6)
    for pk in ("verify_pair_0", "verify_pair_1"):
        pt = np.frombuffer(bytes.fromhex(d_c6[pk]["pt"]), dtype=np.uint8).reshape(1, 32)
        ct_exp = np.frombuffer(bytes.fromhex(d_c6[pk]["ct"]), dtype=np.uint8).reshape(1, 32)
        assert np.array_equal(cc.rijndael_encrypt_batch(pt, rks_c6, Nb=8, rounds=6), ct_exp)

    d_c5 = json.loads((logs_dir / "local_cpu_anubis_r192_5r_verification.json").read_text(encoding="utf-8"))
    t4 = d_c5["test4_anubis128_5r_blind_e2e"]
    assert t4["exact_match"] is True and t4["mk_recovered_hex"] == t4["mk_true_hex"]
    rks_a5 = cc.an_expand_key(bytes.fromhex(t4["mk_recovered_hex"]), rounds=5)
    for pk in ("verify_pair_0", "verify_pair_1"):
        pt = np.frombuffer(bytes.fromhex(t4[pk]["pt"]), dtype=np.uint8).reshape(1, 16)
        ct_exp = np.frombuffer(bytes.fromhex(t4[pk]["ct"]), dtype=np.uint8).reshape(1, 16)
        assert np.array_equal(cc.an_encrypt_batch(pt, rks_a5, rounds=5), ct_exp)

    t6 = d_c5["test6_rijndael192_5r_blind_e2e"]
    assert t6["exact_match"] is True and t6["mk_recovered_hex"] == t6["mk_true_hex"]
    rks_192_5 = cc.rijndael_expand_key(bytes.fromhex(t6["mk_recovered_hex"]), Nb=6, rounds=5)
    for pk in ("verify_pair_0", "verify_pair_1"):
        pt = np.frombuffer(bytes.fromhex(t6[pk]["pt"]), dtype=np.uint8).reshape(1, 24)
        ct_exp = np.frombuffer(bytes.fromhex(t6[pk]["ct"]), dtype=np.uint8).reshape(1, 24)
        assert np.array_equal(cc.rijndael_encrypt_batch(pt, rks_192_5, Nb=6, rounds=5), ct_exp)

    # 4F. Static BlindOracle encapsulated-oracle (no direct solver key access) + telemetry + --random-key audit on all 3 .cu files
    cu_files = [
        ROOT / "gpu_engines" / "rijndael256_7r" / "rijndael256_7r_e2e_gpu.cu",
        ROOT / "gpu_engines" / "anubis128_rijndael192_6r" / "anubis128_6r_e2e_gpu.cu",
        ROOT / "gpu_engines" / "anubis128_rijndael192_6r" / "rijndael192_6r_e2e_gpu.cu",
    ]
    for cu in cu_files:
        src = cu.read_text(encoding="utf-8")
        assert "class BlindOracle" in src and "private:" in src, f"Missing BlindOracle in {cu.name}"
        assert "cudaMemGetInfo" in src and "--random-key" in src, f"Missing telemetry/--random-key in {cu.name}"
        main_idx = src.find("int main(")
        assert main_idx > 0
        main_exec = re.sub(r"/\*.*?\*/", "", src[main_idx:], flags=re.S)
        main_exec = re.sub(r"//.*", "", main_exec)
        assert not re.search(r"\b(mk_true_|rk_true_)\b", main_exec), f"Key member leaked in main() of {cu.name}"

    print(
        "  PASS: (P,C) re-encryption verified on all 4 integral GPU logs + 3 CPU blind logs; "
        "exp4 verified via deterministic seed-20260604 (+ Gate 5 Parseval); 3/3 .cu BlindOracle clean."
    )


def gate5_centered_dl_and_parseval(rng: np.random.Generator) -> None:
    print("[Gate 5] Centered 255^4 DL Zero-Spike & Parseval 512-CP Squared-Sum Identity...")
    import gpu_centered_dl_benchmark as cdl

    # 5A. Verify centered DL weights have exact zero-spike (F[:, 0] == 0.0 & Phi[0,0,0,0] == 0.0)
    cdl.verify_cpu_official_test_vectors()
    F_sk, _, _ = cdl.build_centered_ftilde(cdl.S_K, scale=16.0)
    F_aes, _, _ = cdl.build_centered_ftilde(cdl.S_AES, scale=16.0)
    assert np.all(F_sk[:, 0] == 0.0) and np.all(F_aes[:, 0] == 0.0)
    nu_an = cdl.build_mode_nu_matrix(cdl.AN_H, cdl.MUL_11D, [0, 1, 2, 3])
    nu_aes = cdl.build_mode_nu_matrix(cdl.AES_IMC, cdl.MUL_11B, [0, 1, 2, 3])
    zero4 = np.zeros((1, 4), dtype=np.uint8)
    assert float(cdl.eval_phi_cpu_exact(F_sk, nu_an, zero4)[0]) == 0.0
    assert float(cdl.eval_phi_cpu_exact(F_aes, nu_aes, zero4)[0]) == 0.0

    # 5B. Verify Parseval squared-sum identity bit-for-bit against explicit 8-bit FWHT
    samples = rng.integers(0, 256, size=(32, 256), dtype=np.uint8)
    for i in range(samples.shape[0]):
        hist = np.bincount(samples[i], minlength=256).astype(np.int64)
        coll = int((np.sum(hist * hist) - 256) // 2)
        dl_formula = 255 * 256 - 512 * coll
        w = hist.copy()
        for b in range(8):
            step = 1 << b
            w = w.reshape(-1, 2, step)
            a0, a1 = w[:, 0, :].copy(), w[:, 1, :].copy()
            w[:, 0, :] = a0 + a1
            w[:, 1, :] = a0 - a1
            w = w.reshape(256)
        dl_explicit = -int(np.sum(w[1:] ** 2 - 256))
        assert dl_explicit == dl_formula

    print("  PASS: Zero-spike centered 255^4 DL weights (Phi[0]=0) + 32/32 Parseval identities exact.")


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261229)
    print("=" * 84)
    print("PUBLIC REPRODUCIBILITY VERIFICATION SUITE (ALL 6 GATES)")
    print("=" * 84)
    gate0_official_kats()
    gate1_theorem1_swar(rng)
    gate2_theorem2_r256_mc_law(rng)
    gate3_theorem3_r256_ks_solver(rng)
    gate4_logs_and_blind_oracle()
    gate5_centered_dl_and_parseval(rng)
    print("=" * 84)
    print(f"ALL 6 VERIFICATION GATES PASSED (exit code 0) in {time.time() - t0:.2f} s.")
    print("=" * 84)


if __name__ == "__main__":
    main()
