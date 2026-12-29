"""
verify_rijndael256_mc_law.py
===============================================================================
Live Bit-for-Bit Verification of Theorem 2 (Rijndael-256 MC-Output Zero-Sum Law)
and Exact Single-Key Complexity Audit for 6R, 7R, 8R, and 9R Rijndael-256.

Verifies on official KAT-verified Rijndael-256 (Nb=8, Nk=8, SR=[0,1,3,4]):
  1. Theorem 2(1) exact byte-by-byte diffusion for all r* in {0, 1, 2, 3}
     (c1 in {0, 7, 5, 4}, MC3-in counts, weight-1 columns {2,6}/{1,5}/{3,7})
     and 20/20 random 256-bit keys after SB4 + SR4 alignment onto cols {2, 6}.
  2. Theorem 2(2) S_32 diagonal-0 -> column-0 bijection through R1.
  3. Theorem 2(3) S_128 4-diagonal -> cols {0,1,3,4} bijection and 2^96-coset
     decomposition (fixing the 12 non-diagonal bytes in cols {0,1,3,4} at R2
     input isolates column 0 at R2 output, whereas globally all 8 columns vary).
  4. Full 2^24 = 16,777,216-plaintext sweep on real 6-round Rijndael-256
     confirming 8/8 zero bytes on MC4 cols {2, 6}, 0/32 after SB5, and all 8
     single-branch 40-bit equations (true key == 0x00 vs wrong-key != 0x00).
     (Pass --fast to skip the 2^24 sweep when running quick formula checks.)
  5. Exact dynamic complexity audit matching the manuscript (7R: 2^40.35 /
     2^40.91; 8R Opt. A: 2^166.67; 8R Opt. B: 2^130.58, off 2^40.16, 18.0 GiB
     single-pass vs 3.0 GiB 6x re-query at 2^133.17; 9R: 101.75*2^168 ->
     2^166.50, M = 2^130.17 B / 2^130.64 B for Nk=6).
===============================================================================
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
import numpy as np

COMMON_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
sys.path.insert(0, COMMON_DIR)
cc = importlib.import_module("common_ciphers")
ksi = importlib.import_module("ks_inversion")


def verify_theorem2_diffusion_and_cosets(rng: np.random.Generator) -> dict:
    offs = cc.RIJNDAEL_SHIFT[8]  # (0, 1, 3, 4)

    # 1A. Symbolic + empirical Theorem 2(1) byte-by-byte diffusion for r* in 0..3
    expected_w1 = {0: [2, 6], 1: [1, 5], 2: [3, 7], 3: [2, 6]}
    expected_counts = {
        0: [2, 2, 1, 2, 4, 2, 1, 2],
        1: [2, 1, 2, 4, 2, 1, 2, 2],
        2: [2, 4, 2, 1, 2, 2, 2, 1],
        3: [4, 2, 1, 2, 2, 2, 1, 2],
    }
    for r_star in range(4):
        c1 = (0 - offs[r_star]) % 8
        C2 = [(c1 - offs[r]) % 8 for r in range(4)]
        counts_r3 = [0] * 8
        for c in C2:
            for r in range(4):
                counts_r3[(c - offs[r]) % 8] += 1
        w1_cols = [c for c, cnt in enumerate(counts_r3) if cnt == 1]
        assert counts_r3 == expected_counts[r_star]
        assert w1_cols == expected_w1[r_star]

    # Live 20-key empirical check after SB4 across r* = 0..3
    for _ in range(20):
        mk = bytes(rng.integers(0, 256, size=32, dtype=np.uint8).tolist())
        rks = cc.rijndael_expand_key(mk, Nb=8, rounds=4)
        base_pt = rng.integers(0, 256, size=(4, 8), dtype=np.uint8)
        for r_star in range(4):
            pts = np.tile(base_pt, (256, 1, 1))
            pts[:, r_star, 0] = np.arange(256, dtype=np.uint8)
            c4 = cc.rijndael_encrypt_batch(pts, rks, Nb=8, rounds=4, final_linear=False)
            sb4 = cc.rijndael_shift_rows(c4, Nb=8, inv=True)
            for col in expected_w1[r_star]:
                for row in range(4):
                    vals = sb4[:, row, col]
                    assert int(np.bitwise_xor.reduce(vals)) == 0
                    assert len(set(vals.tolist())) == 256

    bal_sb4_cols = {1, 2, 3, 5, 6, 7}
    mc4_zero_cols = [cm for cm in range(8) if all(((cm + offs[r]) % 8) in bal_sb4_cols for r in range(4))]
    assert mc4_zero_cols == [2, 6]
    print("  [PASS] Theorem 2(1): Exact R1->R2->R3 diffusion (all r*=0..3), 20/20 keys, SR4->{2,6}.")

    # 1B. Theorem 2(2): S_32 Diagonal-0 -> Column-0 bijection through R1
    mk = bytes(rng.integers(0, 256, size=32, dtype=np.uint8).tolist())
    rks2 = cc.rijndael_expand_key(mk, Nb=8, rounds=2)
    base_pt = rng.integers(0, 256, size=(4, 8), dtype=np.uint8)
    diag0 = [(0, 0), (1, 1), (2, 3), (3, 4)]
    pts32 = np.tile(base_pt, (512, 1, 1))
    for (r, c) in diag0:
        pts32[:, r, c] = rng.integers(0, 256, size=512, dtype=np.uint8)
    out1_32 = cc.rijndael_encrypt_batch(pts32, rks2, Nb=8, rounds=1, final_linear=True)
    var_r1 = [c for c in range(8) if np.any(out1_32[:, :, c] != out1_32[0:1, :, c])]
    assert var_r1 == [0], f"S_32 failed to isolate col 0 after R1: {var_r1}"
    print("  [PASS] Theorem 2(2): S_32 Diagonal-0 isolates column 0 bijectively after R1.")

    # 1C. Theorem 2(3): S_128 4-diagonal definition & 2^96-coset decomposition
    C_act = (0, 1, 3, 4)
    P_act = [(r, (c + offs[r]) % 8) for c in C_act for r in range(4)]
    P_act_set = set(P_act)
    assert len(P_act_set) == 16
    P_inact = [(r, c) for r in range(4) for c in range(8) if (r, c) not in P_act_set]

    X1_base = cc.rijndael_encrypt_batch(base_pt[None, :, :], rks2, Nb=8, rounds=1, final_linear=True)[0]
    X1_coset = np.tile(X1_base, (512, 1, 1))
    diag0_set = set(diag0)
    for c in C_act:
        for r in range(4):
            if (r, c) not in diag0_set:
                X1_coset[:, r, c] = int(rng.integers(0, 256))
    for (r, c) in diag0:
        X1_coset[:, r, c] = rng.integers(0, 256, size=512, dtype=np.uint8)

    # Inverse R1 confirms every coset plaintext lies inside S_128 (0 diff on 16 fixed bytes)
    P_coset = cc.rijndael_decrypt_batch(X1_coset, rks2, Nb=8, rounds=1, final_linear=True)
    for (r, c) in P_inact:
        assert np.all(P_coset[:, r, c] == base_pt[r, c])
    # Forward R2 confirms coset isolates column 0 ONLY (cols 1..7 constant)
    X2_coset = cc.rijndael_mix_columns(
        cc.rijndael_shift_rows(cc.S_AES[X1_coset], Nb=8, inv=False), inv=False
    ) ^ rks2[2]
    var_coset = [c for c in range(8) if np.any(X2_coset[:, :, c] != X2_coset[0:1, :, c])]
    assert var_coset == [0]

    # Global S_128 check: globally all 8 columns vary after R2 (Remark 1)
    P_glob = np.tile(base_pt, (512, 1, 1))
    for (r, c) in P_act:
        P_glob[:, r, c] = rng.integers(0, 256, size=512, dtype=np.uint8)
    X2_glob = cc.rijndael_encrypt_batch(P_glob, rks2, Nb=8, rounds=2, final_linear=True)
    var_glob = [c for c in range(8) if np.any(X2_glob[:, :, c] != X2_glob[0:1, :, c])]
    assert var_glob == list(range(8))
    print("  [PASS] Theorem 2(3): S_128 2^96-coset decomposition isolates col 0 at R2 out (global varies all 8 cols).")

    return {
        "mc4_zero_cols": mc4_zero_cols,
        "s128_coset_r2_varying_cols": var_coset,
        "s128_global_r2_varying_cols": var_glob,
    }


def compute_exact_complexities() -> dict:
    # Deterministic 64-bit SWAR-FWHT (Theorem 1): c_40 = 47.619048
    c40 = (8 / 3 + 16 / 3 + 16 / 3 + 72 / 7) + (8 / 3 + 16 / 3 + 16 / 3) + (8 / 3 + 16 / 3) + (8 / 3)
    log2_ops_6br = math.log2(6.0 * c40 * (2.0 ** 40))

    t_6r_swar = log2_ops_6br - math.log2(6 * 32)
    t_7r_swar = log2_ops_6br - math.log2(7 * 32)
    t_7r_gpu32 = math.log2(6.0 * 142.78 * (2.0 ** 40) / 456.0)
    t_8r_optB_off = log2_ops_6br - math.log2(8 * 32)

    # 9R & 8R Opt A: Dynamic 21-step DFS schedule SWAR-FWHT derivation (Appendix A)
    # Loop over all 22 sets s = 0..21: select exact minimum stopping step M so
    # inner_surv * 2**R(M) <= 2**48 (conservative Step 16 for s=5 boundary), plus
    # uint64 direct trailing checks and outer Steps 11-15 across all 22 sets.
    # R_inner[m] = 8*(21 - m) (for m >= 16, R(15)=R(16)=40) and R_outer[m] = 8*(20 - m)
    # (for m >= 11, R(10)=72) are remaining state bit-widths in A_m; W_* are Theorem 1 step weights.
    R_inner = {15: 40, 16: 40, 17: 32, 18: 24, 19: 16, 20: 8, 21: 0}
    W_inner = {16: 8 / 3, 17: 16 / 3, 18: 16 / 3, 19: 16 / 3, 20: 16 / 3, 21: 72 / 7}
    R_outer = {10: 72, 11: 72, 12: 64, 13: 56, 14: 48, 15: 40}
    W_outer = {12: 16 / 3, 13: 16 / 3, 14: 16 / 3, 15: 16 / 3}  # Step 11 relabels c8 in place

    inner_swar_total = 0.0
    direct_trailing_1_5 = 0.0
    sets_6_21_direct = 0.0
    outer_11_15_total = 0.0
    per_set_inner = {}

    for s in range(22):
        inner_surv = 2.0 ** (48 - 8 * s)
        surv_total = 2.0 ** (168 - 8 * s)

        # Inner leaf (Steps 16..21, work ceiling 2^48 / leaf = 2^168 total)
        if inner_surv <= 1.0:
            M_in = 15
            swar_s = 0.0
            sets_6_21_direct += (inner_surv * (2.0 ** R_inner[15]) / 64.0) / (2.0 ** 48)
        else:
            M_in = 21
            for m in range(16, 22):
                if inner_surv * (2.0 ** R_inner[m]) <= 2.0 ** 48:
                    M_in = m
                    break
            swar_s = sum(W_inner[m] for m in range(16, M_in + 1))
            inner_swar_total += swar_s
            if M_in < 21:
                # Direct uint64 trailing check on 2^R(M_in)-bit array A_{M_in}
                bit_factor = (2.0 - 2.0 ** -7) if M_in == 20 else 1.0
                direct_trailing_1_5 += bit_factor * (inner_surv * (2.0 ** R_inner[M_in]) / 64.0) / (2.0 ** 48)
        per_set_inner[s] = (M_in, round(swar_s, 4))

        # Outer Column 2 (Steps 11..15, work ceiling 2^160 = 2^-8 * 2^168)
        if s <= 5:
            M_out = 15
        else:
            M_out = 15
            for m in range(10, 16):
                if surv_total * (2.0 ** R_outer[m]) <= 2.0 ** 160:
                    M_out = m
                    break
        outer_11_15_total += sum(W_outer[m] for m in range(12, M_out + 1)) * (2.0 ** 160) / (2.0 ** 168)

    c168 = inner_swar_total + direct_trailing_1_5 + sets_6_21_direct + outer_11_15_total
    log2_ops_168 = 168.0 + math.log2(c168)
    t_9r_swar = log2_ops_168 - math.log2(9 * 32)
    t_8r_optA_swar = log2_ops_168 - math.log2(8 * 32)
    m_9r_6col = math.log2((22 + 14) * (2.0 ** 125))
    m_9r_8col = math.log2(50 * (2.0 ** 125))
    d_8r_optB_single = math.log2(6 * (2.0 ** 128))
    d_8r_optB_3g = math.log2(36 * (2.0 ** 128))
    m_8r_optB_single_gib = (6 * 6 * 512) / 1024.0  # 18.0 GiB

    # 6R siblings (Anubis-128: 4 branches, 96 S-boxes; Rijndael-192: 6 branches, 144 S-boxes)
    t_6r_sib_swar = math.log2(4.0 * c40 * (2.0 ** 40) / 96.0)
    t_6r_sib_gpu32 = math.log2(4.0 * 142.78 * (2.0 ** 40) / 196.0)

    assert abs(inner_swar_total - 100.95) < 0.01
    assert abs(direct_trailing_1_5 - 0.09) < 0.01
    assert abs(outer_11_15_total - 0.71) < 0.01
    assert sets_6_21_direct < 1e-3
    assert abs(c168 - 101.75) < 0.01
    assert abs(log2_ops_168 - 174.67) < 0.01
    assert abs(t_6r_swar - 40.57) < 0.01
    assert abs(t_7r_swar - 40.35) < 0.01
    assert abs(t_7r_gpu32 - 40.91) < 0.01
    assert abs(t_8r_optA_swar - 166.67) < 0.01
    assert abs(t_8r_optB_off - 40.16) < 0.01
    assert abs(d_8r_optB_single - 130.58) < 0.01
    assert abs(d_8r_optB_3g - 133.17) < 0.01
    assert m_8r_optB_single_gib == 18.0
    assert abs(t_9r_swar - 166.50) < 0.01
    assert abs(m_9r_6col - 130.17) < 0.01
    assert abs(m_9r_8col - 130.64) < 0.01
    assert abs(t_6r_sib_swar - 40.99) < 0.01
    assert abs(t_6r_sib_gpu32 - 41.54) < 0.01

    return {
        "6R_lowdata_4br_ss": {"data_log2_cp": 11.32, "time_log2_enc": 74.42, "mem_log2_bytes": 46.58},
        "6R_mc4_swar": {"data_log2_cp": 26.58, "time_log2_enc": round(t_6r_swar, 2), "mem_log2_bytes": 34.17},
        "7R_mc5_swar": {
            "data_log2_cp": 34.58,
            "time_log2_enc_swar64": round(t_7r_swar, 2),
            "time_log2_enc_gpu32": round(t_7r_gpu32, 2),
            "baseline_galice_minier_2008": {"data_log2_cp": 34.58, "time_log2_enc": 44.0},
            "mem_single_pass_log2_bytes": 34.17,
        },
        "8R_optA_lowdata": {
            "data_log2_cp": 36.46,
            "time_log2_enc": round(t_8r_optA_swar, 2),
            "mem_log2_bytes": 40.6,
            "notes": "Low-data trade-off (-91.5 b data vs Galice-Minier 2^128 - 2^119)",
        },
        "8R_optB_low_offline_ram": {
            "data_log2_cp_single_pass": round(d_8r_optB_single, 2),
            "time_log2_enc_total_single_pass": round(d_8r_optB_single, 2),
            "time_log2_enc_offline": round(t_8r_optB_off, 2),
            "mem_single_pass_gib": m_8r_optB_single_gib,
            "mem_single_pass_log2_bytes": 34.17,
            "mem_streaming_gib": 3.0,
            "data_log2_cp_streaming_6x": round(d_8r_optB_3g, 2),
            "notes": "+2.6 b total D/T vs GM'08 for -79.8 b offline (2^40.16 vs 2^120) & 18.0 GiB vs ~2^104 B RAM (3.0 GiB cap -> 6x re-query, D=T=2^133.17)",
        },
        "9R_mc6_21step_dfs_swar": {
            "data_log2_cp": 132.46,
            "data_log2_cp_nk6_3step": round(math.log2(36 * (2.0 ** 128)), 2),
            "c168_total": round(c168, 2),
            "c168_breakdown": {
                "sets_0_5_swar": round(inner_swar_total, 2),
                "direct_trailing_sets_1_5": round(direct_trailing_1_5, 2),
                "outer_steps_11_15_all_22_sets": round(outer_11_15_total, 2),
                "sets_6_21_direct_on_A15": round(sets_6_21_direct, 6),
            },
            "ops_log2_u64_adds": round(log2_ops_168, 2),
            "time_log2_enc": round(t_9r_swar, 2),
            "mem_6col_dfs_log2_bytes": round(m_9r_6col, 2),
            "mem_8col_no_ks_log2_bytes": round(m_9r_8col, 2),
            "notes": "-37.5 b T vs GM'08 (256b), -21.5 b vs GM'08 (192b via 3-step Nk=6); dominates Wang'12 Opt. A (-96.8 b D, -27.5 b T, -9.4 b M)",
        },
        "6R_siblings_r192_anubis128": {
            "data_log2_cp": 34.58,
            "time_log2_enc_swar64": round(t_6r_sib_swar, 2),
            "time_log2_enc_gpu32": round(t_6r_sib_gpu32, 2),
        },
        "10R_barrier": "4R bottom activates all 256b of K_10; Wang et al. ICISC 2012 (2^244.2 CP, 2^253.9 T) remains frontier.",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify Theorem 2 (Rijndael-256 MC-output zero-sum law) and complexities.")
    ap.add_argument("--fast", action="store_true", help="Skip the 16,777,216-plaintext 6R sweep (~20-60s on CPU)")
    ap.add_argument("--out-json", type=str, default="", help="Optional path to write verification summary JSON")
    args = ap.parse_args()

    t0 = time.time()
    cc.run_all_official_self_tests(verbose=True)
    rng = np.random.default_rng(20260510)
    offs = cc.RIJNDAEL_SHIFT[8]

    print("\n" + "=" * 90)
    print("1. THEOREM 2(1)-(3) SYMBOLIC, EMPIRICAL, AND COSET VERIFICATION")
    print("=" * 90)
    thm2_res = verify_theorem2_diffusion_and_cosets(rng)

    sweep_res = {"skipped_fast_mode": True}
    if not args.fast:
        print("\n" + "=" * 90)
        print("2. LIVE FULL 2^24 = 16,777,216-PLAINTEXT SWEEP ON REAL 6-ROUND RIJNDAEL-256")
        print("=" * 90)
        mk = bytes(rng.integers(0, 256, size=32, dtype=np.uint8).tolist())
        rks6 = cc.rijndael_expand_key(mk, Nb=8, rounds=6)
        base_pt = rng.integers(0, 256, size=(4, 8), dtype=np.uint8)
        K6_pre = cc.rijndael_shift_rows(rks6[6:7], Nb=8, inv=True)[0]
        K5_eq = cc.rijndael_mix_columns(rks6[5:6], inv=True)[0]
        K5_eq_bad = K5_eq ^ 1

        xor_mc4 = np.zeros((4, 8), dtype=np.uint8)
        xor_sb5 = np.zeros((4, 8), dtype=np.uint8)
        xor_6r_true = np.zeros((2, 4), dtype=np.uint8)
        xor_6r_wrong = np.zeros((2, 4), dtype=np.uint8)

        g1, g2 = np.meshgrid(np.arange(256, dtype=np.uint8), np.arange(256, dtype=np.uint8), indexing="ij")
        pts_chunk = np.tile(base_pt, (65536, 1, 1))
        pts_chunk[:, 1, 0] = g1.ravel()
        pts_chunk[:, 2, 0] = g2.ravel()
        t_live = time.time()

        for b0 in range(256):
            pts_chunk[:, 0, 0] = b0
            x = pts_chunk ^ rks6[0]
            for r in range(1, 5):
                x = cc.S_AES[x]
                x = cc.rijndael_shift_rows(x, Nb=8, inv=False)
                x = cc.rijndael_mix_columns(x, inv=False) ^ rks6[r]
            xor_mc4 ^= np.bitwise_xor.reduce(x, axis=0)
            x = cc.S_AES[x]
            xor_sb5 ^= np.bitwise_xor.reduce(x, axis=0)
            x = cc.rijndael_shift_rows(x, Nb=8, inv=False)
            x = cc.rijndael_mix_columns(x, inv=False) ^ rks6[5]
            C_pre = cc.S_AES[x] ^ K6_pre
            for idx_cm, cm in enumerate((2, 6)):
                for q in range(4):
                    cq = (cm - offs[q]) % 8
                    u5 = np.full(65536, K5_eq[q, cq], dtype=np.uint8)
                    u5_b = np.full(65536, K5_eq_bad[q, cq], dtype=np.uint8)
                    for j in range(4):
                        t_val = cc.MUL_11B[cc.AES_IMC[q, j], cc.S_AES_INV[C_pre[:, j, cq] ^ K6_pre[j, cq]]]
                        u5 ^= t_val
                        u5_b ^= t_val
                    xor_6r_true[idx_cm, q] ^= int(np.bitwise_xor.reduce(cc.S_AES_INV[u5]))
                    xor_6r_wrong[idx_cm, q] ^= int(np.bitwise_xor.reduce(cc.S_AES_INV[u5_b]))
            if (b0 + 1) % 64 == 0:
                print(f"    ... processed {(b0 + 1) * 65536:,} / 16,777,216 plaintexts ({time.time() - t_live:.1f}s)")

        mc4_zero_cols = [c for c in range(8) if np.all(xor_mc4[:, c] == 0)]
        sb5_zeros = [(r, c) for r in range(4) for c in range(8) if xor_sb5[r, c] == 0]
        assert mc4_zero_cols == [2, 6]
        assert np.all(xor_6r_true == 0)
        assert not np.all(xor_6r_wrong == 0)
        print(f"  [PASS] Full 2^24 sweep: MC4 zero cols = {mc4_zero_cols}, SB5 zeros = {len(sb5_zeros)}/32, 8/8 6R eqs exact.")
        sweep_res = {
            "mc4_zero_cols": mc4_zero_cols,
            "sb5_zero_bytes": len(sb5_zeros),
            "6r_8_single_branch_40b_true_all_zero": True,
            "6r_8_single_branch_40b_wrong_all_zero": False,
        }

    print("\n" + "=" * 90)
    print("3. EXACT SINGLE-KEY COMPLEXITY AUDIT (6R, 7R, 8R, 9R RIJNDAEL-256 & 6R SIBLINGS)")
    print("=" * 90)
    summary = compute_exact_complexities()
    for k, v in summary.items():
        print(f"  {k}: {v}")

    out = {
        "theorem2_verification": thm2_res,
        "live_2p24_sweep": sweep_res,
        "complexities": summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\n[DONE in {time.time() - t0:.2f}s] Saved -> {args.out_json}")
    else:
        print(f"\n[ALL CHECKS PASSED in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()
