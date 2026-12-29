"""
verify_rijndael256_ks_solver.py
===============================================================================
Live Verification of Theorem 3 (Exact 2^16 Triangular Algebraic Key-Schedule
Solver for Rijndael-256 without Shifted Structures):
  - Input: 6 columns {1, 2, 3, 5, 6, 7} of K_{r,pre} = SR^{-1}(K_r)
           and 8 bytes of K'_{r-1} = IMC(K_{r-1}).
  - Output: 4 missing bytes of K_r solved in O(1), 16 free algebraic
            consistency bits, and exact 2^16 candidate space -> unique 256-bit MK.

Verifies 300/300 random 256-bit keys across r in {6, 7, 8} plus a live blind
end-to-end 2^16 master-key recovery on 7-round Rijndael-256.
===============================================================================
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import numpy as np

COMMON_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
sys.path.insert(0, COMMON_DIR)
cc = importlib.import_module("common_ciphers")
ksi = importlib.import_module("ks_inversion")


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify Theorem 3 (exact 2^16 Rijndael-256 KS solver).")
    ap.add_argument("--out-json", type=str, default="", help="Optional path to write verification summary JSON")
    args = ap.parse_args()

    t0 = time.time()
    cc.run_all_official_self_tests(verbose=True)
    rng = np.random.default_rng(20260515)

    tag_pre = np.ones((4, 8), dtype=np.uint8)
    tag_pre[:, 0] = 0
    tag_pre[:, 4] = 0
    tag_kr = cc.rijndael_shift_rows(tag_pre[None, :, :], Nb=8, inv=False)[0]
    unk_kr = sorted([(r, c) for r in range(4) for c in range(8) if tag_kr[r, c] == 0])
    known_kr = {(r, c) for r in range(4) for c in range(8) if tag_kr[r, c] == 1}
    print(f"  Unknown K_r bytes (when K_{{r,pre}} cols {{0,4}} omitted): {unk_kr}")

    krm1_eq_pos = [(0, 2), (1, 1), (2, 7), (3, 6), (0, 6), (1, 5), (2, 3), (3, 2)]
    for (q, col) in krm1_eq_pos:
        deps = [(j, cd) for j in range(4) for cd in (col, col - 1) if (j, cd) not in known_kr]
        print(f"    K'_{{r-1}}[{q},{col}] depends on {len(deps)} unknown K_r bytes: {deps}")

    inv_mul = cc.INV_11B

    def solve_exact_from_6cols(
        Kr_partial: np.ndarray,
        Krm1_eq_8: dict,
        r: int,
        pt1: np.ndarray | None,
        ct1: np.ndarray | None,
        run_full_search: bool = True,
    ):
        K = Kr_partial.copy()

        def solve_krm1_entry(q: int, col: int, unk_row: int) -> int:
            rhs = int(Krm1_eq_8[(q, col)])
            for j in range(4):
                if j == unk_row:
                    continue
                rhs ^= int(cc.MUL_11B[cc.AES_IMC[q, j], int(K[j, col]) ^ int(K[j, col - 1])])
            return int(cc.MUL_11B[rhs, inv_mul[cc.AES_IMC[q, unk_row]]])

        # 1. Solve (2,1) from (0,2) and check (3,2)
        K[2, 1] = int(K[2, 2]) ^ solve_krm1_entry(0, 2, 2)
        chk_32 = 0
        for j in range(4):
            chk_32 ^= int(cc.MUL_11B[cc.AES_IMC[3, j], int(K[j, 2]) ^ int(K[j, 1])])
        assert chk_32 == int(Krm1_eq_8[(3, 2)])

        # 2. Solve (2,5) from (3,6) and check (0,6)
        K[2, 5] = int(K[2, 6]) ^ solve_krm1_entry(3, 6, 2)
        chk_06 = 0
        for j in range(4):
            chk_06 ^= int(cc.MUL_11B[cc.AES_IMC[0, j], int(K[j, 6]) ^ int(K[j, 5])])
        assert chk_06 == int(Krm1_eq_8[(0, 6)])

        # 3-4. Solve (1,3) from (2,3) and (1,7) from (2,7)
        K[1, 3] = int(K[1, 2]) ^ solve_krm1_entry(2, 3, 1)
        K[1, 7] = int(K[1, 6]) ^ solve_krm1_entry(2, 7, 1)

        # 5-6. Enumerate the 256 coupled pairs for cols 0 and 4
        rem_11 = (
            int(Krm1_eq_8[(1, 1)])
            ^ int(cc.MUL_11B[cc.AES_IMC[1, 1], int(K[1, 1]) ^ int(K[1, 0])])
            ^ int(cc.MUL_11B[cc.AES_IMC[1, 2], int(K[2, 1]) ^ int(K[2, 0])])
        )
        pairs_0 = [
            (x0, int(K[3, 1]) ^ int(cc.MUL_11B[rem_11 ^ int(cc.MUL_11B[cc.AES_IMC[1, 0], int(K[0, 1]) ^ x0]), inv_mul[cc.AES_IMC[1, 3]]]))
            for x0 in range(256)
        ]

        rem_15 = (
            int(Krm1_eq_8[(1, 5)])
            ^ int(cc.MUL_11B[cc.AES_IMC[1, 1], int(K[1, 5]) ^ int(K[1, 4])])
            ^ int(cc.MUL_11B[cc.AES_IMC[1, 2], int(K[2, 5]) ^ int(K[2, 4])])
        )
        pairs_4 = [
            (y0, int(K[3, 5]) ^ int(cc.MUL_11B[rem_15 ^ int(cc.MUL_11B[cc.AES_IMC[1, 0], int(K[0, 5]) ^ y0]), inv_mul[cc.AES_IMC[1, 3]]]))
            for y0 in range(256)
        ]

        if not run_full_search:
            return K, pairs_0, pairs_4

        trials = 0
        for (x0, x3) in pairs_0:
            K[0, 0] = x0
            K[3, 0] = x3
            for (y0, y3) in pairs_4:
                trials += 1
                K[0, 4] = y0
                K[3, 4] = y3
                mk_cand = ksi.invert_rijndael256_ks_from_single_rk(K, r)
                rks_cand = cc.rijndael_expand_key(mk_cand, Nb=8, rounds=r)
                ct_cand = cc.rijndael_encrypt_batch(pt1, rks_cand, Nb=8, rounds=r)
                if np.array_equal(ct_cand, ct1):
                    return mk_cand, trials
        raise RuntimeError("Key not found!")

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
            Krm1_8 = {pos: Krm1_eq[pos] for pos in krm1_eq_pos}
            K_solved, p0, p4 = solve_exact_from_6cols(Kr_part, Krm1_8, r, None, None, run_full_search=False)
            assert K_solved[2, 1] == rks[r, 2, 1] and K_solved[2, 5] == rks[r, 2, 5]
            assert K_solved[1, 3] == rks[r, 1, 3] and K_solved[1, 7] == rks[r, 1, 7]
            assert (int(rks[r, 0, 0]), int(rks[r, 3, 0])) in p0
            assert (int(rks[r, 0, 4]), int(rks[r, 3, 4])) in p4
    print("  [PASS] 300/300 random 256-bit keys (r=6,7,8): 4 bytes O(1) + 16-bit consistency + 2^16 membership.")

    t_s = time.time()
    mk7 = bytes(rng.integers(0, 256, size=32, dtype=np.uint8).tolist())
    rks7 = cc.rijndael_expand_key(mk7, Nb=8, rounds=7)
    pt1 = rng.integers(0, 256, size=(1, 32), dtype=np.uint8)
    ct1 = cc.rijndael_encrypt_batch(pt1, rks7, Nb=8, rounds=7)
    Kr_pre = cc.rijndael_shift_rows(rks7[7:8], Nb=8, inv=True)[0]
    Krm1_eq = cc.rijndael_mix_columns(rks7[6:7], inv=True)[0]
    Kr_pre_m = Kr_pre.copy()
    Kr_pre_m[:, 0] = 0
    Kr_pre_m[:, 4] = 0
    Kr_part = cc.rijndael_shift_rows(Kr_pre_m[None, :, :], Nb=8, inv=False)[0]
    Krm1_8 = {pos: Krm1_eq[pos] for pos in krm1_eq_pos}
    rec_mk7, n_trials = solve_exact_from_6cols(Kr_part, Krm1_8, 7, pt1, ct1, run_full_search=True)
    assert rec_mk7 == mk7
    print(f"  [PASS] Live blind 7R master-key recovery: {rec_mk7.hex()} in {n_trials:,} / 65,536 trials ({time.time() - t_s:.2f}s).")

    out = {
        "exact_unknown_kr_bytes": unk_kr,
        "algebraic_300keys_r6_7_8": "300/300 PASS",
        "live_blind_7r_master_key_recovery": {
            "trials": n_trials,
            "max_trials": 65536,
            "key_hex": rec_mk7.hex(),
            "elapsed_sec": round(time.time() - t_s, 2),
        },
    }
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[DONE in {time.time() - t0:.2f}s] Saved -> {args.out_json}")
    else:
        print(f"[ALL CHECKS PASSED in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()
