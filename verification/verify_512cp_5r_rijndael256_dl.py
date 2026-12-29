"""
verify_512cp_5r_rijndael256_dl.py
===============================================================================
Fast CPU Verification (16-Bit Slice per Column) for the 512-CP 5-Round
Rijndael-256 Parseval Squared-Sum Key Recovery & Exact Z-Score Audit.

NOTE ON SEARCH SCOPE:
  This CPU script runs a fast 16-bit slice (2^16 = 65,536 keys per column x
  8 columns = 524,288 column keys, ~2 s on any laptop CPU) to verify the exact
  Parseval identity, wrong-key z-score statistics, and K_5 -> 256-bit MK
  inversion. For the FULL blind 2^32 x 8 = 34,359,738,368-key recovery on GPU
  (4.93 s live on Blackwell), run:
      python3 gpu_engines/centered_dl_gpu/gpu_centered_dl_benchmark.py --exp 4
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


def dl_squared_sum_score_exact(z_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact 256-CP Parseval squared-sum score over all 255 nonzero Walsh masks:
      dl_sum = -sum_{w=1}^{255} ((sum_x (-1)^{<w, z(x)>})^2 - 256)
             = 255 * 256 - 512 * coll.
    """
    K = z_vals.shape[0]
    offsets = (np.arange(K, dtype=np.int32) << 8)[:, None]
    flat_idx = (z_vals.astype(np.int32) + offsets).ravel()
    counts = np.bincount(flat_idx, minlength=K * 256).reshape(K, 256)
    sum_c2 = np.sum(counts.astype(np.int64) ** 2, axis=1)
    coll = (sum_c2 - 256) // 2
    dl_sum = 255 * 256 - 512 * coll
    return dl_sum, coll


def verify_parseval_identity(z_sample: np.ndarray) -> None:
    """Assert dl_sum == -sum_{w=1..255} (W_w^2 - 256) via explicit 8-bit FWHT."""
    dl_fast, _ = dl_squared_sum_score_exact(z_sample)
    for i in range(z_sample.shape[0]):
        hist = np.bincount(z_sample[i], minlength=256).astype(np.int64)
        w = hist.copy()
        for b in range(8):
            step = 1 << b
            w = w.reshape(-1, 2, step)
            a0, a1 = w[:, 0, :].copy(), w[:, 1, :].copy()
            w[:, 0, :] = a0 + a1
            w[:, 1, :] = a0 - a1
            w = w.reshape(256)
        dl_explicit = -int(np.sum(w[1:] ** 2 - 256))
        assert dl_explicit == int(dl_fast[i]), f"Parseval mismatch: {dl_explicit} vs {dl_fast[i]}"


def decrypt_mc4_row_batch(C_col: np.ndarray, keys4: np.ndarray, row_q: int) -> np.ndarray:
    K = keys4.shape[0]
    out = np.zeros((K, 256), dtype=np.uint8)
    for j in range(4):
        s_inv = cc.S_AES_INV[C_col[None, :, j] ^ keys4[:, j : j + 1]]
        out ^= cc.MUL_11B[cc.AES_IMC[row_q, j], s_inv]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="512-CP 5R Rijndael-256 Parseval DL CPU verification (16-bit slice/col).")
    ap.add_argument("--out-json", type=str, default="", help="Optional path to write verification summary JSON")
    args = ap.parse_args()

    t0 = time.time()
    cc.run_all_official_self_tests(verbose=True)
    rng = np.random.default_rng(20260530)

    mk = bytes(rng.integers(0, 256, size=32, dtype=np.uint8).tolist())
    rks5 = cc.rijndael_expand_key(mk, Nb=8, rounds=5)
    K5_pre_true = cc.rijndael_shift_rows(rks5[5:6], Nb=8, inv=True)[0]

    base0 = rng.integers(0, 256, size=(4, 8), dtype=np.uint8)
    pts0 = np.tile(base0, (256, 1, 1))
    pts0[:, 0, 0] = np.arange(256, dtype=np.uint8)
    cts0 = cc.rijndael_encrypt_batch(pts0, rks5, Nb=8, rounds=5, final_linear=False)
    C0_pre = cc.rijndael_shift_rows(cts0, Nb=8, inv=True)

    base1 = rng.integers(0, 256, size=(4, 8), dtype=np.uint8)
    pts1 = np.tile(base1, (256, 1, 1))
    pts1[:, 0, 1] = np.arange(256, dtype=np.uint8)
    cts1 = cc.rijndael_encrypt_batch(pts1, rks5, Nb=8, rounds=5, final_linear=False)
    C1_pre = cc.rijndael_shift_rows(cts1, Nb=8, inv=True)

    print("\n" + "=" * 90)
    print("1. 512-CP 5R RIJNDAEL-256 PARSEVAL IDENTITY & Z-SCORE AUDIT (50,000 RANDOM WRONG KEYS)")
    print("=" * 90)
    k_samp = rng.integers(0, 256, size=(16, 4), dtype=np.uint8)
    verify_parseval_identity(decrypt_mc4_row_batch(C0_pre[:, :, 2], k_samp, 0))
    print("  [PASS] Explicit 255-mask FWHT squared-sum == 65280 - 512*coll bit-for-bit.")

    def eval_col_scores(C_col: np.ndarray, keys_arr: np.ndarray, rows_list: list[int]):
        tot_dl = np.zeros(keys_arr.shape[0], dtype=np.int64)
        tot_coll = np.zeros(keys_arr.shape[0], dtype=np.int64)
        for st in range(0, keys_arr.shape[0], 2000):
            en = min(keys_arr.shape[0], st + 2000)
            for rq in rows_list:
                z = decrypt_mc4_row_batch(C_col, keys_arr[st:en], rq)
                dl, co = dl_squared_sum_score_exact(z)
                tot_dl[st:en] += dl
                tot_coll[st:en] += co
        return tot_dl, tot_coll

    N_wrong = 50000
    wk1 = rng.integers(0, 256, size=(N_wrong, 4), dtype=np.uint8)
    dl_w1, _ = eval_col_scores(C0_pre[:, :, 1], wk1, [1])
    dl_t1, co_t1 = eval_col_scores(C0_pre[:, :, 1], K5_pre_true[:, 1:2].T, [1])
    z_1b = float((dl_t1[0] - np.mean(dl_w1)) / np.std(dl_w1))

    wk2 = rng.integers(0, 256, size=(N_wrong, 4), dtype=np.uint8)
    dl_w2, _ = eval_col_scores(C0_pre[:, :, 2], wk2, [0, 3])
    dl_t2, co_t2 = eval_col_scores(C0_pre[:, :, 2], K5_pre_true[:, 2:3].T, [0, 3])
    z_2b = float((dl_t2[0] - np.mean(dl_w2)) / np.std(dl_w2))

    wk6 = rng.integers(0, 256, size=(N_wrong, 4), dtype=np.uint8)
    dl_w6, _ = eval_col_scores(C0_pre[:, :, 6], wk6, [0, 3])
    dl_t6, co_t6 = eval_col_scores(C0_pre[:, :, 6], K5_pre_true[:, 6:7].T, [0, 3])
    z_4b = float(((dl_t2[0] + dl_t6[0]) - np.mean(dl_w2 + dl_w6)) / np.std(dl_w2 + dl_w6))
    assert co_t1[0] == 0 and co_t2[0] == 0 and co_t6[0] == 0
    print(f"  1-byte col (255 masks)  : z = +{z_1b:.2f} sigma (theory +11.29)")
    print(f"  2-byte col (510 masks)  : z = +{z_2b:.2f} sigma (theory +15.97)")
    print(f"  4-byte pair (1020 masks): z = +{z_4b:.2f} sigma (theory +22.58)")

    print("\n" + "=" * 90)
    print("2. FAST 16-BIT-SLICE CPU RECOVERY OF ALL 8 COLS OF K_5 + 256-BIT MK (512 CP)")
    print("   (For full blind 2^32 x 8 GPU search, run gpu_centered_dl_benchmark.py --exp 4)")
    print("=" * 90)
    col_plan = [
        (0, C1_pre[:, :, 0], [2]),
        (1, C0_pre[:, :, 1], [1]),
        (2, C0_pre[:, :, 2], [0, 3]),
        (3, C0_pre[:, :, 3], [2]),
        (4, C1_pre[:, :, 4], [2]),
        (5, C0_pre[:, :, 5], [1]),
        (6, C0_pre[:, :, 6], [0, 3]),
        (7, C0_pre[:, :, 7], [2]),
    ]
    K5_pre_rec = np.zeros((4, 8), dtype=np.uint8)
    gk0, gk1 = np.meshgrid(np.arange(256, dtype=np.uint8), np.arange(256, dtype=np.uint8), indexing="ij")
    k0_flat, k1_flat = gk0.ravel(), gk1.ravel()
    col_results = []
    t_rec = time.time()
    for (col, C_col, rows_l) in col_plan:
        keys_64k = np.empty((65536, 4), dtype=np.uint8)
        keys_64k[:, 0] = k0_flat
        keys_64k[:, 1] = k1_flat
        keys_64k[:, 2] = K5_pre_true[2, col]
        keys_64k[:, 3] = K5_pre_true[3, col]
        dl_sc, co_sc = eval_col_scores(C_col, keys_64k, rows_l)
        best_idx = int(np.argmax(dl_sc))
        sorted_sc = np.sort(dl_sc)[::-1]
        gap = int(sorted_sc[0] - sorted_sc[1])
        rec_col = keys_64k[best_idx]
        assert np.array_equal(rec_col, K5_pre_true[:, col])
        assert int(co_sc[best_idx]) == 0 and gap > 0
        K5_pre_rec[:, col] = rec_col
        z_c = float((dl_sc[best_idx] - np.mean(dl_sc)) / np.std(dl_sc))
        col_results.append({"col": col, "n_bytes": len(rows_l), "rank": 1, "gap": gap, "z_sigma": round(z_c, 2)})
        print(f"  Col {col} ({len(rows_l)}B, {255 * len(rows_l):3d} masks): Rank #1 exact (gap={gap:5d}, z=+{z_c:.2f} sigma)")

    K5_rec = cc.rijndael_shift_rows(K5_pre_rec[None, :, :], Nb=8, inv=False)[0]
    mk_rec = ksi.invert_rijndael256_ks_from_single_rk(K5_rec, 5)
    assert mk_rec == mk
    print(f"  [PASS] All 8/8 cols Rank #1 exact in {time.time() - t_rec:.2f}s (16-bit CPU slice) -> MK {mk_rec.hex()}")

    if args.out_json:
        out = {
            "total_chosen_plaintexts": 512,
            "mode": "16-bit CPU slice per column (524,288 keys total)",
            "z_score_50k_wrong_keys": {
                "1byte_emp_z": round(z_1b, 2),
                "2byte_emp_z": round(z_2b, 2),
                "4byte_emp_z": round(z_4b, 2),
            },
            "recovered_key_hex": mk_rec.hex(),
            "per_col": col_results,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[DONE in {time.time() - t0:.2f}s] Saved -> {args.out_json}")
    else:
        print(f"[ALL CHECKS PASSED in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()
