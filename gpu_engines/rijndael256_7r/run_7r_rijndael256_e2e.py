"""
run_7r_rijndael256_e2e.py
===============================================================================
Turnkey Build, Launch, & Independent Python Verification Orchestrator for the
100% BLIND, REAL, END-TO-END 7-ROUND RIJNDAEL-256 FULL 256-BIT MASTER-KEY
RECOVERY ATTACK on `2x NVIDIA RTX PRO 6000 Blackwell` GPUs!

Usage (Linux + CUDA / Blackwell):
  # 1. Compile, run GPU self-test (KATs + real 6R 1-k0 pipeline), then LIVE 7R full 256-bit attack:
  python3 run_7r_rijndael256_e2e.py --gpus 0,1 --mem-mode fast18g --seed 20260707

  # 2. Strict <= 3.0 GiB VRAM mode:
  python3 run_7r_rijndael256_e2e.py --gpus 0,1 --mem-mode strict3g --seed 20260707

  # 3. Fast 6R full blind 256-bit end-to-end GPU smoke test (~20s):
  python3 run_7r_rijndael256_e2e.py --rounds 6 --gpus 0,1 --mem-mode fast18g --seed 20260606

  # 4. Self-test GPU only (~2s):
  python3 run_7r_rijndael256_e2e.py --self-test-gpu --gpus 0,1

Zero external Python dependencies beyond NumPy (includes self-contained official
Design of Rijndael 14R KAT verification & independent ciphertext verification!).
===============================================================================
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))


# =============================================================================
# SELF-CONTAINED PURE-PYTHON RIJNDAEL-256 VERIFIER (ZERO EXTERNAL IMPORTS!)
# =============================================================================

def _build_r256_tables():
    mul = np.zeros((256, 256), dtype=np.uint8)
    for a in range(256):
        for b in range(256):
            r = 0; aa = a; bb = b
            for _ in range(8):
                if bb & 1: r ^= aa
                hi = aa & 0x80
                aa = (aa << 1) & 0xFF
                if hi: aa ^= 0x1B
                bb >>= 1
            mul[a, b] = r
    inv = np.zeros(256, dtype=np.uint8)
    for a in range(1, 256):
        for b in range(1, 256):
            if mul[a, b] == 1:
                inv[a] = b
                break
    sbox = np.zeros(256, dtype=np.uint8)
    for x in range(256):
        v = int(inv[x])
        sbox[x] = (
            v ^ (((v << 1) | (v >> 7)) & 0xFF) ^ (((v << 2) | (v >> 6)) & 0xFF)
              ^ (((v << 3) | (v >> 5)) & 0xFF) ^ (((v << 4) | (v >> 4)) & 0xFF) ^ 0x63
        )
    rcon = [0x01]
    for _ in range(30):
        rcon.append(int(mul[rcon[-1], 2]))
    return mul, sbox, rcon


MUL_11B, S_AES, AES_RCON = _build_r256_tables()
AES_MC = np.array([[2, 3, 1, 1], [1, 2, 3, 1], [1, 1, 2, 3], [3, 1, 1, 2]], dtype=np.uint8)
SR_OFFS = (0, 1, 3, 4)


def r256_expand_key(mk: bytes, rounds: int) -> np.ndarray:
    w = [list(mk[4 * i : 4 * i + 4]) for i in range(8)]
    for i in range(8, 8 * (rounds + 1)):
        t = list(w[i - 1])
        if i % 8 == 0:
            t = [int(S_AES[t[(j + 1) % 4]]) for j in range(4)]
            t[0] ^= AES_RCON[i // 8 - 1]
        elif i % 8 == 4:
            t = [int(S_AES[b]) for b in t]
        w.append([w[i - 8][j] ^ t[j] for j in range(4)])
    rks = np.zeros((rounds + 1, 4, 8), dtype=np.uint8)
    for r in range(rounds + 1):
        for c in range(8):
            for row in range(4):
                rks[r, row, c] = w[8 * r + c][row]
    return rks


def r256_encrypt_block(pt: bytes, mk: bytes, rounds: int) -> bytes:
    rks = r256_expand_key(mk, rounds)
    x = np.frombuffer(pt, dtype=np.uint8).reshape(8, 4).T ^ rks[0]
    for r in range(1, rounds + 1):
        x = S_AES[x]
        y = np.empty_like(x)
        for row in range(4):
            sh = SR_OFFS[row]
            y[row, :] = x[row, :] if sh == 0 else np.roll(x[row, :], -sh)
        if r < rounds:
            z = np.zeros_like(y)
            for row in range(4):
                acc = MUL_11B[AES_MC[row, 0], y[0, :]].copy()
                for k in range(1, 4):
                    acc ^= MUL_11B[AES_MC[row, k], y[k, :]]
                z[row, :] = acc
            x = z ^ rks[r]
        else:
            x = y ^ rks[r]
    return bytes(x.T.reshape(32).tolist())


def assert_python_official_kats():
    k1 = bytes(range(32))
    c1 = r256_encrypt_block(k1, k1, 14).hex()
    assert c1 == "623d2bd4ca3796dc3d02ecf2f37fb637fd3da58509cebb67ab9265b04db51e7d", f"KAT1 fail: {c1}"
    c0 = r256_encrypt_block(bytes(32), bytes(32), 14).hex()
    assert c0 == "c6227e7740b7e53b5cb77865278eab0726f62366d9aabad908936123a1fc8af3", f"KAT2 fail: {c0}"
    print("[PY TV PASS] Official Design of Rijndael-256 14R KAT #1 & KAT #2 verified in pure Python!")


def detect_gpu_arch() -> str:
    """Query nvidia-smi compute capability (e.g., 12.0 -> sm_120) or default to native."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
        print("[NVIDIA-SMI DETECTED GPUs]:")
        cap = None
        for idx, line in enumerate(out.splitlines()):
            print(f"  GPU {idx}: {line}")
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and cap is None:
                cap = parts[1].replace(".", "")
        if cap and cap.isdigit():
            return f"sm_{cap}"
    except Exception as e:
        print(f"[INFO] nvidia-smi query skipped ({e}); using -arch=native")
    return "native"


def compile_cuda_binary(arch: str, force: bool = False) -> str:
    src = os.path.join(THIS_DIR, "rijndael256_7r_e2e_gpu.cu")
    exe = os.path.join(THIS_DIR, "rijndael256_7r_e2e_gpu.exe" if os.name == "nt" else "rijndael256_7r_e2e_gpu")
    hdr = os.path.join(THIS_DIR, "r256_common.h")
    if not force and os.path.isfile(exe):
        mtime_exe = os.path.getmtime(exe)
        if mtime_exe > os.path.getmtime(src) and mtime_exe > os.path.getmtime(hdr):
            print(f"[BUILD] Reusing up-to-date binary: {exe}")
            return exe

    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("nvcc not found on PATH! Please load CUDA toolkit (12.8+ for Blackwell sm_120).")

    flags = [nvcc, "-O3", "-std=c++17", f"-arch={arch}", src, "-o", exe]
    if os.name != "nt":
        flags.append("-lpthread")
    print(f"[BUILD] Running: {' '.join(flags)}")
    res = subprocess.run(flags)
    if res.returncode != 0 and arch != "native":
        print(f"[BUILD] Retry with -arch=native ...")
        flags = [nvcc, "-O3", "-std=c++17", "-arch=native", src, "-o", exe]
        if os.name != "nt":
            flags.append("-lpthread")
        subprocess.check_call(flags)
    elif res.returncode != 0:
        raise RuntimeError(f"nvcc compilation failed with exit code {res.returncode}")
    print(f"[BUILD PASS] Compiled -> {exe}")
    return exe


def main():
    ap = argparse.ArgumentParser(description="7-Round Rijndael-256 Live End-to-End Blackwell GPU Orchestrator")
    ap.add_argument("--rounds", type=int, default=7, choices=[6, 7], help="Number of Rijndael-256 rounds (default: 7)")
    ap.add_argument("--gpus", type=str, default="0,1", help="Comma-separated GPU IDs (default: 0,1)")
    ap.add_argument("--mem-mode", type=str, default="fast18g", choices=["fast18g", "strict3g"], help="VRAM mode")
    ap.add_argument("--seed", type=int, default=20260707, help="Deterministic seed for secret MK & structures")
    ap.add_argument("--random-key", action="store_true", help="Draw unpredictable secret key from OS random_device")
    ap.add_argument("--arch", type=str, default="", help="Override NVCC arch (e.g., sm_120, sm_90, native)")
    ap.add_argument("--force-rebuild", action="store_true", help="Force recompile CUDA binary")
    ap.add_argument("--self-test-gpu", action="store_true", help="Run GPU KATs + 6R kernel self-test only")
    ap.add_argument("--skip-self-test", action="store_true", help="Skip pre-flight GPU self-test")
    ap.add_argument("--out-json", type=str, default="", help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    assert_python_official_kats()

    arch = args.arch if args.arch else detect_gpu_arch()
    exe = compile_cuda_binary(arch, force=args.force_rebuild)

    if not args.skip_self_test or args.self_test_gpu:
        print("\n[STEP 1] Running GPU Official KAT + Kernel Bit-Exactness Self-Test...")
        subprocess.check_call([exe, "--self-test-gpu", "--gpus", args.gpus])
        if args.self_test_gpu:
            print(f"\n[DONE in {time.time() - t0:.2f}s] GPU self-test PASSED!")
            return

    out_json = args.out_json or os.path.join(
        THIS_DIR, f"r256_{args.rounds}r_live_gpu_{args.mem_mode}_seed{args.seed}.json"
    )
    cmd = [
        exe,
        "--rounds", str(args.rounds),
        "--gpus", args.gpus,
        "--mem-mode", args.mem_mode,
        "--seed", str(args.seed),
        "--out-json", out_json,
    ]
    if args.random_key:
        cmd.append("--random-key")
    print(f"\n[STEP 2] Launching LIVE 100% BLIND {args.rounds}-ROUND RIJNDAEL-256 FULL 256-BIT GPU ATTACK:")
    print(f"  CMD: {' '.join(cmd)}")
    subprocess.check_call(cmd)

    # Independent Pure-Python End-to-End Verification of GPU Output!
    print("\n[STEP 3] Independent Pure-Python Verification of GPU-Recovered 256-Bit Master Key...")
    with open(out_json, "r", encoding="utf-8") as f:
        res = json.load(f)

    assert res["exact_match"] is True, "GPU attack reported exact_match=False!"
    assert res["consistency_chk_32"] is True and res["consistency_chk_06"] is True
    mk_rec = bytes.fromhex(res["mk_recovered_hex"])
    mk_true = bytes.fromhex(res["mk_true_hex"])
    assert mk_rec == mk_true, "Recovered MK != True MK!"
    for pkey in ("verify_pair_0", "verify_pair_1"):
        pt = bytes.fromhex(res[pkey]["pt"])
        ct_exp = bytes.fromhex(res[pkey]["ct"])
        ct_py = r256_encrypt_block(pt, mk_rec, args.rounds)
        assert ct_py == ct_exp, f"Pure-Python re-encryption mismatch on {pkey}!"

    res["independent_python_verification"] = "PASS (Official KATs + both (P,C) pairs + MK bit-for-bit match)"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=" * 88)
    print(f"LIVE 100% BLIND {args.rounds}-ROUND RIJNDAEL-256 FULL 256-BIT MASTER-KEY RECOVERY: [100% PASS!!]")
    print(f"  Data             : {res['data_structures']} x 2^{32 if args.rounds == 7 else 24} = {res['data_total_cp']:,} CP")
    print(f"  Mem Mode / Peak  : {res['mem_mode']} (Oracle={res['oracle_peak_vram_gib_per_gpu']} GiB/GPU, Solver={res['solver_peak_vram_gib_per_gpu']} GiB/GPU)")
    print(f"  Wall-Clock Time  : Total={res['total_sec']:.2f}s (Oracle={res['oracle_sec']:.2f}s, 6-Col Solver={res['solver_6col_sec']:.2f}s, Bonus={res['bonus_2byte_sec']:.3f}s, KS={res['ks_2p16_sec']:.4f}s)")
    print(f"  Recovered 256b MK: {res['mk_recovered_hex']}")
    print(f"  JSON Ledger      : {out_json}")
    print("=" * 88)


if __name__ == "__main__":
    main()
