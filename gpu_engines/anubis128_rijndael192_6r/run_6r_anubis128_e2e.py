"""
run_6r_anubis128_e2e.py
===============================================================================
Turnkey Build, Launch, & Independent Python Verification Orchestrator for the
100% BLIND, REAL, END-TO-END 6-ROUND OFFICIAL NESSIE ANUBIS-128 FULL 128-BIT
MASTER-KEY RECOVERY ATTACK on `2x NVIDIA RTX PRO 6000 Blackwell` GPUs!

Usage (Linux + CUDA 13.0 / Blackwell sm_120):
  # 1. Compile, run GPU self-test (KATs + real 5R 1-k0 pipeline), then LIVE 6R full 128-bit attack:
  python3 run_6r_anubis128_e2e.py --gpus 0,1 --mem-mode fast12g --seed 20260801

  # 2. Strict <= 2.00 GiB VRAM mode:
  python3 run_6r_anubis128_e2e.py --gpus 0,1 --mem-mode strict3g --seed 20260801

  # 3. Fast 5R full blind 128-bit end-to-end GPU smoke test:
  python3 run_6r_anubis128_e2e.py --rounds 5 --gpus 0,1 --mem-mode fast12g --seed 20260501

  # 4. Self-test GPU only (~2s):
  python3 run_6r_anubis128_e2e.py --self-test-gpu --gpus 0,1

Zero external Python dependencies beyond NumPy (includes self-contained official
Tweaked NESSIE Anubis-128 12R KAT verification & independent ciphertext check!).
===============================================================================
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import time
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))

P_BOX = [0x3, 0xF, 0xE, 0x0, 0x5, 0x4, 0xB, 0xC, 0xD, 0xA, 0x9, 0x6, 0x7, 0x8, 0x2, 0x1]
Q_BOX = [0x9, 0xE, 0x5, 0x6, 0xA, 0x2, 0x3, 0xC, 0xF, 0x0, 0x4, 0xD, 0x7, 0xB, 0x1, 0x8]
AN_H_ROW0 = [0x01, 0x02, 0x04, 0x06]
AN_H = np.array([[AN_H_ROW0[i ^ j] for j in range(4)] for i in range(4)], dtype=np.uint8)
AN_OMEGA_BASES = [1, 2, 6, 8]


def _build_anubis_tables():
    mul = np.zeros((256, 256), dtype=np.uint8)
    for a in range(256):
        for b in range(256):
            r = 0; aa = a; bb = b
            for _ in range(8):
                if bb & 1: r ^= aa
                hi = aa & 0x80
                aa = (aa << 1) & 0xFF
                if hi: aa ^= 0x1D
                bb >>= 1
            mul[a, b] = r
    sbox = np.zeros(256, dtype=np.uint8)
    for x in range(256):
        u, v = (x >> 4) & 0xF, x & 0xF
        a, b = P_BOX[u], Q_BOX[v]
        u1 = (a & 0xC) | (b >> 2)
        v1 = ((a & 0x3) << 2) | (b & 0x3)
        a2, b2 = Q_BOX[u1], P_BOX[v1]
        u2 = (a2 & 0xC) | (b2 >> 2)
        v2 = ((a2 & 0x3) << 2) | (b2 & 0x3)
        sbox[x] = (P_BOX[u2] << 4) | Q_BOX[v2]
    V = np.zeros((4, 4), dtype=np.uint8)
    for i in range(4):
        p = 1
        for k in range(4):
            V[i, k] = p
            p = int(mul[p, AN_OMEGA_BASES[i]])
    return mul, sbox, V


MUL_11D, S_K, AN_V = _build_anubis_tables()


def an_theta(state: np.ndarray) -> np.ndarray:
    out = np.zeros_like(state)
    for j in range(4):
        acc = MUL_11D[state[:, 0], AN_H[0, j]].copy()
        for k in range(1, 4):
            acc ^= MUL_11D[state[:, k], AN_H[k, j]]
        out[:, j] = acc
    return out


def an_expand_key(mk: bytes, rounds: int) -> np.ndarray:
    assert len(mk) == 16
    kappa = np.frombuffer(mk, dtype=np.uint8).reshape(4, 4).copy()
    rks = np.zeros((rounds + 1, 4, 4), dtype=np.uint8)
    for r in range(rounds + 1):
        g = S_K[kappa]
        K = np.zeros((4, 4), dtype=np.uint8)
        for i in range(4):
            for j in range(4):
                acc = 0
                for k in range(4):
                    acc ^= int(MUL_11D[AN_V[i, k], g[k, j]])
                K[j, i] = acc
        rks[r] = K
        if r == rounds:
            break
        sh = np.zeros_like(kappa)
        for j in range(4):
            for i in range(4):
                sh[i, j] = kappa[(i - j) % 4, j]
        nxt = an_theta(S_K[sh])
        for j in range(4):
            nxt[0, j] ^= S_K[4 * r + j]
        kappa = nxt
    return rks


def an_encrypt_block(pt: bytes, mk: bytes, rounds: int) -> bytes:
    rks = an_expand_key(mk, rounds)
    x = np.frombuffer(pt, dtype=np.uint8).reshape(4, 4) ^ rks[0]
    for r in range(1, rounds + 1):
        x = S_K[x].T.copy()
        if r < rounds:
            x = an_theta(x)
        x = x ^ rks[r]
    return bytes(x.reshape(16).tolist())


def assert_python_official_kats():
    assert np.all(S_K[S_K] == np.arange(256, dtype=np.uint8)), "S_K not involutory!"
    t0_0 = bytes([int(MUL_11D[S_K[0], c]) for c in AN_H_ROW0]).hex()
    t0_1 = bytes([int(MUL_11D[S_K[1], c]) for c in AN_H_ROW0]).hex()
    assert t0_0 == "ba69d2bb" and t0_1 == "54a84de5", f"T0 mismatch: {t0_0}, {t0_1}"
    k_fe = bytes([0xFE] * 16)
    c_fe = an_encrypt_block(k_fe, k_fe, 12).hex()
    assert c_fe == "6dc5daa2267d626f08b7528e6e6e8690", f"Anubis-128 KAT fail: {c_fe}"
    print("[PY TV PASS] Official NESSIE Anubis-128 12R KAT (fe..fe -> 6dc5daa2...8690) & T0[0..1] verified!")


def detect_gpu_arch() -> str:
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
    src = os.path.join(THIS_DIR, "anubis128_6r_e2e_gpu.cu")
    exe = os.path.join(THIS_DIR, "anubis128_6r_e2e_gpu.exe" if os.name == "nt" else "anubis128_6r_e2e_gpu")
    hdr = os.path.join(THIS_DIR, "anubis128_common.h")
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
        print("[BUILD] Retry with -arch=native ...")
        flags = [nvcc, "-O3", "-std=c++17", "-arch=native", src, "-o", exe]
        if os.name != "nt":
            flags.append("-lpthread")
        subprocess.check_call(flags)
    elif res.returncode != 0:
        raise RuntimeError(f"nvcc compilation failed with exit code {res.returncode}")
    print(f"[BUILD PASS] Compiled -> {exe}")
    return exe


def main():
    ap = argparse.ArgumentParser(description="6-Round Official NESSIE Anubis-128 Live End-to-End Blackwell GPU Orchestrator")
    ap.add_argument("--rounds", type=int, default=6, choices=[5, 6], help="Number of Anubis-128 rounds (default: 6)")
    ap.add_argument("--gpus", type=str, default="0,1", help="Comma-separated GPU IDs (default: 0,1)")
    ap.add_argument("--mem-mode", type=str, default="fast12g", choices=["fast12g", "fast", "strict3g"], help="VRAM mode")
    ap.add_argument("--seed", type=int, default=20260801, help="Deterministic seed for secret MK & structures")
    ap.add_argument("--random-key", action="store_true", help="Draw unpredictable secret key from OS random_device")
    ap.add_argument("--arch", type=str, default="", help="Override NVCC arch (e.g., sm_120, sm_90, native)")
    ap.add_argument("--force-rebuild", action="store_true", help="Force recompile CUDA binary")
    ap.add_argument("--self-test-gpu", action="store_true", help="Run GPU KATs + 5R kernel self-test only")
    ap.add_argument("--skip-self-test", action="store_true", help="Skip pre-flight GPU self-test")
    ap.add_argument("--out-json", type=str, default="", help="Output JSON path")
    args = ap.parse_args()

    t0 = time.time()
    assert_python_official_kats()

    arch = args.arch if args.arch else detect_gpu_arch()
    exe = compile_cuda_binary(arch, force=args.force_rebuild)

    if not args.skip_self_test or args.self_test_gpu:
        print("\n[STEP 1] Running GPU Official KAT + Kernel Bit-Exactness Self-Test (Anubis-128)...")
        subprocess.check_call([exe, "--self-test-gpu", "--gpus", args.gpus])
        if args.self_test_gpu:
            print(f"\n[DONE in {time.time() - t0:.2f}s] Anubis-128 GPU self-test PASSED!")
            return

    mode_tag = "strict3g" if args.mem_mode == "strict3g" else "fast12g"
    out_json = args.out_json or os.path.join(
        THIS_DIR, f"anubis128_{args.rounds}r_live_gpu_{mode_tag}_seed{args.seed}.json"
    )
    cmd = [
        exe,
        "--rounds", str(args.rounds),
        "--gpus", args.gpus,
        "--mem-mode", mode_tag,
        "--seed", str(args.seed),
        "--out-json", out_json,
    ]
    if args.random_key:
        cmd.append("--random-key")
    print(f"\n[STEP 2] Launching LIVE 100% BLIND {args.rounds}-ROUND ANUBIS-128 FULL 128-BIT GPU ATTACK:")
    print(f"  CMD: {' '.join(cmd)}")
    subprocess.check_call(cmd)

    print("\n[STEP 3] Independent Pure-Python Verification of GPU-Recovered 128-Bit Master Key...")
    with open(out_json, "r", encoding="utf-8") as f:
        res = json.load(f)

    assert res["exact_match"] is True, "GPU attack reported exact_match=False!"
    assert res["eq_k_rm1_bytes_matched"] == 16
    mk_rec = bytes.fromhex(res["mk_recovered_hex"])
    mk_true = bytes.fromhex(res["mk_true_hex"])
    assert mk_rec == mk_true, "Recovered MK != True MK!"
    for pkey in ("verify_pair_0", "verify_pair_1"):
        pt = bytes.fromhex(res[pkey]["pt"])
        ct_exp = bytes.fromhex(res[pkey]["ct"])
        ct_py = an_encrypt_block(pt, mk_rec, args.rounds)
        assert ct_py == ct_exp, f"Pure-Python re-encryption mismatch on {pkey}!"

    res["independent_python_verification"] = "PASS (Official NESSIE KATs + both (P,C) pairs + 16/16 K'_{R-1} + MK bit-for-bit match)"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=" * 88)
    print(f"LIVE 100% BLIND {args.rounds}-ROUND ANUBIS-128 FULL 128-BIT MASTER-KEY RECOVERY: [100% PASS!!]")
    print(f"  Data             : {res['data_structures']} x 2^{32 if args.rounds == 6 else 24} = {res['data_total_cp']:,} CP")
    print(f"  Mem Mode / Peak  : {res['mem_mode']} (Oracle={res['oracle_peak_vram_gib_per_gpu']} GiB/GPU, Solver={res['solver_peak_vram_gib_per_gpu']} GiB/GPU)")
    print(f"  Wall-Clock Time  : Total={res['total_sec']:.2f}s (Oracle={res['oracle_sec']:.2f}s, 4-Col Solver={res['solver_4col_sec']:.2f}s, Bonus={res['bonus_q123_sec']:.3f}s, KS={res['ks_o1_sec']:.6f}s)")
    print(f"  Recovered 128b MK: {res['mk_recovered_hex']}")
    print(f"  JSON Ledger      : {out_json}")
    print("=" * 88)


if __name__ == "__main__":
    main()
