"""
run_6r_rijndael192_e2e.py
===============================================================================
Turnkey Build, Launch, & Independent Python Verification Orchestrator for the
100% BLIND, REAL, END-TO-END 6-ROUND OFFICIAL RIJNDAEL-192 (Nb=6, Nk=6, 12R)
FULL 192-BIT MASTER-KEY RECOVERY ATTACK on `2x NVIDIA RTX PRO 6000 Blackwell` GPUs!

Usage (Linux + CUDA 13.0 / Blackwell sm_120):
  # 1. Compile, run GPU self-test (KATs + real 5R 1-k0 pipeline), then LIVE 6R full 192-bit attack:
  python3 run_6r_rijndael192_e2e.py --gpus 0,1 --mem-mode fast18g --seed 20260802

  # 2. Strict <= 3.00 GiB VRAM mode:
  python3 run_6r_rijndael192_e2e.py --gpus 0,1 --mem-mode strict3g --seed 20260802

  # 3. Fast 5R full blind 192-bit end-to-end GPU smoke test:
  python3 run_6r_rijndael192_e2e.py --rounds 5 --gpus 0,1 --mem-mode fast18g --seed 20260502

  # 4. Self-test GPU only (~2s):
  python3 run_6r_rijndael192_e2e.py --self-test-gpu --gpus 0,1

Zero external Python dependencies beyond NumPy (includes self-contained official
Design of Rijndael-192 12R KAT verification & independent ciphertext check!).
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


def _build_r192_tables():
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


MUL_11B, S_AES, AES_RCON = _build_r192_tables()
AES_MC = np.array([[2, 3, 1, 1], [1, 2, 3, 1], [1, 1, 2, 3], [3, 1, 1, 2]], dtype=np.uint8)
SR_OFFS = (0, 1, 2, 3)


def r192_expand_key(mk: bytes, rounds: int) -> np.ndarray:
    assert len(mk) == 24
    w = [list(mk[4 * i : 4 * i + 4]) for i in range(6)]
    for i in range(6, 6 * (rounds + 1)):
        t = list(w[i - 1])
        if i % 6 == 0:
            t = [int(S_AES[t[(j + 1) % 4]]) for j in range(4)]
            t[0] ^= AES_RCON[i // 6 - 1]
        w.append([w[i - 6][j] ^ t[j] for j in range(4)])
    rks = np.zeros((rounds + 1, 4, 6), dtype=np.uint8)
    for r in range(rounds + 1):
        for c in range(6):
            for row in range(4):
                rks[r, row, c] = w[6 * r + c][row]
    return rks


def r192_encrypt_block(pt: bytes, mk: bytes, rounds: int) -> bytes:
    rks = r192_expand_key(mk, rounds)
    x = np.frombuffer(pt, dtype=np.uint8).reshape(6, 4).T ^ rks[0]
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
    return bytes(x.T.reshape(24).tolist())


def assert_python_official_kats():
    c0 = r192_encrypt_block(bytes(24), bytes(24), 12).hex()
    assert c0 == "c6348be20007bac4a8bd62890c8147a2432e760e9a9f9ab8", f"KAT1 fail: {c0}"
    k1 = bytes(range(24))
    c1 = r192_encrypt_block(k1, k1, 12).hex()
    assert c1 == "7a5a73c8fbdbb2aa6866cc951b3e059a631cfefc09c424cf", f"KAT2 fail: {c1}"
    print("[PY TV PASS] Official Design of Rijndael-192 12R KAT #1 (00..00) & KAT #2 (00..17) verified!")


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
    src = os.path.join(THIS_DIR, "rijndael192_6r_e2e_gpu.cu")
    exe = os.path.join(THIS_DIR, "rijndael192_6r_e2e_gpu.exe" if os.name == "nt" else "rijndael192_6r_e2e_gpu")
    hdr = os.path.join(THIS_DIR, "r192_common.h")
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
    ap = argparse.ArgumentParser(description="6-Round Official Rijndael-192 Live End-to-End Blackwell GPU Orchestrator")
    ap.add_argument("--rounds", type=int, default=6, choices=[5, 6], help="Number of Rijndael-192 rounds (default: 6)")
    ap.add_argument("--gpus", type=str, default="0,1", help="Comma-separated GPU IDs (default: 0,1)")
    ap.add_argument("--mem-mode", type=str, default="fast18g", choices=["fast18g", "fast", "strict3g"], help="VRAM mode")
    ap.add_argument("--seed", type=int, default=20260802, help="Deterministic seed for secret MK & structures")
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
        print("\n[STEP 1] Running GPU Official KAT + Kernel Bit-Exactness Self-Test (Rijndael-192)...")
        subprocess.check_call([exe, "--self-test-gpu", "--gpus", args.gpus])
        if args.self_test_gpu:
            print(f"\n[DONE in {time.time() - t0:.2f}s] Rijndael-192 GPU self-test PASSED!")
            return

    mode_tag = "strict3g" if args.mem_mode == "strict3g" else "fast18g"
    out_json = args.out_json or os.path.join(
        THIS_DIR, f"rijndael192_{args.rounds}r_live_gpu_{mode_tag}_seed{args.seed}.json"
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
    print(f"\n[STEP 2] Launching LIVE 100% BLIND {args.rounds}-ROUND RIJNDAEL-192 FULL 192-BIT GPU ATTACK:")
    print(f"  CMD: {' '.join(cmd)}")
    subprocess.check_call(cmd)

    print("\n[STEP 3] Independent Pure-Python Verification of GPU-Recovered 192-Bit Master Key...")
    with open(out_json, "r", encoding="utf-8") as f:
        res = json.load(f)

    assert res["exact_match"] is True, "GPU attack reported exact_match=False!"
    assert res["eq_k_rm1_bytes_matched"] == 24
    mk_rec = bytes.fromhex(res["mk_recovered_hex"])
    mk_true = bytes.fromhex(res["mk_true_hex"])
    assert mk_rec == mk_true, "Recovered MK != True MK!"
    for pkey in ("verify_pair_0", "verify_pair_1"):
        pt = bytes.fromhex(res[pkey]["pt"])
        ct_exp = bytes.fromhex(res[pkey]["ct"])
        ct_py = r192_encrypt_block(pt, mk_rec, args.rounds)
        assert ct_py == ct_exp, f"Pure-Python re-encryption mismatch on {pkey}!"

    res["independent_python_verification"] = "PASS (Official KATs + both (P,C) pairs + 24/24 K'_{R-1} + MK bit-for-bit match)"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=" * 88)
    print(f"LIVE 100% BLIND {args.rounds}-ROUND RIJNDAEL-192 FULL 192-BIT MASTER-KEY RECOVERY: [100% PASS!!]")
    print(f"  Data             : {res['data_structures']} x 2^{32 if args.rounds == 6 else 24} = {res['data_total_cp']:,} CP")
    print(f"  Mem Mode / Peak  : {res['mem_mode']} (Oracle={res['oracle_peak_vram_gib_per_gpu']} GiB/GPU, Solver={res['solver_peak_vram_gib_per_gpu']} GiB/GPU)")
    print(f"  Wall-Clock Time  : Total={res['total_sec']:.2f}s (Oracle={res['oracle_sec']:.2f}s, 6-Col Solver={res['solver_6col_sec']:.2f}s, Bonus={res['bonus_q123_sec']:.3f}s, KS={res['ks_o1_sec']:.6f}s)")
    print(f"  Recovered 192b MK: {res['mk_recovered_hex']}")
    print(f"  JSON Ledger      : {out_json}")
    print("=" * 88)


if __name__ == "__main__":
    main()
