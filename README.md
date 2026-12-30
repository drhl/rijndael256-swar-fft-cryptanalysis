# Practical End-to-End Key Recovery on 7-Round Rijndael-256: Verification & Reproducibility Artifact

This repository contains the complete, self-contained verification scripts, dual-GPU CUDA C++17 engines, local AVX2/OpenMP CPU proof harnesses, official Known-Answer Test (KAT) reference libraries, and archived machine-readable GPU/CPU logs accompanying the manuscript:

> **Practical End-to-End Key Recovery on 7-Round Rijndael-256: MC-Output Zero-Sums, Bit-Sliced Partial-Sum/FWHT, and Improved Integral Attacks up to 9 Rounds**

**Authors:** Michał Glet (Military University of Technology, Warsaw, Poland), Kamil Kaczyński (Military University of Technology, Warsaw, Poland), Ricardo Pontaza (Technology Innovation Institute (TII), Abu Dhabi, UAE)  
**Repository:** <https://github.com/drhl/rijndael256-swar-fft-cryptanalysis>  
**Interactive Attack Visualizer (GitHub Pages):** <https://drhl.github.io/rijndael256-swar-fft-cryptanalysis/>

All full-round versions of the analyzed standards (**Rijndael-256** 14R, **Rijndael-192** 12R, **Anubis-128** 12R, and **AES-128** 10R) remain secure.

---

## Repository Layout

```text
.
├── verify_all.py                         # One-command CPU verification suite (~30 s, zero GPU/OpenSSL needed)
├── requirements.txt                      # Only CPU dependency: numpy (cupy/nvcc optional for GPU runs)
├── common/                               # Official KAT-verified pure-Python + NumPy SPN reference libraries
│   ├── common_ciphers.py                 # Rijndael-256, Rijndael-192, AES-128/192/256, Anubis-128
│   └── ks_inversion.py                   # Single-round-key algebraic KS inversion & Theorem 2(3) coset tests
├── gpu_engines/
│   ├── rijndael256_7r/                   # Turnkey dual-GPU 7R Rijndael-256 CUDA C++17 engine + local CPU mirror
│   ├── anubis128_rijndael192_6r/         # Turnkey dual-GPU 6R Anubis-128 & 6R Rijndael-192 CUDA engines + CPU mirror
│   └── centered_dl_gpu/                  # Tensor-Core FP16 255^4 centered DL & 512-CP 5R Rijndael-256 GPU suite
├── verification/                         # Standalone per-theorem verification scripts
│   ├── verify_rijndael256_mc_law.py      # Theorem 2(1)-(3) diffusion, cosets, full 2^24 sweep, 6R--9R formulas
│   ├── verify_rijndael256_ks_solver.py   # Theorem 3 exact 2^16 KS solver (300 keys + live blind 7R recovery)
│   └── verify_512cp_5r_rijndael256_dl.py # Fast 16-bit/col CPU slice + Parseval z-score audit (512-CP 5R R256)
├── data/                                 # 7 archived machine-readable JSON logs of all live GPU & CPU runs
└── docs/                                 # Interactive bilingual (EN/PL) GitHub Pages visualizer (live JS crypto)
```

---

## Quick Verification (Any Laptop CPU, `< 40` Seconds)

The **only** CPU dependency is NumPy (zero OpenSSL / `libcrypto` DLLs required; `cupy` and `nvcc` are optional for GPU execution):

```bash
pip install -r requirements.txt
python3 verify_all.py
```

`verify_all.py` executes six independent verification gates (exiting with status `0` only if every assertion passes):
1. **Gate 0 (Official KATs):** Verifies official published test vectors for Rijndael-256 (14R KAT #1 & #2), Rijndael-192 (12R KAT #1 & #2), AES-128/192/256 (FIPS 197 C.1–C.3), and Anubis-128 (12R NESSIE) in pure Python + NumPy.
2. **Gate 1 (Theorem 1 — Deterministic 64-Bit Unsigned SWAR-FWHT):** Verifies wrapping `uint64` modulo-$2^{64}$ packing for **both** `(n,s,k) = (16,9,6)` across all `393,216` parity bits (`0` errors) and `(n,s,k) = (8,9,7)` across all `1,792` parity bits (`0` errors) against exact brute-force XOR convolution.
3. **Gate 2 (Theorem 2 — Rijndael-256 `MC`-Output Zero-Sum Law & Cosets):** Verifies exact R1→R2→R3 diffusion counts for all $r^* \in \{0,1,2,3\}$ across `20/20` random 256-bit keys, `SR4` alignment onto columns `{2, 6}`, $\mathcal{S}_{32}$ diagonal-0 $\to$ column-0 bijection, **Theorem 2(3)'s $\mathcal{S}_{128}$ $2^{96}$-coset decomposition**, and dynamic 21-step DFS schedule 6R–9R complexity formulas (`2^{40.35}`/`2^{40.91}` on 7R; `101.75 * 2^{168}` $\to$ `2^{166.67}` on 8R Opt. A & `2^{166.50}` on 9R; 8R Opt. B `18.0 GiB` single-pass at `D=T=2^{130.58}`, offline `2^{40.16}`, vs. `3.0 GiB` with `6x` re-querying at `2^{133.17}`; `2^{130.17}` B / `2^{130.64}` B; `2^{40.99}`/`2^{41.54}` on 6R siblings).
4. **Gate 3 (Theorem 3 — Exact `2^16` Algebraic Rijndael-256 KS Solver):** Verifies `300/300` random 256-bit keys across `r ∈ {6, 7, 8}` (4 bytes solved in `O(1)`, 16 free algebraic consistency bits, exact `2^16` remaining candidates) plus a **live blind 7-round 256-bit master-key recovery**.
5. **Gate 4 (Archived GPU/CPU Logs & `BlindOracle` Audit):** Independently re-encrypts every unseen `(P, C)` verification pair from all four live integral dual-Blackwell GPU JSON logs (`7R Rijndael-256 fast18g`, `7R Rijndael-256 strict3g`, `6R Anubis-128`, `6R Rijndael-192`) and all three local CPU blind runs (`6R Rijndael-256`, `5R Anubis-128`, `5R Rijndael-192`), verifies `exp4_512cp` (whose JSON stores no `(P, C)` pair) via deterministic `seed=20260604` master-key reproduction (`3aa74346...b7a5f9ac`, paired with Gate 5 Parseval checks), and statically audits all three `.cu` engines for strict `BlindOracle` private-key encapsulation, `cudaMemGetInfo` telemetry, and `--random-key` support.
6. **Gate 5 (Centered `255^4` DL & Parseval Identity):** Verifies strict zero-spike centered per-byte weights ($\tilde{f}_\nu(0) \equiv 0$) for Anubis-128 and AES/Rijndael and bit-for-bit Parseval squared-sum equivalence against explicit 8-bit FWHT.

### Standalone Per-Theorem Scripts

```bash
python3 verification/verify_rijndael256_mc_law.py        # Full 2^24 = 16,777,216-PT 6R sweep (~30-80 s; pass --fast to skip sweep)
python3 verification/verify_rijndael256_ks_solver.py     # Theorem 3 (300 random keys + live blind 7R recovery)
python3 verification/verify_512cp_5r_rijndael256_dl.py   # Fast 16-bit/col CPU slice + Parseval z-score audit (~2 s)
```

---

## Building and Running Local CPU Mirrors (C++17 + OpenMP)

Both CPU mirrors verify every bit-sliced kernel bit-for-bit against brute force, run full blind reduced-round key recoveries (`6R Rijndael-256`, `5R Anubis-128`, `5R Rijndael-192`), and verify live $2^{32}$-plaintext integral structures:

```bash
# 1. 7R Rijndael-256 CPU mirror (Linux/macOS g++ or Windows MSVC cl)
cd gpu_engines/rijndael256_7r
g++ -O3 -fopenmp -std=c++17 test_c_core_and_6r_e2e_local.cpp -o test_c_core_and_6r_e2e_local
# MSVC x64: cl /O2 /EHsc /openmp /std:c++17 test_c_core_and_6r_e2e_local.cpp /Fe:test_c_core_and_6r_e2e_local.exe
./test_c_core_and_6r_e2e_local

# 2. 6R Anubis-128 & 6R Rijndael-192 CPU mirror (AVX2 + OpenMP)
cd ../anubis128_rijndael192_6r
g++ -O3 -mavx2 -fopenmp -std=c++17 test_w8b_local.cpp -o test_w8b_local
# MSVC x64: cl /nologo /O2 /EHsc /arch:AVX2 /openmp /std:c++17 test_w8b_local.cpp /Fe:test_w8b_local.exe
./test_w8b_local
```

---

## Reproducing Live End-to-End GPU Attacks (NVIDIA CUDA 12/13)

All three dual-GPU CUDA C++17 engines support single-pass VRAM mode (`fast18g`/`fast12g`), low-VRAM mode (`strict3g`, `<= 3.00 GiB/GPU` analytical VRAM + pinned host RAM), a 2-second `--self-test-gpu` pre-flight check, live driver-level `cudaMemGetInfo` peak VRAM telemetry (`measured_peak_vram_gib_per_gpu`), and an optional OS-entropy `--random-key` mode alongside deterministic `--seed` runs.

### 1. Live 7-Round Rijndael-256 Full 256-Bit Master-Key Recovery (~6.6 min on 2× RTX PRO 6000 Blackwell)
```bash
cd gpu_engines/rijndael256_7r
python3 run_7r_rijndael256_e2e.py --self-test-gpu --gpus 0,1
python3 run_7r_rijndael256_e2e.py --rounds 7 --gpus 0,1 --mem-mode fast18g --seed 20260707
python3 run_7r_rijndael256_e2e.py --rounds 7 --gpus 0,1 --mem-mode strict3g --seed 99999999
# Optional unpredictable OS-entropy key:
python3 run_7r_rijndael256_e2e.py --rounds 7 --gpus 0,1 --mem-mode fast18g --random-key
```

### 2. Live 6-Round Anubis-128 (~98 s) & 6-Round Rijndael-192 (~153 s) Full Key Recovery
```bash
cd gpu_engines/anubis128_rijndael192_6r
python3 run_6r_anubis128_e2e.py --rounds 6 --gpus 0,1 --mem-mode fast12g --seed 20260801
python3 run_6r_rijndael192_e2e.py --rounds 6 --gpus 0,1 --mem-mode fast18g --seed 20260802
```

### 3. Live 512-CP 5-Round Rijndael-256 Recovery (4.93 s, full $2^{32}\times 8$ keys) & Centered `255^4` DL Benchmarks
```bash
cd gpu_engines/centered_dl_gpu
python3 gpu_centered_dl_benchmark.py --self-test
python3 gpu_centered_dl_benchmark.py --exp 4                      # Full 2^32 x 8 GPU recovery (512 CP, 4.93 s)
python3 gpu_centered_dl_benchmark.py --run-all --target-sigma 5.5
```

---

## License
Released under the MIT License (see `LICENSE`).
