"""
common_ciphers.py — Official Test-Vector-Verified Reference & Vectorized Library
for:
  1. ANUBIS        (12R..18R, 128-bit block, 128..320-bit key, GF(2^8)/0x11D, involutory S_K & H_4)
  2. AES-128/192/256 (10R/12R/14R, 128-bit block, GF(2^8)/0x11B, FIPS 197)
  3. RIJNDAEL-192  (12R, 192-bit block, 192-bit key, GF(2^8)/0x11B, ShiftRows=[0,1,2,3])
  4. RIJNDAEL-256  (14R, 256-bit block, 256-bit key, GF(2^8)/0x11B, ShiftRows=[0,1,3,4])

All official published test vectors are asserted on `--self-test` (exit code 0).
"""
from __future__ import annotations
import os
import sys
import numpy as np

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# 1. FINITE FIELDS GF(2^8): 0x11D (Anubis) and 0x11B (AES/Rijndael-192/256)
# =============================================================================

def _build_gf_tables(poly: int):
    mul = np.zeros((256, 256), dtype=np.uint8)
    for a in range(256):
        for b in range(256):
            r = 0
            aa = a
            bb = b
            for _ in range(8):
                if bb & 1:
                    r ^= aa
                hi = aa & 0x80
                aa = (aa << 1) & 0xFF
                if hi:
                    aa ^= (poly & 0xFF)
                bb >>= 1
            mul[a, b] = r
    inv = np.zeros(256, dtype=np.uint8)
    for a in range(1, 256):
        for b in range(1, 256):
            if mul[a, b] == 1:
                inv[a] = b
                break
    return mul, inv


MUL_11D, INV_11D = _build_gf_tables(0x11D)
MUL_11B, INV_11B = _build_gf_tables(0x11B)


def gf_pow(mul_tbl: np.ndarray, base: int, exp: int) -> int:
    r = 1
    for _ in range(exp):
        r = int(mul_tbl[r, base])
    return r


# =============================================================================
# 2. S-BOXES: S_K (Anubis tweaked P/Q involution) & S_AES (FIPS 197)
# =============================================================================

P_BOX = [0x3, 0xF, 0xE, 0x0, 0x5, 0x4, 0xB, 0xC, 0xD, 0xA, 0x9, 0x6, 0x7, 0x8, 0x2, 0x1]
Q_BOX = [0x9, 0xE, 0x5, 0x6, 0xA, 0x2, 0x3, 0xC, 0xF, 0x0, 0x4, 0xD, 0x7, 0xB, 0x1, 0x8]


def _build_sk_sbox() -> np.ndarray:
    s = np.zeros(256, dtype=np.uint8)
    for x in range(256):
        u, v = (x >> 4) & 0xF, x & 0xF
        a, b = P_BOX[u], Q_BOX[v]
        u1 = (a & 0xC) | (b >> 2)
        v1 = ((a & 0x3) << 2) | (b & 0x3)
        a2, b2 = Q_BOX[u1], P_BOX[v1]
        u2 = (a2 & 0xC) | (b2 >> 2)
        v2 = ((a2 & 0x3) << 2) | (b2 & 0x3)
        s[x] = (P_BOX[u2] << 4) | Q_BOX[v2]
    return s


def _build_aes_sbox() -> tuple[np.ndarray, np.ndarray]:
    s = np.zeros(256, dtype=np.uint8)
    for x in range(256):
        inv = int(INV_11B[x])
        y = (
            inv
            ^ (((inv << 1) | (inv >> 7)) & 0xFF)
            ^ (((inv << 2) | (inv >> 6)) & 0xFF)
            ^ (((inv << 3) | (inv >> 5)) & 0xFF)
            ^ (((inv << 4) | (inv >> 4)) & 0xFF)
            ^ 0x63
        )
        s[x] = y
    si = np.zeros(256, dtype=np.uint8)
    si[s] = np.arange(256, dtype=np.uint8)
    return s, si


S_K = _build_sk_sbox()
S_K_INV = S_K.copy()  # Involutory: S_K[S_K[x]] == x
S_AES, S_AES_INV = _build_aes_sbox()
PARITY8 = np.array([bin(i).count("1") & 1 for i in range(256)], dtype=np.uint8)


# =============================================================================
# 3. MDS DIFFUSION MATRICES
# =============================================================================

# Anubis 4x4 involutory Hadamard MDS over 0x11D
AN_H_ROW0 = [0x01, 0x02, 0x04, 0x06]
AN_H = np.array([[AN_H_ROW0[i ^ j] for j in range(4)] for i in range(4)], dtype=np.uint8)

# AES / Rijndael-256 4x4 circulant MixColumns & InvMixColumns over 0x11B
# State column vector y = AES_MC @ x, where row 0 is [2, 3, 1, 1]
AES_MC = np.array([
    [0x02, 0x03, 0x01, 0x01],
    [0x01, 0x02, 0x03, 0x01],
    [0x01, 0x01, 0x02, 0x03],
    [0x03, 0x01, 0x01, 0x02],
], dtype=np.uint8)

AES_IMC = np.array([
    [0x0E, 0x0B, 0x0D, 0x09],
    [0x09, 0x0E, 0x0B, 0x0D],
    [0x0D, 0x09, 0x0E, 0x0B],
    [0x0B, 0x0D, 0x09, 0x0E],
], dtype=np.uint8)


def gf_matmul(A: np.ndarray, B: np.ndarray, mul_tbl: np.ndarray) -> np.ndarray:
    m, k = A.shape
    k2, n = B.shape
    assert k == k2
    C = np.zeros((m, n), dtype=np.uint8)
    for i in range(m):
        for j in range(n):
            acc = 0
            for t in range(k):
                acc ^= int(mul_tbl[A[i, t], B[t, j]])
            C[i, j] = acc
    return C


# =============================================================================
# 4. ANUBIS (Tweaked NESSIE Finalist: R=8+N, 128b block, 128..320b key, 0x11D)
# =============================================================================

AN_OMEGA_BASES = [1, 2, 6, 8]


def an_theta_batch(states: np.ndarray) -> np.ndarray:
    """Apply 4x4 involutory MDS AN_H to each 4-byte row of shape (N, 4, 4) uint8."""
    out = np.zeros_like(states)
    for j in range(4):
        acc = MUL_11D[states[:, :, 0], AN_H[0, j]].copy()
        for k in range(1, 4):
            acc ^= MUL_11D[states[:, :, k], AN_H[k, j]]
        out[:, :, j] = acc
    return out


def an_expand_key(master_key: bytes, rounds: int | None = None) -> np.ndarray:
    """
    Exact tweaked NESSIE Anubis key schedule (Barreto-Rijmen):
      N = len(key)//4 in {4..10}, default R = 8 + N.
      Returns shape (R+1, 4, 4) uint8 encryption round keys.
    """
    assert len(master_key) in (16, 20, 24, 28, 32, 36, 40)
    N = len(master_key) // 4
    R = (8 + N) if rounds is None else rounds
    kappa = np.frombuffer(master_key, dtype=np.uint8).reshape(N, 4).copy()
    # Precompute Vandermonde V[i, k] = [1, 2, 6, 8][i]^k over 0x11D
    V = np.array([[gf_pow(MUL_11D, AN_OMEGA_BASES[i], k) for k in range(N)] for i in range(4)], dtype=np.uint8)
    rks = np.zeros((R + 1, 4, 4), dtype=np.uint8)
    for r in range(R + 1):
        # Key selection: gamma -> omega (V @ g) -> tau (transpose)
        g = S_K[kappa]  # (N, 4)
        K = np.zeros((4, 4), dtype=np.uint8)
        for i in range(4):
            for j in range(4):
                acc = 0
                for k in range(N):
                    acc ^= int(MUL_11D[V[i, k], g[k, j]])
                K[j, i] = acc  # transpose tau
        rks[r] = K
        if r == R:
            break
        # Key evolution: pi (col j shifted down by j mod N) -> gamma -> theta -> xor rc[r] into row 0
        shifted = np.zeros_like(kappa)
        for j in range(4):
            for i in range(N):
                shifted[i, j] = kappa[(i - j) % N, j]
        nxt = an_theta_batch(S_K[shifted].reshape(1, N, 4))[0]
        for j in range(4):
            nxt[0, j] ^= S_K[4 * r + j]
        kappa = nxt
    return rks


def an_encrypt_batch(pts: np.ndarray, rks: np.ndarray, rounds: int = 12,
                     sbox: np.ndarray = S_K, final_linear: bool = False) -> np.ndarray:
    """
    Encrypt shape (N, 16) or (N, 4, 4) uint8 plaintexts with r-round Anubis.
    Round r: gamma (S) -> tau (transpose) -> theta (row * H_4, omitted on final round unless final_linear) -> sigma (XOR K^r).
    """
    flat = (pts.ndim == 2)
    x = pts.reshape(-1, 4, 4) ^ rks[0]
    for r in range(1, rounds + 1):
        x = sbox[x]
        x = x.transpose(0, 2, 1)  # tau (involutory transpose)
        if r < rounds or final_linear:
            x = an_theta_batch(x)
        x = x ^ rks[r]
    return x.reshape(-1, 16) if flat else x


def an_decrypt_batch(cts: np.ndarray, rks: np.ndarray, rounds: int = 12,
                     sbox_inv: np.ndarray = S_K_INV, final_linear: bool = False) -> np.ndarray:
    flat = (cts.ndim == 2)
    x = cts.reshape(-1, 4, 4).copy()
    for r in range(rounds, 0, -1):
        x = x ^ rks[r]
        if r < rounds or final_linear:
            x = an_theta_batch(x)
        x = x.transpose(0, 2, 1)
        x = sbox_inv[x]
    x = x ^ rks[0]
    return x.reshape(-1, 16) if flat else x


# =============================================================================
# 5. AES-128 / 192 / 256 (FIPS 197), RIJNDAEL-192 & RIJNDAEL-256 (Nb=6,8)
# =============================================================================

AES_RCON = [0x01]
for _ in range(30):
    AES_RCON.append(int(MUL_11B[AES_RCON[-1], 2]))

RIJNDAEL_SHIFT = {4: (0, 1, 2, 3), 6: (0, 1, 2, 3), 8: (0, 1, 3, 4)}


def rijndael_expand_key(master_key: bytes, Nb: int = 4, rounds: int | None = None) -> np.ndarray:
    """
    Exact Rijndael / FIPS 197 key schedule.
    State layout: column-major shape (4, Nb), where byte index idx = 4*col + row.
    Returns shape (Nr+1, 4, Nb) uint8 round keys.
    """
    Nk = len(master_key) // 4
    assert Nk in (4, 6, 8) and Nb in (4, 6, 8)
    Nr = (max(Nb, Nk) + 6) if rounds is None else rounds
    w = [list(master_key[4 * i : 4 * i + 4]) for i in range(Nk)]
    for i in range(Nk, Nb * (Nr + 1)):
        temp = list(w[i - 1])
        if i % Nk == 0:
            temp = [int(S_AES[temp[(j + 1) % 4]]) for j in range(4)]
            temp[0] ^= AES_RCON[i // Nk - 1]
        elif Nk > 6 and (i % Nk == 4):
            temp = [int(S_AES[b]) for b in temp]
        w.append([w[i - Nk][j] ^ temp[j] for j in range(4)])
    rks = np.zeros((Nr + 1, 4, Nb), dtype=np.uint8)
    for r in range(Nr + 1):
        for c in range(Nb):
            for row in range(4):
                rks[r, row, c] = w[r * Nb + c][row]
    return rks


def rijndael_shift_rows(x: np.ndarray, Nb: int, inv: bool = False) -> np.ndarray:
    offs = RIJNDAEL_SHIFT[Nb]
    out = np.empty_like(x)
    for row in range(4):
        sh = offs[row]
        if sh == 0:
            out[:, row, :] = x[:, row, :]
        else:
            out[:, row, :] = np.roll(x[:, row, :], sh if inv else -sh, axis=1)
    return out


def rijndael_mix_columns(x: np.ndarray, inv: bool = False) -> np.ndarray:
    M = AES_IMC if inv else AES_MC
    out = np.zeros_like(x)
    for r in range(4):
        acc = MUL_11B[M[r, 0], x[:, 0, :]].copy()
        for k in range(1, 4):
            acc ^= MUL_11B[M[r, k], x[:, k, :]]
        out[:, r, :] = acc
    return out


def rijndael_encrypt_batch(pts: np.ndarray, rks: np.ndarray, Nb: int = 4, rounds: int = 10,
                           sbox: np.ndarray = S_AES, final_linear: bool = False) -> np.ndarray:
    """
    Encrypt shape (N, 4*Nb) [column-major byte order] or (N, 4, Nb) uint8.
    """
    flat = (pts.ndim == 2)
    if flat:
        # column-major: byte 4*c + r -> state[r, c]
        x = pts.reshape(-1, Nb, 4).transpose(0, 2, 1) ^ rks[0]
    else:
        x = pts ^ rks[0]
    for r in range(1, rounds + 1):
        x = sbox[x]
        x = rijndael_shift_rows(x, Nb, inv=False)
        if r < rounds or final_linear:
            x = rijndael_mix_columns(x, inv=False)
        x = x ^ rks[r]
    return x.transpose(0, 2, 1).reshape(-1, 4 * Nb) if flat else x


def rijndael_decrypt_batch(cts: np.ndarray, rks: np.ndarray, Nb: int = 4, rounds: int = 10,
                           sbox_inv: np.ndarray = S_AES_INV, final_linear: bool = False) -> np.ndarray:
    flat = (cts.ndim == 2)
    if flat:
        x = cts.reshape(-1, Nb, 4).transpose(0, 2, 1).copy()
    else:
        x = cts.copy()
    for r in range(rounds, 0, -1):
        x = x ^ rks[r]
        if r < rounds or final_linear:
            x = rijndael_mix_columns(x, inv=True)
        x = rijndael_shift_rows(x, Nb, inv=True)
        x = sbox_inv[x]
    x = x ^ rks[0]
    return x.transpose(0, 2, 1).reshape(-1, 4 * Nb) if flat else x


# =============================================================================
# 6. OFFICIAL PUBLISHED TEST VECTOR SUITE (EXIT CODE 0 ASSERTIONS!)
# =============================================================================

def run_all_official_self_tests(verbose: bool = True) -> dict:
    # 1. Primitive checks
    assert np.all(S_K[S_K] == np.arange(256, dtype=np.uint8)), "S_K not involutory!"
    assert np.all(S_AES_INV[S_AES] == np.arange(256, dtype=np.uint8)), "S_AES inverse mismatch!"
    assert np.array_equal(gf_matmul(AN_H, AN_H, MUL_11D), np.eye(4, dtype=np.uint8)), "AN_H^2 != I_4!"
    assert np.array_equal(gf_matmul(AES_MC, AES_IMC, MUL_11B), np.eye(4, dtype=np.uint8)), "AES MC*IMC != I_4!"

    # Check Anubis T0 table prefix against Linux kernel crypto/anubis.c: T0[0]=0xba69d2bb, T0[1]=0x54a84de5
    t0_0 = [int(MUL_11D[S_K[0], c]) for c in AN_H_ROW0]
    t0_1 = [int(MUL_11D[S_K[1], c]) for c in AN_H_ROW0]
    assert bytes(t0_0).hex() == "ba69d2bb" and bytes(t0_1).hex() == "54a84de5"

    # 2. ANUBIS (12R, 128b, 128b key) — Official NESSIE / Linux kernel testmgr.h test vector
    an_k = bytes.fromhex("fe" * 16)
    an_p = np.frombuffer(bytes.fromhex("fe" * 16), dtype=np.uint8).reshape(1, 16)
    an_rks = an_expand_key(an_k, rounds=12)
    an_c = an_encrypt_batch(an_p, an_rks, rounds=12)
    assert bytes(an_c[0].tolist()).hex() == "6dc5daa2267d626f08b7528e6e6e8690", f"Anubis TV fail: {bytes(an_c[0].tolist()).hex()}"
    assert np.array_equal(an_decrypt_batch(an_c, an_rks, rounds=12), an_p)
    # Also round-trip Anubis-160/192/256/320
    rng = np.random.default_rng(20260401)
    for kbytes, nr in [(20, 13), (24, 14), (32, 16), (40, 18)]:
        mk = bytes(rng.integers(0, 256, size=kbytes, dtype=np.uint8).tolist())
        pt = rng.integers(0, 256, size=(8, 16), dtype=np.uint8)
        rks = an_expand_key(mk)
        assert rks.shape == (nr + 1, 4, 4)
        ct = an_encrypt_batch(pt, rks, rounds=nr)
        assert np.array_equal(an_decrypt_batch(ct, rks, rounds=nr), pt)

    # 4. AES-128 / AES-192 / AES-256 — Official FIPS 197 Appendix C.1, C.2, C.3
    aes_pt = np.frombuffer(bytes.fromhex("00112233445566778899aabbccddeeff"), dtype=np.uint8).reshape(1, 16)
    for name, khx, nr, exp in [
        ("AES-128", "000102030405060708090a0b0c0d0e0f", 10, "69c4e0d86a7b0430d8cdb78070b4c55a"),
        ("AES-192", "000102030405060708090a0b0c0d0e0f1011121314151617", 12, "dda97ca4864cdfe06eaf70a0ec0d7191"),
        ("AES-256", "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f", 14, "8ea2b7ca516745bfeafc49904b496089"),
    ]:
        rks = rijndael_expand_key(bytes.fromhex(khx), Nb=4, rounds=nr)
        ct = rijndael_encrypt_batch(aes_pt, rks, Nb=4, rounds=nr)
        assert bytes(ct[0].tolist()).hex() == exp, f"{name} FIPS 197 TV fail!"
        assert np.array_equal(rijndael_decrypt_batch(ct, rks, Nb=4, rounds=nr), aes_pt)

    # 5. RIJNDAEL-192 (12R, 192b block, 192b key) — Two Official Design of Rijndael KAT vectors
    r192_k0 = bytes(24)
    r192_p0 = np.zeros((1, 24), dtype=np.uint8)
    r192_rks0 = rijndael_expand_key(r192_k0, Nb=6, rounds=12)
    r192_c0 = rijndael_encrypt_batch(r192_p0, r192_rks0, Nb=6, rounds=12)
    assert bytes(r192_c0[0].tolist()).hex() == "c6348be20007bac4a8bd62890c8147a2432e760e9a9f9ab8"
    assert np.array_equal(rijndael_decrypt_batch(r192_c0, r192_rks0, Nb=6, rounds=12), r192_p0)

    r192_k1 = bytes(range(24))
    r192_p1 = np.frombuffer(r192_k1, dtype=np.uint8).reshape(1, 24)
    r192_rks1 = rijndael_expand_key(r192_k1, Nb=6, rounds=12)
    r192_c1 = rijndael_encrypt_batch(r192_p1, r192_rks1, Nb=6, rounds=12)
    assert bytes(r192_c1[0].tolist()).hex() == "7a5a73c8fbdbb2aa6866cc951b3e059a631cfefc09c424cf"
    assert np.array_equal(rijndael_decrypt_batch(r192_c1, r192_rks1, Nb=6, rounds=12), r192_p1)

    # 6. RIJNDAEL-256 (14R, 256b block, 256b key) — Two Official Design of Rijndael / KAT vectors
    r256_k1 = bytes.fromhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f")
    r256_p1 = np.frombuffer(r256_k1, dtype=np.uint8).reshape(1, 32)
    r256_rks1 = rijndael_expand_key(r256_k1, Nb=8, rounds=14)
    r256_c1 = rijndael_encrypt_batch(r256_p1, r256_rks1, Nb=8, rounds=14)
    assert bytes(r256_c1[0].tolist()).hex() == "623d2bd4ca3796dc3d02ecf2f37fb637fd3da58509cebb67ab9265b04db51e7d"
    assert np.array_equal(rijndael_decrypt_batch(r256_c1, r256_rks1, Nb=8, rounds=14), r256_p1)

    r256_k0 = bytes(32)
    r256_p0 = np.zeros((1, 32), dtype=np.uint8)
    r256_rks0 = rijndael_expand_key(r256_k0, Nb=8, rounds=14)
    r256_c0 = rijndael_encrypt_batch(r256_p0, r256_rks0, Nb=8, rounds=14)
    assert bytes(r256_c0[0].tolist()).hex() == "c6227e7740b7e53b5cb77865278eab0726f62366d9aabad908936123a1fc8af3"
    assert np.array_equal(rijndael_decrypt_batch(r256_c0, r256_rks0, Nb=8, rounds=14), r256_p0)

    if verbose:
        print("[SELF-TEST PASS] ALL OFFICIAL TEST VECTORS VERIFIED (exit 0):")
        print("  - ANUBIS (12R, 128b/128b, 0x11D) : 6dc5daa2267d626f08b7528e6e6e8690 [PASS] (+160..320b round-trip)")
        print("  - AES-128 (FIPS 197 App C.1)     : 69c4e0d86a7b0430d8cdb78070b4c55a [PASS]")
        print("  - AES-192 (FIPS 197 App C.2)     : dda97ca4864cdfe06eaf70a0ec0d7191 [PASS]")
        print("  - AES-256 (FIPS 197 App C.3)     : 8ea2b7ca516745bfeafc49904b496089 [PASS]")
        print("  - RIJNDAEL-192 (00..00 & 00..17) : c6348be2...9ab8 & 7a5a73c8...24cf [PASS]")
        print("  - RIJNDAEL-256 (00..1f & 00..00) : 623d2bd4...51e7d & c6227e77...8af3 [PASS]")

    return {
        "anubis_tv": "6dc5daa2267d626f08b7528e6e6e8690",
        "aes128_tv": "69c4e0d86a7b0430d8cdb78070b4c55a",
        "aes192_tv": "dda97ca4864cdfe06eaf70a0ec0d7191",
        "aes256_tv": "8ea2b7ca516745bfeafc49904b496089",
        "rijndael192_tv0": "c6348be20007bac4a8bd62890c8147a2432e760e9a9f9ab8",
        "rijndael192_tv1": "7a5a73c8fbdbb2aa6866cc951b3e059a631cfefc09c424cf",
        "rijndael256_tv1": "623d2bd4ca3796dc3d02ecf2f37fb637fd3da58509cebb67ab9265b04db51e7d",
        "rijndael256_tv0": "c6227e7740b7e53b5cb77865278eab0726f62366d9aabad908936123a1fc8af3",
    }


if __name__ == "__main__":
    run_all_official_self_tests(verbose=True)
