#pragma once
/*
 * anubis128_common.h
 * ============================================================================
 * Shared C++17 / CUDA exact reference & fast 32-bit T-table implementation of
 * Official Tweaked NESSIE Anubis-128 (12R full, 128-bit block, 128-bit key,
 * GF(2^8)/0x11D, involutory S_K & H_4 = had(1,2,4,6)), plus exact O(1)
 * single-K_r -> 128-bit Master-Key inversion and Official NESSIE / Linux
 * testmgr.h KAT gate.
 *
 * State layout (matches Barreto-Rijmen NESSIE spec & common_ciphers.py):
 *   Row-major 4x4 byte matrix X[row][col] = pt[4*row + col].
 *   Packed as 4 uint32_t row words:
 *     s[row] = X[row][0] | (X[row][1]<<8) | (X[row][2]<<16) | (X[row][3]<<24).
 *
 * Round structure (final_linear = false, standard NESSIE Anubis):
 *   Whitening: X_0 = P ^ K_0
 *   Round r = 1..R-1: gamma (S_K) -> tau (transpose) -> theta (row * H_4) -> sigma[K_r]
 *   Final Round R   : gamma (S_K) -> tau (transpose) -> sigma[K_R]  (NO theta!)
 *
 * Compiles cleanly under both NVCC (CUDA C++17) and host C++17 (MSVC/GCC).
 * ============================================================================
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#define AN128_HD __host__ __device__ __forceinline__
#define AN128_RESTRICT __restrict__
#define AN128_UNROLL _Pragma("unroll")
#elif defined(_MSC_VER)
#define AN128_HD static inline
#define AN128_RESTRICT __restrict
#define AN128_UNROLL
#else
#define AN128_HD static inline
#define AN128_RESTRICT __restrict__
#define AN128_UNROLL
#endif

namespace an128 {

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

static constexpr u8 P_BOX[16] = {
    0x3, 0xF, 0xE, 0x0, 0x5, 0x4, 0xB, 0xC,
    0xD, 0xA, 0x9, 0x6, 0x7, 0x8, 0x2, 0x1
};
static constexpr u8 Q_BOX[16] = {
    0x9, 0xE, 0x5, 0x6, 0xA, 0x2, 0x3, 0xC,
    0xF, 0x0, 0x4, 0xD, 0x7, 0xB, 0x1, 0x8
};

// Involutory symmetric Hadamard MDS H_4 = had(1, 2, 4, 6) over GF(2^8)/0x11D
static constexpr u8 H4_MAT[4][4] = {
    {0x01, 0x02, 0x04, 0x06},
    {0x02, 0x01, 0x06, 0x04},
    {0x04, 0x06, 0x01, 0x02},
    {0x06, 0x04, 0x02, 0x01},
};

static constexpr u8 OMEGA_BASES[4] = {0x01, 0x02, 0x06, 0x08};

AN128_HD u8 xtime_11d(u8 x) {
    return (u8)((x << 1) ^ ((x & 0x80u) ? 0x1Du : 0x00u));
}

AN128_HD u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Tables {
    u8  mul[256][256];
    u8  inv[256];
    u8  sbox[256];      // S_K (involutory)
    u8  sinv[256];      // identical to sbox
    u8  V[4][4];        // Vandermonde omega matrix
    u8  V_inv[4][4];    // Exact inverse over GF(2^8)/0x11D
    u32 te0[256];
    u32 te1[256];
    u32 te2[256];
    u32 te3[256];
    u8  T[4][4][256];
    u8  Tinv[4][4][256];
    int16_t sinv_wht[8][256];
    u32 sinv_bitmask[8][256][8];

    void init() {
        for (int a = 0; a < 256; ++a) {
            for (int b = 0; b < 256; ++b) {
                u8 r = 0, aa = (u8)a, bb = (u8)b;
                for (int k = 0; k < 8; ++k) {
                    if (bb & 1u) r ^= aa;
                    aa = xtime_11d(aa);
                    bb >>= 1;
                }
                mul[a][b] = r;
            }
        }
        inv[0] = 0;
        for (int a = 1; a < 256; ++a) {
            for (int b = 1; b < 256; ++b) {
                if (mul[a][b] == 1) {
                    inv[a] = (u8)b;
                    break;
                }
            }
        }

        for (int x = 0; x < 256; ++x) {
            u8 u = (u8)((x >> 4) & 0xF), v = (u8)(x & 0xF);
            u8 a = P_BOX[u], b = Q_BOX[v];
            u8 u1 = (u8)((a & 0xCu) | (b >> 2));
            u8 v1 = (u8)(((a & 0x3u) << 2) | (b & 0x3u));
            u8 a2 = Q_BOX[u1], b2 = P_BOX[v1];
            u8 u2 = (u8)((a2 & 0xCu) | (b2 >> 2));
            u8 v2 = (u8)(((a2 & 0x3u) << 2) | (b2 & 0x3u));
            u8 y = (u8)((P_BOX[u2] << 4) | Q_BOX[v2]);
            sbox[x] = y;
            sinv[x] = y;
        }
        for (int x = 0; x < 256; ++x) {
            if (sbox[sbox[x]] != (u8)x) {
                fprintf(stderr, "[FATAL] S_K not involutory at x=%d!\n", x);
                std::exit(1);
            }
        }

        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                u8 acc = 0;
                for (int k = 0; k < 4; ++k) acc ^= mul[H4_MAT[i][k]][H4_MAT[k][j]];
                if (acc != (u8)(i == j ? 1 : 0)) {
                    fprintf(stderr, "[FATAL] H_4 not involutory!\n");
                    std::exit(1);
                }
            }
        }
        for (int i = 0; i < 4; ++i) {
            u8 p = 1;
            for (int k = 0; k < 4; ++k) {
                V[i][k] = p;
                p = mul[p][OMEGA_BASES[i]];
            }
        }
        u8 aug[4][8];
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                aug[i][j]     = V[i][j];
                aug[i][4 + j] = (u8)(i == j ? 1 : 0);
            }
        }
        for (int c = 0; c < 4; ++c) {
            int piv = -1;
            for (int r = c; r < 4; ++r) if (aug[r][c] != 0) { piv = r; break; }
            if (piv < 0) { fprintf(stderr, "[FATAL] Singular Vandermonde V!\n"); std::exit(1); }
            if (piv != c) {
                for (int j = 0; j < 8; ++j) { u8 tmp = aug[c][j]; aug[c][j] = aug[piv][j]; aug[piv][j] = tmp; }
            }
            u8 ip = inv[aug[c][c]];
            for (int j = 0; j < 8; ++j) aug[c][j] = mul[aug[c][j]][ip];
            for (int r = 0; r < 4; ++r) {
                if (r != c && aug[r][c] != 0) {
                    u8 fac = aug[r][c];
                    for (int j = 0; j < 8; ++j) aug[r][j] ^= mul[fac][aug[c][j]];
                }
            }
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                V_inv[i][j] = aug[i][4 + j];

        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                u8 acc = 0;
                for (int k = 0; k < 4; ++k) acc ^= mul[V_inv[i][k]][V[k][j]];
                if (acc != (u8)(i == j ? 1 : 0)) {
                    fprintf(stderr, "[FATAL] V_inv * V != I_4!\n");
                    std::exit(1);
                }
            }
        }

        for (int x = 0; x < 256; ++x) {
            u8 y = sbox[x];
            auto pack_row = [&](int k) -> u32 {
                return (u32)mul[y][H4_MAT[k][0]]
                     | ((u32)mul[y][H4_MAT[k][1]] << 8)
                     | ((u32)mul[y][H4_MAT[k][2]] << 16)
                     | ((u32)mul[y][H4_MAT[k][3]] << 24);
            };
            te0[x] = pack_row(0);
            te1[x] = pack_row(1);
            te2[x] = pack_row(2);
            te3[x] = pack_row(3);
        }

        for (int q = 0; q < 4; ++q) {
            for (int k = 0; k < 4; ++k) {
                u8 coeff = H4_MAT[q][k];
                for (int x = 0; x < 256; ++x) {
                    u8 u = mul[coeff][sinv[x]];
                    T[q][k][x] = u;
                    Tinv[q][k][u] = (u8)x;
                }
            }
        }

        for (int b = 0; b < 8; ++b) {
            int tmp[256];
            for (int x = 0; x < 256; ++x) tmp[x] = (sinv[x] >> b) & 1;
            for (int step = 1; step < 256; step <<= 1) {
                for (int base = 0; base < 256; base += (step << 1)) {
                    for (int k = 0; k < step; ++k) {
                        int a0 = tmp[base + k];
                        int a1 = tmp[base + k + step];
                        tmp[base + k]        = a0 + a1;
                        tmp[base + k + step] = a0 - a1;
                    }
                }
            }
            for (int x = 0; x < 256; ++x) sinv_wht[b][x] = (int16_t)tmp[x];
        }

        for (int b = 0; b < 8; ++b) {
            for (int kp = 0; kp < 256; ++kp) {
                for (int w = 0; w < 8; ++w) {
                    u32 mask = 0;
                    for (int bit = 0; bit < 32; ++bit) {
                        int a = (w << 5) | bit;
                        if ((sinv[a ^ kp] >> b) & 1u) mask |= (1u << bit);
                    }
                    sinv_bitmask[b][kp][w] = mask;
                }
            }
        }
    }
};

static inline void expand_key(const Tables& tbl, const u8 mk[16], int rounds, u32 rk_out[][4]) {
    u8 kappa[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            kappa[i][j] = mk[4 * i + j];

    for (int r = 0; r <= rounds; ++r) {
        u8 g[4][4], K[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                g[i][j] = tbl.sbox[kappa[i][j]];
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                u8 acc = 0;
                for (int k = 0; k < 4; ++k) acc ^= tbl.mul[tbl.V[i][k]][g[k][j]];
                K[j][i] = acc;
            }
        }
        for (int row = 0; row < 4; ++row) {
            rk_out[r][row] = (u32)K[row][0]
                           | ((u32)K[row][1] << 8)
                           | ((u32)K[row][2] << 16)
                           | ((u32)K[row][3] << 24);
        }
        if (r == rounds) break;

        u8 sh[4][4], nxt[4][4];
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i)
                sh[i][j] = tbl.sbox[kappa[(i - j) & 3][j]];
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                u8 acc = 0;
                for (int k = 0; k < 4; ++k) acc ^= tbl.mul[sh[i][k]][H4_MAT[k][j]];
                nxt[i][j] = acc;
            }
        }
        for (int j = 0; j < 4; ++j) nxt[0][j] ^= tbl.sbox[4 * r + j];
        memcpy(kappa, nxt, 16);
    }
}

static inline void invert_ks_from_single_rk(const Tables& tbl, const u8 Kr[4][4], int r, u8 mk_out[16]) {
    u8 kappa[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            u8 acc = 0;
            for (int k = 0; k < 4; ++k) acc ^= tbl.mul[tbl.V_inv[i][k]][Kr[j][k]];
            kappa[i][j] = tbl.sbox[acc];
        }
    }
    for (int t = r - 1; t >= 0; --t) {
        for (int j = 0; j < 4; ++j) kappa[0][j] ^= tbl.sbox[4 * t + j];
        u8 tmp[4][4], prev[4][4];
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                u8 acc = 0;
                for (int k = 0; k < 4; ++k) acc ^= tbl.mul[kappa[i][k]][H4_MAT[k][j]];
                tmp[i][j] = tbl.sbox[acc];
            }
        }
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i)
                prev[(i - j) & 3][j] = tmp[i][j];
        memcpy(kappa, prev, 16);
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            mk_out[4 * i + j] = kappa[i][j];
}

AN128_HD void encrypt_ttable(
    const u32 pt_row[4],
    u32 ct_row[4],
    const u32* AN128_RESTRICT rk_flat,
    const u32* AN128_RESTRICT te0,
    const u32* AN128_RESTRICT te1,
    const u32* AN128_RESTRICT te2,
    const u32* AN128_RESTRICT te3,
    const u8*  AN128_RESTRICT sbox,
    int rounds
) {
    u32 s0 = pt_row[0] ^ rk_flat[0];
    u32 s1 = pt_row[1] ^ rk_flat[1];
    u32 s2 = pt_row[2] ^ rk_flat[2];
    u32 s3 = pt_row[3] ^ rk_flat[3];

    for (int r = 1; r < rounds; ++r) {
        const u32* rk = rk_flat + 4 * r;
        u32 t0 = te0[ s0        & 0xFFu] ^ te1[ s1        & 0xFFu] ^ te2[ s2        & 0xFFu] ^ te3[ s3        & 0xFFu] ^ rk[0];
        u32 t1 = te0[(s0 >>  8) & 0xFFu] ^ te1[(s1 >>  8) & 0xFFu] ^ te2[(s2 >>  8) & 0xFFu] ^ te3[(s3 >>  8) & 0xFFu] ^ rk[1];
        u32 t2 = te0[(s0 >> 16) & 0xFFu] ^ te1[(s1 >> 16) & 0xFFu] ^ te2[(s2 >> 16) & 0xFFu] ^ te3[(s3 >> 16) & 0xFFu] ^ rk[2];
        u32 t3 = te0[(s0 >> 24) & 0xFFu] ^ te1[(s1 >> 24) & 0xFFu] ^ te2[(s2 >> 24) & 0xFFu] ^ te3[(s3 >> 24) & 0xFFu] ^ rk[3];
        s0 = t0; s1 = t1; s2 = t2; s3 = t3;
    }

    const u32* rkl = rk_flat + 4 * rounds;
    ct_row[0] = ((u32)sbox[ s0        & 0xFFu] | ((u32)sbox[ s1        & 0xFFu] << 8)
              | ((u32)sbox[ s2        & 0xFFu] << 16) | ((u32)sbox[ s3        & 0xFFu] << 24)) ^ rkl[0];
    ct_row[1] = ((u32)sbox[(s0 >>  8) & 0xFFu] | ((u32)sbox[(s1 >>  8) & 0xFFu] << 8)
              | ((u32)sbox[(s2 >>  8) & 0xFFu] << 16) | ((u32)sbox[(s3 >>  8) & 0xFFu] << 24)) ^ rkl[1];
    ct_row[2] = ((u32)sbox[(s0 >> 16) & 0xFFu] | ((u32)sbox[(s1 >> 16) & 0xFFu] << 8)
              | ((u32)sbox[(s2 >> 16) & 0xFFu] << 16) | ((u32)sbox[(s3 >> 16) & 0xFFu] << 24)) ^ rkl[2];
    ct_row[3] = ((u32)sbox[(s0 >> 24) & 0xFFu] | ((u32)sbox[(s1 >> 24) & 0xFFu] << 8)
              | ((u32)sbox[(s2 >> 24) & 0xFFu] << 16) | ((u32)sbox[(s3 >> 24) & 0xFFu] << 24)) ^ rkl[3];
}

static inline void encrypt_ref(const Tables& tbl, const u8 pt[16], u8 ct[16], const u32 rk[][4], int rounds) {
    u8 s[4][4], t[4][4];
    for (int r = 0; r < 4; ++r) {
        u32 w = rk[0][r];
        for (int c = 0; c < 4; ++c) s[r][c] = (u8)(pt[4 * r + c] ^ ((w >> (8 * c)) & 0xFFu));
    }
    for (int rnd = 1; rnd <= rounds; ++rnd) {
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                t[r][c] = tbl.sbox[s[c][r]];
        if (rnd < rounds) {
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    u8 acc = 0;
                    for (int k = 0; k < 4; ++k) acc ^= tbl.mul[t[r][k]][H4_MAT[k][c]];
                    s[r][c] = acc;
                }
            }
        } else {
            memcpy(s, t, 16);
        }
        for (int r = 0; r < 4; ++r) {
            u32 w = rk[rnd][r];
            for (int c = 0; c < 4; ++c) s[r][c] ^= (u8)((w >> (8 * c)) & 0xFFu);
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            ct[4 * r + c] = s[r][c];
}

static inline void decrypt_ref(const Tables& tbl, const u8 ct[16], u8 pt[16], const u32 rk[][4], int rounds) {
    u8 s[4][4], t[4][4];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            s[r][c] = ct[4 * r + c];
    for (int rnd = rounds; rnd >= 1; --rnd) {
        for (int r = 0; r < 4; ++r) {
            u32 w = rk[rnd][r];
            for (int c = 0; c < 4; ++c) s[r][c] ^= (u8)((w >> (8 * c)) & 0xFFu);
        }
        if (rnd < rounds) {
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    u8 acc = 0;
                    for (int k = 0; k < 4; ++k) acc ^= tbl.mul[s[r][k]][H4_MAT[k][c]];
                    t[r][c] = acc;
                }
            }
        } else {
            memcpy(t, s, 16);
        }
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                s[r][c] = tbl.sbox[t[c][r]];
    }
    for (int r = 0; r < 4; ++r) {
        u32 w = rk[0][r];
        for (int c = 0; c < 4; ++c) pt[4 * r + c] = (u8)(s[r][c] ^ ((w >> (8 * c)) & 0xFFu));
    }
}

template <int COL>
AN128_HD u32 extract_col_idx_t(const u32 ct_row[4]) {
    constexpr int sh = 8 * COL;
    u32 c0 = (ct_row[0] >> sh) & 0xFFu;
    u32 c1 = (ct_row[1] >> sh) & 0xFFu;
    u32 c2 = (ct_row[2] >> sh) & 0xFFu;
    u32 c3 = (ct_row[3] >> sh) & 0xFFu;
    return (c0 << 24) | (c1 << 16) | (c2 << 8) | c3;
}

AN128_HD u32 extract_col_idx(const u32 ct_row[4], int col) {
    int sh = 8 * col;
    u32 c0 = (ct_row[0] >> sh) & 0xFFu;
    u32 c1 = (ct_row[1] >> sh) & 0xFFu;
    u32 c2 = (ct_row[2] >> sh) & 0xFFu;
    u32 c3 = (ct_row[3] >> sh) & 0xFFu;
    return (c0 << 24) | (c1 << 16) | (c2 << 8) | c3;
}

static inline void compute_eq_rk(const Tables& tbl, const u32 rk_row[4], u8 K_eq[4][4]) {
    u8 K[4][4];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            K[r][c] = (u8)((rk_row[r] >> (8 * c)) & 0xFFu);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            u8 acc = 0;
            for (int k = 0; k < 4; ++k) acc ^= tbl.mul[K[r][k]][H4_MAT[k][c]];
            K_eq[r][c] = acc;
        }
    }
}

static inline void bytes_to_hex(const u8* b, int n, char* out) {
    static const char* hex = "0123456789abcdef";
    for (int i = 0; i < n; ++i) {
        out[2 * i]     = hex[(b[i] >> 4) & 0xF];
        out[2 * i + 1] = hex[b[i] & 0xF];
    }
    out[2 * n] = '\0';
}

static inline void hex_to_bytes(const char* h, u8* out, int n) {
    auto val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return 0;
    };
    for (int i = 0; i < n; ++i) out[i] = (u8)((val(h[2*i]) << 4) | val(h[2*i+1]));
}

static inline void assert_official_test_vectors(const Tables& tbl, bool verbose = true) {
    u32 t0_0_be = ((tbl.te0[0] & 0xFFu) << 24) | (((tbl.te0[0] >> 8) & 0xFFu) << 16)
                | (((tbl.te0[0] >> 16) & 0xFFu) << 8) | ((tbl.te0[0] >> 24) & 0xFFu);
    u32 t0_1_be = ((tbl.te0[1] & 0xFFu) << 24) | (((tbl.te0[1] >> 8) & 0xFFu) << 16)
                | (((tbl.te0[1] >> 16) & 0xFFu) << 8) | ((tbl.te0[1] >> 24) & 0xFFu);
    if (t0_0_be != 0xba69d2bbu || t0_1_be != 0x54a84de5u) {
        fprintf(stderr, "[FATAL] Anubis T0 table mismatch: got %08x, %08x!\n", t0_0_be, t0_1_be);
        std::exit(1);
    }

    u8 k_fe[16], p_fe[16], exp_fe[16], c_ref[16], c_tt[16], dec[16];
    memset(k_fe, 0xFE, 16);
    memset(p_fe, 0xFE, 16);
    hex_to_bytes("6dc5daa2267d626f08b7528e6e6e8690", exp_fe, 16);

    u32 rk12[16][4];
    expand_key(tbl, k_fe, 12, rk12);
    encrypt_ref(tbl, p_fe, c_ref, rk12, 12);
    u32 pw[4], cw[4];
    for (int r = 0; r < 4; ++r)
        pw[r] = (u32)p_fe[4*r] | ((u32)p_fe[4*r+1]<<8) | ((u32)p_fe[4*r+2]<<16) | ((u32)p_fe[4*r+3]<<24);
    encrypt_ttable(pw, cw, &rk12[0][0], tbl.te0, tbl.te1, tbl.te2, tbl.te3, tbl.sbox, 12);
    for (int r = 0; r < 4; ++r) {
        c_tt[4*r+0] = (u8)(cw[r] & 0xFFu);
        c_tt[4*r+1] = (u8)((cw[r] >> 8) & 0xFFu);
        c_tt[4*r+2] = (u8)((cw[r] >> 16) & 0xFFu);
        c_tt[4*r+3] = (u8)((cw[r] >> 24) & 0xFFu);
    }
    decrypt_ref(tbl, c_ref, dec, rk12, 12);
    if (memcmp(c_ref, exp_fe, 16) != 0 || memcmp(c_tt, exp_fe, 16) != 0 || memcmp(dec, p_fe, 16) != 0) {
        fprintf(stderr, "[FATAL] Anubis-128 Official NESSIE KAT (fe..fe) FAILED!\n");
        std::exit(1);
    }

    u64 st = 0x20260808A0B15128ULL;
    for (int idx = 0; idx < 1000; ++idx) {
        int rnds = (idx % 3 == 0) ? 5 : ((idx % 3 == 1) ? 6 : 12);
        u8 mk[16], pt[16], cr[16], ct[16], d[16], mk_inv[16];
        for (int i = 0; i < 2; ++i) {
            u64 v1 = splitmix64(st++); u64 v2 = splitmix64(st++);
            memcpy(mk + 8*i, &v1, 8);
            memcpy(pt + 8*i, &v2, 8);
        }
        u32 rk[16][4];
        expand_key(tbl, mk, rnds, rk);
        encrypt_ref(tbl, pt, cr, rk, rnds);
        u32 p_w[4], c_w[4];
        for (int r = 0; r < 4; ++r)
            p_w[r] = (u32)pt[4*r] | ((u32)pt[4*r+1]<<8) | ((u32)pt[4*r+2]<<16) | ((u32)pt[4*r+3]<<24);
        encrypt_ttable(p_w, c_w, &rk[0][0], tbl.te0, tbl.te1, tbl.te2, tbl.te3, tbl.sbox, rnds);
        for (int r = 0; r < 4; ++r) {
            ct[4*r+0] = (u8)(c_w[r] & 0xFFu);
            ct[4*r+1] = (u8)((c_w[r] >> 8) & 0xFFu);
            ct[4*r+2] = (u8)((c_w[r] >> 16) & 0xFFu);
            ct[4*r+3] = (u8)((c_w[r] >> 24) & 0xFFu);
        }
        decrypt_ref(tbl, ct, d, rk, rnds);
        u8 Kr_mat[4][4];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                Kr_mat[r][c] = (u8)((rk[rnds][r] >> (8 * c)) & 0xFFu);
        invert_ks_from_single_rk(tbl, Kr_mat, rnds, mk_inv);
        if (memcmp(cr, ct, 16) != 0 || memcmp(d, pt, 16) != 0 || memcmp(mk_inv, mk, 16) != 0) {
            fprintf(stderr, "[FATAL] Anubis-128 random test #%d (rounds=%d) FAILED!\n", idx, rnds);
            std::exit(1);
        }
    }
    if (verbose) {
        printf("[CPU TV PASS] Anubis-128 Official NESSIE KAT (fe..fe -> 6dc5daa2...8690) + T0[0..1] + Decrypt + 1,000x (T-table==Ref==KS-Inv for 5R/6R/12R): PASS!\n");
    }
}

} // namespace an128
