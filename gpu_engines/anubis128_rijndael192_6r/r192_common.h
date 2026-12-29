#pragma once
/*
 * r192_common.h
 * ============================================================================
 * Shared C++17 / CUDA exact reference & fast 32-bit T-table implementation of
 * Official Rijndael-192 (Nb=6, Nk=6, Nr=12 full, 192-bit block, 192-bit key,
 * ShiftRows=[0,1,2,3], GF(2^8)/0x11B), plus exact O(1) single-K_r -> 192-bit
 * Master-Key inversion and Official Design of Rijndael KAT gate.
 *
 * State layout (matches Daemen-Rijmen Design of Rijndael & common_ciphers.py):
 *   Column-major 4x6 byte matrix X[row][col] = pt[4*col + row].
 *   Packed as 6 uint32_t column words:
 *     s[col] = X[0][col] | (X[1][col]<<8) | (X[2][col]<<16) | (X[3][col]<<24).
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
#define R192_HD __host__ __device__ __forceinline__
#define R192_RESTRICT __restrict__
#define R192_UNROLL _Pragma("unroll")
#elif defined(_MSC_VER)
#define R192_HD static inline
#define R192_RESTRICT __restrict
#define R192_UNROLL
#else
#define R192_HD static inline
#define R192_RESTRICT __restrict__
#define R192_UNROLL
#endif

namespace r192 {

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

static constexpr int SR_OFFS[4] = {0, 1, 2, 3};

static constexpr u8 IMC_MAT[4][4] = {
    {0x0E, 0x0B, 0x0D, 0x09},
    {0x09, 0x0E, 0x0B, 0x0D},
    {0x0D, 0x09, 0x0E, 0x0B},
    {0x0B, 0x0D, 0x09, 0x0E},
};

static constexpr u8 MC_MAT[4][4] = {
    {0x02, 0x03, 0x01, 0x01},
    {0x01, 0x02, 0x03, 0x01},
    {0x01, 0x01, 0x02, 0x03},
    {0x03, 0x01, 0x01, 0x02},
};

R192_HD u8 xtime_11b(u8 x) {
    return (u8)((x << 1) ^ ((x & 0x80u) ? 0x1Bu : 0x00u));
}

R192_HD u32 rotl32(u32 v, int n) {
    return (v << n) | (v >> (32 - n));
}

R192_HD u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Tables {
    u8  mul[256][256];
    u8  inv[256];
    u8  sbox[256];
    u8  sinv[256];
    u8  rcon[32];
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
                    aa = xtime_11b(aa);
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
            u8 v = inv[x];
            u8 y = (u8)(v
                ^ (u8)((v << 1) | (v >> 7))
                ^ (u8)((v << 2) | (v >> 6))
                ^ (u8)((v << 3) | (v >> 5))
                ^ (u8)((v << 4) | (v >> 4))
                ^ 0x63u);
            sbox[x] = y;
            sinv[y] = (u8)x;
        }
        rcon[0] = 0x01;
        for (int i = 1; i < 32; ++i) rcon[i] = mul[rcon[i - 1]][2];
        for (int x = 0; x < 256; ++x) {
            u8 y  = sbox[x];
            u8 y2 = xtime_11b(y);
            u8 y3 = (u8)(y2 ^ y);
            u32 t0 = (u32)y2 | ((u32)y << 8) | ((u32)y << 16) | ((u32)y3 << 24);
            te0[x] = t0;
            te1[x] = rotl32(t0, 8);
            te2[x] = rotl32(t0, 16);
            te3[x] = rotl32(t0, 24);
        }
        for (int q = 0; q < 4; ++q) {
            for (int j = 0; j < 4; ++j) {
                u8 coeff = IMC_MAT[q][j];
                for (int x = 0; x < 256; ++x) {
                    u8 u = mul[coeff][sinv[x]];
                    T[q][j][x] = u;
                    Tinv[q][j][u] = (u8)x;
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

static inline void expand_key(const Tables& tbl, const u8 mk[24], int rounds, u32 rk_out[][6]) {
    u32 w[6 * 16];
    for (int i = 0; i < 6; ++i) {
        w[i] = (u32)mk[4 * i + 0]
             | ((u32)mk[4 * i + 1] << 8)
             | ((u32)mk[4 * i + 2] << 16)
             | ((u32)mk[4 * i + 3] << 24);
    }
    int total_words = 6 * (rounds + 1);
    for (int i = 6; i < total_words; ++i) {
        u32 t = w[i - 1];
        if ((i % 6) == 0) {
            u8 b0 = tbl.sbox[(t >> 8) & 0xFFu] ^ tbl.rcon[(i / 6) - 1];
            u8 b1 = tbl.sbox[(t >> 16) & 0xFFu];
            u8 b2 = tbl.sbox[(t >> 24) & 0xFFu];
            u8 b3 = tbl.sbox[t & 0xFFu];
            t = (u32)b0 | ((u32)b1 << 8) | ((u32)b2 << 16) | ((u32)b3 << 24);
        }
        w[i] = w[i - 6] ^ t;
    }
    for (int r = 0; r <= rounds; ++r) {
        for (int c = 0; c < 6; ++c) rk_out[r][c] = w[6 * r + c];
    }
}

static inline void invert_ks_from_single_rk(const Tables& tbl, const u8 Kr[4][6], int r, u8 mk_out[24]) {
    u32 w[6], prev[6];
    for (int c = 0; c < 6; ++c) {
        w[c] = (u32)Kr[0][c] | ((u32)Kr[1][c] << 8) | ((u32)Kr[2][c] << 16) | ((u32)Kr[3][c] << 24);
    }
    for (int step = r; step >= 1; --step) {
        for (int j = 1; j < 6; ++j) prev[j] = w[j] ^ w[j - 1];
        u32 p5 = prev[5];
        u8 b0 = tbl.sbox[(p5 >> 8) & 0xFFu] ^ tbl.rcon[step - 1];
        u8 b1 = tbl.sbox[(p5 >> 16) & 0xFFu];
        u8 b2 = tbl.sbox[(p5 >> 24) & 0xFFu];
        u8 b3 = tbl.sbox[p5 & 0xFFu];
        u32 t0 = (u32)b0 | ((u32)b1 << 8) | ((u32)b2 << 16) | ((u32)b3 << 24);
        prev[0] = w[0] ^ t0;
        for (int j = 0; j < 6; ++j) w[j] = prev[j];
    }
    for (int c = 0; c < 6; ++c) {
        mk_out[4 * c + 0] = (u8)(w[c] & 0xFFu);
        mk_out[4 * c + 1] = (u8)((w[c] >> 8) & 0xFFu);
        mk_out[4 * c + 2] = (u8)((w[c] >> 16) & 0xFFu);
        mk_out[4 * c + 3] = (u8)((w[c] >> 24) & 0xFFu);
    }
}

R192_HD void encrypt_ttable(
    const u32 pt_col[6],
    u32 ct_col[6],
    const u32* R192_RESTRICT rk_flat,
    const u32* R192_RESTRICT te0,
    const u32* R192_RESTRICT te1,
    const u32* R192_RESTRICT te2,
    const u32* R192_RESTRICT te3,
    const u8*  R192_RESTRICT sbox,
    int rounds
) {
    u32 s0 = pt_col[0] ^ rk_flat[0];
    u32 s1 = pt_col[1] ^ rk_flat[1];
    u32 s2 = pt_col[2] ^ rk_flat[2];
    u32 s3 = pt_col[3] ^ rk_flat[3];
    u32 s4 = pt_col[4] ^ rk_flat[4];
    u32 s5 = pt_col[5] ^ rk_flat[5];

    for (int r = 1; r < rounds; ++r) {
        const u32* rk = rk_flat + 6 * r;
        u32 t0 = te0[s0 & 0xFFu] ^ te1[(s1 >> 8) & 0xFFu] ^ te2[(s2 >> 16) & 0xFFu] ^ te3[(s3 >> 24) & 0xFFu] ^ rk[0];
        u32 t1 = te0[s1 & 0xFFu] ^ te1[(s2 >> 8) & 0xFFu] ^ te2[(s3 >> 16) & 0xFFu] ^ te3[(s4 >> 24) & 0xFFu] ^ rk[1];
        u32 t2 = te0[s2 & 0xFFu] ^ te1[(s3 >> 8) & 0xFFu] ^ te2[(s4 >> 16) & 0xFFu] ^ te3[(s5 >> 24) & 0xFFu] ^ rk[2];
        u32 t3 = te0[s3 & 0xFFu] ^ te1[(s4 >> 8) & 0xFFu] ^ te2[(s5 >> 16) & 0xFFu] ^ te3[(s0 >> 24) & 0xFFu] ^ rk[3];
        u32 t4 = te0[s4 & 0xFFu] ^ te1[(s5 >> 8) & 0xFFu] ^ te2[(s0 >> 16) & 0xFFu] ^ te3[(s1 >> 24) & 0xFFu] ^ rk[4];
        u32 t5 = te0[s5 & 0xFFu] ^ te1[(s0 >> 8) & 0xFFu] ^ te2[(s1 >> 16) & 0xFFu] ^ te3[(s2 >> 24) & 0xFFu] ^ rk[5];
        s0 = t0; s1 = t1; s2 = t2; s3 = t3; s4 = t4; s5 = t5;
    }

    const u32* rkl = rk_flat + 6 * rounds;
    ct_col[0] = ((u32)sbox[s0 & 0xFFu] | ((u32)sbox[(s1 >> 8) & 0xFFu] << 8)
              | ((u32)sbox[(s2 >> 16) & 0xFFu] << 16) | ((u32)sbox[(s3 >> 24) & 0xFFu] << 24)) ^ rkl[0];
    ct_col[1] = ((u32)sbox[s1 & 0xFFu] | ((u32)sbox[(s2 >> 8) & 0xFFu] << 8)
              | ((u32)sbox[(s3 >> 16) & 0xFFu] << 16) | ((u32)sbox[(s4 >> 24) & 0xFFu] << 24)) ^ rkl[1];
    ct_col[2] = ((u32)sbox[s2 & 0xFFu] | ((u32)sbox[(s3 >> 8) & 0xFFu] << 8)
              | ((u32)sbox[(s4 >> 16) & 0xFFu] << 16) | ((u32)sbox[(s5 >> 24) & 0xFFu] << 24)) ^ rkl[2];
    ct_col[3] = ((u32)sbox[s3 & 0xFFu] | ((u32)sbox[(s4 >> 8) & 0xFFu] << 8)
              | ((u32)sbox[(s5 >> 16) & 0xFFu] << 16) | ((u32)sbox[(s0 >> 24) & 0xFFu] << 24)) ^ rkl[3];
    ct_col[4] = ((u32)sbox[s4 & 0xFFu] | ((u32)sbox[(s5 >> 8) & 0xFFu] << 8)
              | ((u32)sbox[(s0 >> 16) & 0xFFu] << 16) | ((u32)sbox[(s1 >> 24) & 0xFFu] << 24)) ^ rkl[4];
    ct_col[5] = ((u32)sbox[s5 & 0xFFu] | ((u32)sbox[(s0 >> 8) & 0xFFu] << 8)
              | ((u32)sbox[(s1 >> 16) & 0xFFu] << 16) | ((u32)sbox[(s2 >> 24) & 0xFFu] << 24)) ^ rkl[5];
}

static inline void encrypt_ref(const Tables& tbl, const u8 pt[24], u8 ct[24], const u32 rk[][6], int rounds) {
    u8 s[4][6], t[4][6];
    for (int c = 0; c < 6; ++c) {
        u32 w = rk[0][c];
        for (int r = 0; r < 4; ++r) s[r][c] = (u8)(pt[4 * c + r] ^ ((w >> (8 * r)) & 0xFFu));
    }
    for (int rnd = 1; rnd <= rounds; ++rnd) {
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 6; ++c)
                t[r][c] = tbl.sbox[s[r][(c + SR_OFFS[r]) % 6]];
        if (rnd < rounds) {
            for (int c = 0; c < 6; ++c) {
                for (int r = 0; r < 4; ++r) {
                    u8 acc = 0;
                    for (int k = 0; k < 4; ++k) acc ^= tbl.mul[MC_MAT[r][k]][t[k][c]];
                    s[r][c] = acc;
                }
            }
        } else {
            memcpy(s, t, 24);
        }
        for (int c = 0; c < 6; ++c) {
            u32 w = rk[rnd][c];
            for (int r = 0; r < 4; ++r) s[r][c] ^= (u8)((w >> (8 * r)) & 0xFFu);
        }
    }
    for (int c = 0; c < 6; ++c)
        for (int r = 0; r < 4; ++r)
            ct[4 * c + r] = s[r][c];
}

static inline void decrypt_ref(const Tables& tbl, const u8 ct[24], u8 pt[24], const u32 rk[][6], int rounds) {
    u8 s[4][6], t[4][6];
    for (int c = 0; c < 6; ++c)
        for (int r = 0; r < 4; ++r)
            s[r][c] = ct[4 * c + r];
    for (int rnd = rounds; rnd >= 1; --rnd) {
        for (int c = 0; c < 6; ++c) {
            u32 w = rk[rnd][c];
            for (int r = 0; r < 4; ++r) s[r][c] ^= (u8)((w >> (8 * r)) & 0xFFu);
        }
        if (rnd < rounds) {
            for (int c = 0; c < 6; ++c) {
                for (int r = 0; r < 4; ++r) {
                    u8 acc = 0;
                    for (int k = 0; k < 4; ++k) acc ^= tbl.mul[IMC_MAT[r][k]][s[k][c]];
                    t[r][c] = acc;
                }
            }
        } else {
            memcpy(t, s, 24);
        }
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 6; ++c)
                s[r][c] = tbl.sinv[t[r][(c - SR_OFFS[r] + 6) % 6]];
    }
    for (int c = 0; c < 6; ++c) {
        u32 w = rk[0][c];
        for (int r = 0; r < 4; ++r) pt[4 * c + r] = (u8)(s[r][c] ^ ((w >> (8 * r)) & 0xFFu));
    }
}

template <int CQ>
R192_HD u32 extract_cpre_col_idx_t(const u32 ct_col[6]) {
    u32 c0 =  ct_col[CQ] & 0xFFu;
    u32 c1 = (ct_col[(CQ + 5) % 6] >> 8) & 0xFFu;
    u32 c2 = (ct_col[(CQ + 4) % 6] >> 16) & 0xFFu;
    u32 c3 = (ct_col[(CQ + 3) % 6] >> 24) & 0xFFu;
    return (c0 << 24) | (c1 << 16) | (c2 << 8) | c3;
}

R192_HD u32 extract_cpre_col_idx(const u32 ct_col[6], int cq) {
    u32 c0 =  ct_col[cq] & 0xFFu;
    u32 c1 = (ct_col[(cq + 5) % 6] >> 8) & 0xFFu;
    u32 c2 = (ct_col[(cq + 4) % 6] >> 16) & 0xFFu;
    u32 c3 = (ct_col[(cq + 3) % 6] >> 24) & 0xFFu;
    return (c0 << 24) | (c1 << 16) | (c2 << 8) | c3;
}

static inline void compute_eq_rk(const Tables& tbl, const u32 rk_col[6], u8 K_eq[4][6]) {
    for (int c = 0; c < 6; ++c) {
        u8 col[4] = {
            (u8)(rk_col[c] & 0xFFu),
            (u8)((rk_col[c] >> 8) & 0xFFu),
            (u8)((rk_col[c] >> 16) & 0xFFu),
            (u8)((rk_col[c] >> 24) & 0xFFu)
        };
        for (int q = 0; q < 4; ++q) {
            u8 acc = 0;
            for (int j = 0; j < 4; ++j) acc ^= tbl.mul[IMC_MAT[q][j]][col[j]];
            K_eq[q][c] = acc;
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
    u8 k0[24] = {0}, p0[24] = {0}, exp0[24], c0_ref[24], c0_tt[24], d0[24];
    hex_to_bytes("c6348be20007bac4a8bd62890c8147a2432e760e9a9f9ab8", exp0, 24);
    u32 rk0[16][6];
    expand_key(tbl, k0, 12, rk0);
    encrypt_ref(tbl, p0, c0_ref, rk0, 12);
    u32 p0w[6] = {0}, c0w[6];
    encrypt_ttable(p0w, c0w, &rk0[0][0], tbl.te0, tbl.te1, tbl.te2, tbl.te3, tbl.sbox, 12);
    for (int c = 0; c < 6; ++c) {
        c0_tt[4*c+0] = (u8)(c0w[c] & 0xFFu);
        c0_tt[4*c+1] = (u8)((c0w[c] >> 8) & 0xFFu);
        c0_tt[4*c+2] = (u8)((c0w[c] >> 16) & 0xFFu);
        c0_tt[4*c+3] = (u8)((c0w[c] >> 24) & 0xFFu);
    }
    decrypt_ref(tbl, c0_ref, d0, rk0, 12);
    if (memcmp(c0_ref, exp0, 24) != 0 || memcmp(c0_tt, exp0, 24) != 0 || memcmp(d0, p0, 24) != 0) {
        fprintf(stderr, "[FATAL] Rijndael-192 Official TV #1 (00..00) FAILED!\n");
        std::exit(1);
    }

    u8 k1[24], p1[24], exp1[24], c1_ref[24], c1_tt[24], d1[24];
    for (int i = 0; i < 24; ++i) { k1[i] = (u8)i; p1[i] = (u8)i; }
    hex_to_bytes("7a5a73c8fbdbb2aa6866cc951b3e059a631cfefc09c424cf", exp1, 24);
    u32 rk1[16][6];
    expand_key(tbl, k1, 12, rk1);
    encrypt_ref(tbl, p1, c1_ref, rk1, 12);
    u32 p1w[6], c1w[6];
    for (int c = 0; c < 6; ++c)
        p1w[c] = (u32)p1[4*c] | ((u32)p1[4*c+1]<<8) | ((u32)p1[4*c+2]<<16) | ((u32)p1[4*c+3]<<24);
    encrypt_ttable(p1w, c1w, &rk1[0][0], tbl.te0, tbl.te1, tbl.te2, tbl.te3, tbl.sbox, 12);
    for (int c = 0; c < 6; ++c) {
        c1_tt[4*c+0] = (u8)(c1w[c] & 0xFFu);
        c1_tt[4*c+1] = (u8)((c1w[c] >> 8) & 0xFFu);
        c1_tt[4*c+2] = (u8)((c1w[c] >> 16) & 0xFFu);
        c1_tt[4*c+3] = (u8)((c1w[c] >> 24) & 0xFFu);
    }
    decrypt_ref(tbl, c1_ref, d1, rk1, 12);
    if (memcmp(c1_ref, exp1, 24) != 0 || memcmp(c1_tt, exp1, 24) != 0 || memcmp(d1, p1, 24) != 0) {
        fprintf(stderr, "[FATAL] Rijndael-192 Official TV #2 (00..17) FAILED!\n");
        std::exit(1);
    }

    u64 st = 0x20260808F1921920ULL;
    for (int idx = 0; idx < 1000; ++idx) {
        int rnds = (idx % 3 == 0) ? 5 : ((idx % 3 == 1) ? 6 : 12);
        u8 mk[24], pt[24], cr[24], ct[24], d[24], mk_inv[24];
        for (int i = 0; i < 3; ++i) {
            u64 v1 = splitmix64(st++); u64 v2 = splitmix64(st++);
            memcpy(mk + 8*i, &v1, 8);
            memcpy(pt + 8*i, &v2, 8);
        }
        u32 rk[16][6];
        expand_key(tbl, mk, rnds, rk);
        encrypt_ref(tbl, pt, cr, rk, rnds);
        u32 pw[6], cw[6];
        for (int c = 0; c < 6; ++c)
            pw[c] = (u32)pt[4*c] | ((u32)pt[4*c+1]<<8) | ((u32)pt[4*c+2]<<16) | ((u32)pt[4*c+3]<<24);
        encrypt_ttable(pw, cw, &rk[0][0], tbl.te0, tbl.te1, tbl.te2, tbl.te3, tbl.sbox, rnds);
        for (int c = 0; c < 6; ++c) {
            ct[4*c+0] = (u8)(cw[c] & 0xFFu);
            ct[4*c+1] = (u8)((cw[c] >> 8) & 0xFFu);
            ct[4*c+2] = (u8)((cw[c] >> 16) & 0xFFu);
            ct[4*c+3] = (u8)((cw[c] >> 24) & 0xFFu);
        }
        decrypt_ref(tbl, ct, d, rk, rnds);
        u8 Kr_mat[4][6];
        for (int c = 0; c < 6; ++c)
            for (int r = 0; r < 4; ++r)
                Kr_mat[r][c] = (u8)((rk[rnds][c] >> (8 * r)) & 0xFFu);
        invert_ks_from_single_rk(tbl, Kr_mat, rnds, mk_inv);
        if (memcmp(cr, ct, 24) != 0 || memcmp(d, pt, 24) != 0 || memcmp(mk_inv, mk, 24) != 0) {
            fprintf(stderr, "[FATAL] Rijndael-192 random test #%d (rounds=%d) FAILED!\n", idx, rnds);
            std::exit(1);
        }
    }
    if (verbose) {
        printf("[CPU TV PASS] Rijndael-192 Official KAT #1 (00..00 -> c6348be2...9ab8) & KAT #2 (00..17 -> 7a5a73c8...24cf) + Decrypt + 1,000x (T-table==Ref==KS-Inv for 5R/6R/12R): PASS!\n");
    }
}

} // namespace r192
