#pragma once
/*
 * r256_common.h
 * ============================================================================
 * Shared C++17 / CUDA exact reference & fast T-table implementation of
 * Rijndael-256 (Nb=8, Nk=8, Nr=14 full, ShiftRows=[0,1,3,4], GF(2^8)/0x11B),
 * plus exact 2^16 algebraic key-schedule solver and official Design of Rijndael
 * test-vector gate.
 *
 * Compiles cleanly under both NVCC (CUDA C++) and host C++17 compilers (MSVC/GCC).
 * ============================================================================
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#define R256_HD __host__ __device__ __forceinline__
#define R256_RESTRICT __restrict__
#define R256_UNROLL _Pragma("unroll")
#elif defined(_MSC_VER)
#define R256_HD static inline
#define R256_RESTRICT __restrict
#define R256_UNROLL
#else
#define R256_HD static inline
#define R256_RESTRICT __restrict__
#define R256_UNROLL
#endif

namespace r256 {

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

// ShiftRows offsets for Nb = 8 (Rijndael-256): [0, 1, 3, 4]
static constexpr int SR_OFFS[4] = {0, 1, 3, 4};

// InvMixColumns circulant matrix over GF(2^8)/0x11B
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

// Target columns of C_pre = SR_R^{-1}(C) covered by MC_{R-2} zero-sum cols {2, 6}
// Ordered as the 6 primary 40-bit branches + 2 bonus 8-bit branches:
struct BranchSpec {
    int cm;   // MC_{R-2} zero-sum column in {2, 6}
    int q;    // row in {0, 1, 2, 3}
    int cq;   // target column in C_pre = (cm - SR_OFFS[q]) & 7
    int idx;  // index into the 6 target columns {1, 2, 3, 5, 6, 7} -> [0..5]
};

// Mapping of the 6 unique target columns: slot 0..5 -> cq in {1, 2, 3, 5, 6, 7}
static constexpr int TARGET_COLS[6] = {1, 2, 3, 5, 6, 7};

// 6 primary 40-bit branches (recover all 6 columns of K_R_pre + 6 bytes of K_{R-1}')
static constexpr BranchSpec PRIMARY_BRANCHES[6] = {
    {2, 0, 2, 1}, // K_R_pre[:, 2] + K_{R-1}'[0, 2]
    {2, 1, 1, 0}, // K_R_pre[:, 1] + K_{R-1}'[1, 1]
    {2, 2, 7, 5}, // K_R_pre[:, 7] + K_{R-1}'[2, 7]
    {2, 3, 6, 4}, // K_R_pre[:, 6] + K_{R-1}'[3, 6]
    {6, 1, 5, 3}, // K_R_pre[:, 5] + K_{R-1}'[1, 5]
    {6, 2, 3, 2}, // K_R_pre[:, 3] + K_{R-1}'[2, 3]
};

// 2 bonus 8-bit branches (K_R_pre[:, 6] & K_R_pre[:, 2] already known -> 16 free consistency bits!)
static constexpr BranchSpec BONUS_BRANCHES[2] = {
    {6, 0, 6, 4}, // K_{R-1}'[0, 6] (consistency check on K_R[2, 5])
    {6, 3, 2, 1}, // K_{R-1}'[3, 2] (consistency check on K_R[2, 1])
};

R256_HD u8 xtime_11b(u8 x) {
    return (u8)((x << 1) ^ ((x & 0x80u) ? 0x1Bu : 0x00u));
}

R256_HD u32 rotl32(u32 v, int n) {
    return (v << n) | (v >> (32 - n));
}

R256_HD u64 splitmix64(u64 x) {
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
    // Per-row q=0..3, per-byte j=0..3: T[q][j][x] = IMC[q][j] * S^-1[x] and exact inverse
    u8  T[4][4][256];
    u8  Tinv[4][4][256];
    // 1D WHT of each output bit b=0..7 of S^{-1}[x] in {0, 1}:
    //   sinv_wht[b][alpha] = sum_{x=0..255} ((sinv[x] >> b) & 1) * (-1)^{<alpha, x>}
    int16_t sinv_wht[8][256];
    // Precomputed bitmask for direct Set-1 check:
    //   sinv_bitmask[b][kp][w] has bit (a & 31) = ((sinv[a ^ kp] >> b) & 1) for a = 32*w + (a & 31)
    u32 sinv_bitmask[8][256][8];

    void init() {
        // 1. GF(2^8) / 0x11B multiplication & inverse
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
        // 2. FIPS 197 S-box & inverse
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
        // 3. Round constants
        rcon[0] = 0x01;
        for (int i = 1; i < 32; ++i) rcon[i] = mul[rcon[i - 1]][2];
        // 4. 32-bit T-tables (little-endian column packing: row0 | row1<<8 | row2<<16 | row3<<24)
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
        // 5. Partial-Sum bijections T[q][j][x] = IMC[q][j] * sinv[x] and exact inverse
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
        // 6. 1D WHT of each output bit b=0..7 of S^{-1} (in {0,1})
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
        // 7. Direct Set-1 bitmask table for S^{-1}[a ^ kp]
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

// Expand 256-bit master key into (rounds + 1) x 8 column-packed uint32_t round keys
static inline void expand_key(const Tables& tbl, const u8 mk[32], int rounds, u32 rk_out[][8]) {
    u32 w[8 * 16]; // supports up to 15 rounds
    for (int i = 0; i < 8; ++i) {
        w[i] = (u32)mk[4 * i + 0]
             | ((u32)mk[4 * i + 1] << 8)
             | ((u32)mk[4 * i + 2] << 16)
             | ((u32)mk[4 * i + 3] << 24);
    }
    int total_words = 8 * (rounds + 1);
    for (int i = 8; i < total_words; ++i) {
        u32 t = w[i - 1];
        if ((i & 7) == 0) {
            u8 b0 = tbl.sbox[(t >> 8) & 0xFFu] ^ tbl.rcon[(i >> 3) - 1];
            u8 b1 = tbl.sbox[(t >> 16) & 0xFFu];
            u8 b2 = tbl.sbox[(t >> 24) & 0xFFu];
            u8 b3 = tbl.sbox[t & 0xFFu];
            t = (u32)b0 | ((u32)b1 << 8) | ((u32)b2 << 16) | ((u32)b3 << 24);
        } else if ((i & 7) == 4) {
            u8 b0 = tbl.sbox[t & 0xFFu];
            u8 b1 = tbl.sbox[(t >> 8) & 0xFFu];
            u8 b2 = tbl.sbox[(t >> 16) & 0xFFu];
            u8 b3 = tbl.sbox[(t >> 24) & 0xFFu];
            t = (u32)b0 | ((u32)b1 << 8) | ((u32)b2 << 16) | ((u32)b3 << 24);
        }
        w[i] = w[i - 8] ^ t;
    }
    for (int r = 0; r <= rounds; ++r) {
        for (int c = 0; c < 8; ++c) rk_out[r][c] = w[8 * r + c];
    }
}

// Fast 32-bit T-table Rijndael-256 encryption (works on BOTH host and device!)
R256_HD void encrypt_ttable(
    const u32 pt_col[8],
    u32 ct_col[8],
    const u32* R256_RESTRICT rk_flat, // (rounds+1)*8 words
    const u32* R256_RESTRICT te0,
    const u32* R256_RESTRICT te1,
    const u32* R256_RESTRICT te2,
    const u32* R256_RESTRICT te3,
    const u8*  R256_RESTRICT sbox,
    int rounds
) {
    u32 s[8], t[8];
    R256_UNROLL
    for (int c = 0; c < 8; ++c) s[c] = pt_col[c] ^ rk_flat[c];

    for (int r = 1; r < rounds; ++r) {
        const u32* rk = rk_flat + 8 * r;
        R256_UNROLL
        for (int c = 0; c < 8; ++c) {
            t[c] = te0[ s[c] & 0xFFu ]
                 ^ te1[ (s[(c + 1) & 7] >> 8) & 0xFFu ]
                 ^ te2[ (s[(c + 3) & 7] >> 16) & 0xFFu ]
                 ^ te3[ (s[(c + 4) & 7] >> 24) & 0xFFu ]
                 ^ rk[c];
        }
        R256_UNROLL
        for (int c = 0; c < 8; ++c) s[c] = t[c];
    }

    // Final round (SubBytes + ShiftRows + AddRoundKey, NO MixColumns)
    const u32* rkl = rk_flat + 8 * rounds;
    R256_UNROLL
    for (int c = 0; c < 8; ++c) {
        ct_col[c] = ( (u32)sbox[ s[c] & 0xFFu ]
                    | ((u32)sbox[ (s[(c + 1) & 7] >> 8) & 0xFFu ] << 8)
                    | ((u32)sbox[ (s[(c + 3) & 7] >> 16) & 0xFFu ] << 16)
                    | ((u32)sbox[ (s[(c + 4) & 7] >> 24) & 0xFFu ] << 24) )
                    ^ rkl[c];
    }
}

// Byte-by-byte reference encryption & decryption (host only, for verification)
static inline void encrypt_ref(const Tables& tbl, const u8 pt[32], u8 ct[32], const u32 rk[][8], int rounds) {
    u8 s[4][8], t[4][8];
    for (int c = 0; c < 8; ++c) {
        u32 w = rk[0][c];
        for (int r = 0; r < 4; ++r) s[r][c] = (u8)(pt[4 * c + r] ^ ((w >> (8 * r)) & 0xFFu));
    }
    for (int rnd = 1; rnd <= rounds; ++rnd) {
        // SubBytes + ShiftRows
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 8; ++c)
                t[r][c] = tbl.sbox[s[r][(c + SR_OFFS[r]) & 7]];
        // MixColumns (except final round)
        if (rnd < rounds) {
            for (int c = 0; c < 8; ++c) {
                for (int r = 0; r < 4; ++r) {
                    u8 acc = 0;
                    for (int k = 0; k < 4; ++k) acc ^= tbl.mul[MC_MAT[r][k]][t[k][c]];
                    s[r][c] = acc;
                }
            }
        } else {
            memcpy(s, t, 32);
        }
        // AddRoundKey
        for (int c = 0; c < 8; ++c) {
            u32 w = rk[rnd][c];
            for (int r = 0; r < 4; ++r) s[r][c] ^= (u8)((w >> (8 * r)) & 0xFFu);
        }
    }
    for (int c = 0; c < 8; ++c)
        for (int r = 0; r < 4; ++r)
            ct[4 * c + r] = s[r][c];
}

static inline void decrypt_ref(const Tables& tbl, const u8 ct[32], u8 pt[32], const u32 rk[][8], int rounds) {
    u8 s[4][8], t[4][8];
    for (int c = 0; c < 8; ++c)
        for (int r = 0; r < 4; ++r)
            s[r][c] = ct[4 * c + r];
    for (int rnd = rounds; rnd >= 1; --rnd) {
        for (int c = 0; c < 8; ++c) {
            u32 w = rk[rnd][c];
            for (int r = 0; r < 4; ++r) s[r][c] ^= (u8)((w >> (8 * r)) & 0xFFu);
        }
        if (rnd < rounds) {
            for (int c = 0; c < 8; ++c) {
                for (int r = 0; r < 4; ++r) {
                    u8 acc = 0;
                    for (int k = 0; k < 4; ++k) acc ^= tbl.mul[IMC_MAT[r][k]][s[k][c]];
                    t[r][c] = acc;
                }
            }
        } else {
            memcpy(t, s, 32);
        }
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 8; ++c)
                s[r][c] = tbl.sinv[t[r][(c - SR_OFFS[r]) & 7]];
    }
    for (int c = 0; c < 8; ++c) {
        u32 w = rk[0][c];
        for (int r = 0; r < 4; ++r) pt[4 * c + r] = (u8)(s[r][c] ^ ((w >> (8 * r)) & 0xFFu));
    }
}

// Extract column cq of C_pre = SR^{-1}(C) packed as (c0<<24)|(c1<<16)|(c2<<8)|c3
// (so bit_idx = (c0<<24)|(c1<<16)|(c2<<8)|c3 puts c3 in the lowest 8 bits!)
R256_HD u32 extract_cpre_col_idx(const u32 ct_col[8], int cq) {
    u32 c0 =  ct_col[(cq + 0) & 7] & 0xFFu;
    u32 c1 = (ct_col[(cq + 7) & 7] >> 8) & 0xFFu;
    u32 c2 = (ct_col[(cq + 5) & 7] >> 16) & 0xFFu;
    u32 c3 = (ct_col[(cq + 4) & 7] >> 24) & 0xFFu;
    return (c0 << 24) | (c1 << 16) | (c2 << 8) | c3;
}

// Invert Rijndael-256 key schedule from a SINGLE round key K_r (shape 4x8) -> exact 256-bit MK
static inline void invert_ks_from_single_rk(const Tables& tbl, const u8 Kr[4][8], int r, u8 mk_out[32]) {
    u32 w[8], prev[8];
    for (int c = 0; c < 8; ++c) {
        w[c] = (u32)Kr[0][c] | ((u32)Kr[1][c] << 8) | ((u32)Kr[2][c] << 16) | ((u32)Kr[3][c] << 24);
    }
    int cur = 8 * r;
    while (cur > 0) {
        for (int j = 1; j < 8; ++j) {
            u32 t = w[j - 1];
            if (j == 4) {
                t = (u32)tbl.sbox[t & 0xFFu]
                  | ((u32)tbl.sbox[(t >> 8) & 0xFFu] << 8)
                  | ((u32)tbl.sbox[(t >> 16) & 0xFFu] << 16)
                  | ((u32)tbl.sbox[(t >> 24) & 0xFFu] << 24);
            }
            prev[j] = w[j] ^ t;
        }
        u32 p7 = prev[7];
        u8 b0 = tbl.sbox[(p7 >> 8) & 0xFFu] ^ tbl.rcon[(cur >> 3) - 1];
        u8 b1 = tbl.sbox[(p7 >> 16) & 0xFFu];
        u8 b2 = tbl.sbox[(p7 >> 24) & 0xFFu];
        u8 b3 = tbl.sbox[p7 & 0xFFu];
        u32 t0 = (u32)b0 | ((u32)b1 << 8) | ((u32)b2 << 16) | ((u32)b3 << 24);
        prev[0] = w[0] ^ t0;
        for (int j = 0; j < 8; ++j) w[j] = prev[j];
        cur -= 8;
    }
    for (int c = 0; c < 8; ++c) {
        mk_out[4 * c + 0] = (u8)(w[c] & 0xFFu);
        mk_out[4 * c + 1] = (u8)((w[c] >> 8) & 0xFFu);
        mk_out[4 * c + 2] = (u8)((w[c] >> 16) & 0xFFu);
        mk_out[4 * c + 3] = (u8)((w[c] >> 24) & 0xFFu);
    }
}

// Exact 2^16 algebraic key-schedule solver:
// Given:
//   - K_r_pre_6cols[cq][row] for cq in {1, 2, 3, 5, 6, 7} (zeros at cq=0,4)
//   - K_rm1_eq[q][col] for the 8 known positions:
//       (0,2), (1,1), (2,7), (3,6), (0,6), (1,5), (2,3), (3,2)
//   - 2 known plaintext-ciphertext verification pairs (pt[2][32], ct[2][32])
// Recovers exact 256-bit master key mk_out[32] in <= 65,536 trials with 16 free consistency bits!
static inline bool solve_mk_from_6cols(
    const Tables& tbl,
    const u8 Kr_pre[4][8],
    const u8 Krm1_eq[4][8],
    int rounds,
    const u8 ver_pt[2][32],
    const u8 ver_ct[2][32],
    u8 mk_out[32],
    int* out_trials,
    bool* out_chk32_ok,
    bool* out_chk06_ok
) {
    // Reconstruct the 24 known bytes of K_r = SR(K_r_pre): K_r[row, c] = K_r_pre[row, (c + offs[row]) & 7]
    u8 K[4][8];
    memset(K, 0, sizeof(K));
    for (int row = 0; row < 4; ++row) {
        for (int c = 0; c < 8; ++c) {
            int src = (c + SR_OFFS[row]) & 7;
            if (src != 0 && src != 4) K[row][c] = Kr_pre[row][src];
        }
    }

    auto solve_krm1_entry = [&](int q, int col, int unk_row) -> u8 {
        u8 rhs = Krm1_eq[q][col];
        for (int j = 0; j < 4; ++j) {
            if (j == unk_row) continue;
            rhs ^= tbl.mul[IMC_MAT[q][j]][(u8)(K[j][col] ^ K[j][col - 1])];
        }
        return tbl.mul[rhs][tbl.inv[IMC_MAT[q][unk_row]]];
    };

    // 1. Solve K[2][1] from (0, 2), and verify consistency at (3, 2)
    K[2][1] = (u8)(K[2][2] ^ solve_krm1_entry(0, 2, 2));
    u8 chk32 = 0;
    for (int j = 0; j < 4; ++j) chk32 ^= tbl.mul[IMC_MAT[3][j]][(u8)(K[j][2] ^ K[j][1])];
    bool ok32 = (chk32 == Krm1_eq[3][2]);
    if (out_chk32_ok) *out_chk32_ok = ok32;

    // 2. Solve K[2][5] from (3, 6), and verify consistency at (0, 6)
    K[2][5] = (u8)(K[2][6] ^ solve_krm1_entry(3, 6, 2));
    u8 chk06 = 0;
    for (int j = 0; j < 4; ++j) chk06 ^= tbl.mul[IMC_MAT[0][j]][(u8)(K[j][6] ^ K[j][5])];
    bool ok06 = (chk06 == Krm1_eq[0][6]);
    if (out_chk06_ok) *out_chk06_ok = ok06;

    if (!ok32 || !ok06) return false;

    // 3. Solve K[1][3] from (2, 3) and K[1][7] from (2, 7)
    K[1][3] = (u8)(K[1][2] ^ solve_krm1_entry(2, 3, 1));
    K[1][7] = (u8)(K[1][6] ^ solve_krm1_entry(2, 7, 1));

    // 4. Build 256 pairs for ((0,0), (3,0)) from (1, 1)
    u8 rem11 = Krm1_eq[1][1]
             ^ tbl.mul[IMC_MAT[1][1]][(u8)(K[1][1] ^ K[1][0])]
             ^ tbl.mul[IMC_MAT[1][2]][(u8)(K[2][1] ^ K[2][0])];
    u8 pairs0_x3[256];
    for (int x0 = 0; x0 < 256; ++x0) {
        u8 rhs3 = rem11 ^ tbl.mul[IMC_MAT[1][0]][(u8)(K[0][1] ^ x0)];
        pairs0_x3[x0] = (u8)(K[3][1] ^ tbl.mul[rhs3][tbl.inv[IMC_MAT[1][3]]]);
    }

    // 5. Build 256 pairs for ((0,4), (3,4)) from (1, 5)
    u8 rem15 = Krm1_eq[1][5]
             ^ tbl.mul[IMC_MAT[1][1]][(u8)(K[1][5] ^ K[1][4])]
             ^ tbl.mul[IMC_MAT[1][2]][(u8)(K[2][5] ^ K[2][4])];
    u8 pairs4_y3[256];
    for (int y0 = 0; y0 < 256; ++y0) {
        u8 rhs3 = rem15 ^ tbl.mul[IMC_MAT[1][0]][(u8)(K[0][5] ^ y0)];
        pairs4_y3[y0] = (u8)(K[3][5] ^ tbl.mul[rhs3][tbl.inv[IMC_MAT[1][3]]]);
    }

    // Pack verification plaintexts & ciphertexts as 8 x uint32_t for ultra-fast trial encryption
    u32 vp0[8], vc0[8], vp1[8], vc1[8];
    for (int c = 0; c < 8; ++c) {
        vp0[c] = (u32)ver_pt[0][4*c+0] | ((u32)ver_pt[0][4*c+1]<<8) | ((u32)ver_pt[0][4*c+2]<<16) | ((u32)ver_pt[0][4*c+3]<<24);
        vc0[c] = (u32)ver_ct[0][4*c+0] | ((u32)ver_ct[0][4*c+1]<<8) | ((u32)ver_ct[0][4*c+2]<<16) | ((u32)ver_ct[0][4*c+3]<<24);
        vp1[c] = (u32)ver_pt[1][4*c+0] | ((u32)ver_pt[1][4*c+1]<<8) | ((u32)ver_pt[1][4*c+2]<<16) | ((u32)ver_pt[1][4*c+3]<<24);
        vc1[c] = (u32)ver_ct[1][4*c+0] | ((u32)ver_ct[1][4*c+1]<<8) | ((u32)ver_ct[1][4*c+2]<<16) | ((u32)ver_ct[1][4*c+3]<<24);
    }

    int trials = 0;
    u32 rk_cand[16][8];
    u32 ct_try[8];
    u8  mk_cand[32];

    for (int x0 = 0; x0 < 256; ++x0) {
        K[0][0] = (u8)x0;
        K[3][0] = pairs0_x3[x0];
        for (int y0 = 0; y0 < 256; ++y0) {
            ++trials;
            K[0][4] = (u8)y0;
            K[3][4] = pairs4_y3[y0];
            invert_ks_from_single_rk(tbl, K, rounds, mk_cand);
            expand_key(tbl, mk_cand, rounds, rk_cand);
            encrypt_ttable(vp0, ct_try, &rk_cand[0][0], tbl.te0, tbl.te1, tbl.te2, tbl.te3, tbl.sbox, rounds);
            if (memcmp(ct_try, vc0, 32) == 0) {
                encrypt_ttable(vp1, ct_try, &rk_cand[0][0], tbl.te0, tbl.te1, tbl.te2, tbl.te3, tbl.sbox, rounds);
                if (memcmp(ct_try, vc1, 32) == 0) {
                    memcpy(mk_out, mk_cand, 32);
                    if (out_trials) *out_trials = trials;
                    return true;
                }
            }
        }
    }
    if (out_trials) *out_trials = trials;
    return false;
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

// RULE #1 OFFICIAL TEST VECTOR GATE (Design of Rijndael 14R KATs + decrypt + T-table vs Ref 1,000 random pairs!)
static inline void assert_official_test_vectors(const Tables& tbl, bool verbose = true) {
    // Vector 1: K = P = 0001..1f -> 623d2bd4ca3796dc3d02ecf2f37fb637fd3da58509cebb67ab9265b04db51e7d
    u8 k1[32], p1[32], exp1[32], c1_ref[32], c1_tt[32], d1[32];
    for (int i = 0; i < 32; ++i) { k1[i] = (u8)i; p1[i] = (u8)i; }
    hex_to_bytes("623d2bd4ca3796dc3d02ecf2f37fb637fd3da58509cebb67ab9265b04db51e7d", exp1, 32);

    u32 rk1[16][8];
    expand_key(tbl, k1, 14, rk1);
    encrypt_ref(tbl, p1, c1_ref, rk1, 14);
    u32 p1w[8], c1w[8];
    for (int c = 0; c < 8; ++c)
        p1w[c] = (u32)p1[4*c] | ((u32)p1[4*c+1]<<8) | ((u32)p1[4*c+2]<<16) | ((u32)p1[4*c+3]<<24);
    encrypt_ttable(p1w, c1w, &rk1[0][0], tbl.te0, tbl.te1, tbl.te2, tbl.te3, tbl.sbox, 14);
    for (int c = 0; c < 8; ++c) {
        c1_tt[4*c+0] = (u8)(c1w[c] & 0xFFu);
        c1_tt[4*c+1] = (u8)((c1w[c] >> 8) & 0xFFu);
        c1_tt[4*c+2] = (u8)((c1w[c] >> 16) & 0xFFu);
        c1_tt[4*c+3] = (u8)((c1w[c] >> 24) & 0xFFu);
    }
    decrypt_ref(tbl, c1_ref, d1, rk1, 14);
    if (memcmp(c1_ref, exp1, 32) != 0 || memcmp(c1_tt, exp1, 32) != 0 || memcmp(d1, p1, 32) != 0) {
        fprintf(stderr, "[FATAL] Rijndael-256 Official TV #1 FAILED!\n");
        std::exit(1);
    }

    // Vector 2: K = P = 00..00 -> c6227e7740b7e53b5cb77865278eab0726f62366d9aabad908936123a1fc8af3
    u8 k0[32] = {0}, p0[32] = {0}, exp0[32], c0_ref[32], c0_tt[32], d0[32];
    hex_to_bytes("c6227e7740b7e53b5cb77865278eab0726f62366d9aabad908936123a1fc8af3", exp0, 32);
    u32 rk0[16][8];
    expand_key(tbl, k0, 14, rk0);
    encrypt_ref(tbl, p0, c0_ref, rk0, 14);
    u32 p0w[8] = {0}, c0w[8];
    encrypt_ttable(p0w, c0w, &rk0[0][0], tbl.te0, tbl.te1, tbl.te2, tbl.te3, tbl.sbox, 14);
    for (int c = 0; c < 8; ++c) {
        c0_tt[4*c+0] = (u8)(c0w[c] & 0xFFu);
        c0_tt[4*c+1] = (u8)((c0w[c] >> 8) & 0xFFu);
        c0_tt[4*c+2] = (u8)((c0w[c] >> 16) & 0xFFu);
        c0_tt[4*c+3] = (u8)((c0w[c] >> 24) & 0xFFu);
    }
    decrypt_ref(tbl, c0_ref, d0, rk0, 14);
    if (memcmp(c0_ref, exp0, 32) != 0 || memcmp(c0_tt, exp0, 32) != 0 || memcmp(d0, p0, 32) != 0) {
        fprintf(stderr, "[FATAL] Rijndael-256 Official TV #2 FAILED!\n");
        std::exit(1);
    }

    // 1,000 random (P, K) pairs across rounds = 6, 7, 14: verify T-table == Ref == Decrypt inverse == KS inversion!
    u64 st = 0x20260707ABCDEF01ULL;
    for (int idx = 0; idx < 1000; ++idx) {
        int rnds = (idx % 3 == 0) ? 6 : ((idx % 3 == 1) ? 7 : 14);
        u8 mk[32], pt[32], cr[32], ct[32], dec[32], mk_inv[32];
        for (int i = 0; i < 4; ++i) {
            u64 v1 = splitmix64(st++); u64 v2 = splitmix64(st++);
            memcpy(mk + 8*i, &v1, 8);
            memcpy(pt + 8*i, &v2, 8);
        }
        u32 rk[16][8];
        expand_key(tbl, mk, rnds, rk);
        encrypt_ref(tbl, pt, cr, rk, rnds);
        u32 pw[8], cw[8];
        for (int c = 0; c < 8; ++c)
            pw[c] = (u32)pt[4*c] | ((u32)pt[4*c+1]<<8) | ((u32)pt[4*c+2]<<16) | ((u32)pt[4*c+3]<<24);
        encrypt_ttable(pw, cw, &rk[0][0], tbl.te0, tbl.te1, tbl.te2, tbl.te3, tbl.sbox, rnds);
        for (int c = 0; c < 8; ++c) {
            ct[4*c+0] = (u8)(cw[c] & 0xFFu);
            ct[4*c+1] = (u8)((cw[c] >> 8) & 0xFFu);
            ct[4*c+2] = (u8)((cw[c] >> 16) & 0xFFu);
            ct[4*c+3] = (u8)((cw[c] >> 24) & 0xFFu);
        }
        decrypt_ref(tbl, ct, dec, rk, rnds);
        u8 Kr_mat[4][8];
        for (int c = 0; c < 8; ++c)
            for (int r = 0; r < 4; ++r)
                Kr_mat[r][c] = (u8)((rk[rnds][c] >> (8 * r)) & 0xFFu);
        invert_ks_from_single_rk(tbl, Kr_mat, rnds, mk_inv);
        if (memcmp(cr, ct, 32) != 0 || memcmp(dec, pt, 32) != 0 || memcmp(mk_inv, mk, 32) != 0) {
            fprintf(stderr, "[FATAL] Random consistency test #%d (rounds=%d) FAILED!\n", idx, rnds);
            std::exit(1);
        }
    }
    if (verbose) {
        printf("[CPU TV PASS] Rijndael-256 Official KAT #1 (00..1f) & KAT #2 (00..00) + Decrypt + 1,000x (T-table==Ref==KS-Inv for 6R/7R/14R): PASS!\n");
    }
}

} // namespace r256
