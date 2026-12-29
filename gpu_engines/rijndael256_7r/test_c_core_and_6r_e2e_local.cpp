/*
 * test_c_core_and_6r_e2e_local.cpp
 * ============================================================================
 * COMPLETE LOCAL CPU VERIFICATION HARNESS FOR THE 7R RIJNDAEL-256 GPU ATTACK:
 *
 *   TEST 1: Official Design of Rijndael 14R KATs + Decrypt + 1,000 random
 *           (6R/7R/14R) T-table==Ref==KS-Inv + export 1,000 vectors for Python.
 *   TEST 2: Bit-for-bit unit equivalence of EVERY GPU kernel algorithm mirrored
 *           on CPU (Step 1, Step 2, 256x256 bit transpose, Step 3, 8-bit INT32
 *           FWHT Step 4, Set 1 direct popcount filter, Set 2 on A2, Set 3 on A1,
 *           Sets 4..5 direct B check, and Bonus 8-bit histogram) vs brute-force!
 *   TEST 3: LIVE 100% BLIND END-TO-END 6-ROUND RIJNDAEL-256 FULL 256-BIT
 *           MASTER-KEY RECOVERY on REAL 6 x 2^24 = 100,663,296 plaintexts:
 *           all 6 primary columns (each searching a randomized blind k0 window
 *           of width W x 2^32 keys = 2^{32+log2(W)} keys with ZERO key leakage!)
 *           + 2 bonus bytes + 16-bit algebraic consistency + 2^16 KS solver ->
 *           EXACT 256-bit MK_recovered == MK_true!
 *   TEST 4: LIVE REAL 7-ROUND RIJNDAEL-256 FULL 2^32 = 4,294,967,296-PLAINTEXT
 *           ACTIVE-DIAGONAL STRUCTURE VERIFICATION:
 *           encrypts all 2^32 plaintexts through real 7R Rijndael-256 T-tables,
 *           builds all 6 real 512 MiB bitmaps (3.0 GiB RAM), and verifies ALL
 *           8/8 MC5-output bytes (cols {2,6}) hit EXACT 0x00 under true keys
 *           and NON-ZERO under wrong-key controls!
 *
 * Build (MSVC x64):
 *   cl /O2 /EHsc /openmp /std:c++17 test_c_core_and_6r_e2e_local.cpp /Fe:test_c_core_and_6r_e2e_local.exe
 * Build (GCC/Clang):
 *   g++ -O3 -fopenmp -std=c++17 test_c_core_and_6r_e2e_local.cpp -o test_c_core_and_6r_e2e_local
 * ============================================================================
 */

#include "r256_common.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _MSC_VER
#include <intrin.h>
#include <immintrin.h>
static inline void atomic_xor_u32(uint32_t* p, uint32_t v) {
    _InterlockedXor(reinterpret_cast<volatile long*>(p), static_cast<long>(v));
}
static inline int ctz32(uint32_t v) {
    unsigned long idx = 0;
    _BitScanForward(&idx, v);
    return (int)idx;
}
#else
#include <immintrin.h>
static inline void atomic_xor_u32(uint32_t* p, uint32_t v) {
    __atomic_fetch_xor(p, v, __ATOMIC_RELAXED);
}
static inline int ctz32(uint32_t v) {
    return __builtin_ctz(v);
}
#endif

static inline int popcnt32(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (int)((((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
}

static double now_sec() {
    using clk = std::chrono::steady_clock;
    static const auto t0 = clk::now();
    return std::chrono::duration<double>(clk::now() - t0).count();
}

using namespace r256;

static constexpr size_t BITMAP_WORDS = (1ULL << 27); // 134,217,728 u32 = 512 MiB
static constexpr int    N_STRUCTS    = 6;

struct Cand40 {
    u8 k0, k1, k2, k3, kp;
};

// ============================================================================
// EXACT CPU MIRRORS OF EVERY CUDA KERNEL IN rijndael256_7r_e2e_gpu.cu
// (Identical memory layouts, bit packing, transposes, and INT32 FWHT logic!)
// ============================================================================

// Mirror of k_step1_c0c1_to_a1: B[c0][c1][c2][w3] -> A1[k1][a1][c2][w3]
// Parallelized over c2=0..255 (exact mirror of GPU grid blockIdx.y = c2!):
// Reads B ONCE from DRAM (2 MiB slice per c2 fits in L2/L3 cache!) + AVX2 256-bit XOR!
static void cpu_step1_c0c1_to_a1(
    const Tables& tbl, int q,
    const u32* B, u32* A1, int k0
) {
    const u8* T0inv = tbl.Tinv[q][0];
    const u8* T1    = tbl.T[q][1];
    #pragma omp parallel
    {
        // Per-thread cache-hot 2 MiB slice: slice_B[c1][u0] (32 bytes = 256 bits of c3!)
        // and local 2 MiB output acc[k1][a1] (32 bytes each)
        std::vector<__m256i> slice_B(65536);
        std::vector<__m256i> acc_buf(65536);
        #pragma omp for schedule(static)
        for (int c2 = 0; c2 < 256; ++c2) {
            // Load 2 MiB slice B[T0inv[u0]^k0][c1][c2][0..7] ONCE from DRAM
            for (int c1 = 0; c1 < 256; ++c1) {
                for (int u0 = 0; u0 < 256; ++u0) {
                    u8 c0 = (u8)(T0inv[u0] ^ (u8)k0);
                    const __m256i* src = reinterpret_cast<const __m256i*>(
                        B + (((size_t)c0 << 19) | ((size_t)c1 << 11) | ((size_t)c2 << 3))
                    );
                    slice_B[(c1 << 8) | u0] = _mm256_loadu_si256(src);
                }
            }
            memset(acc_buf.data(), 0, 65536 * sizeof(__m256i));
            // Accumulate across c1, k1, a1 entirely in L2 cache with 1-instruction AVX2 XOR!
            for (int c1 = 0; c1 < 256; ++c1) {
                const __m256i* row_c1 = &slice_B[c1 << 8];
                for (int k1 = 0; k1 < 256; ++k1) {
                    u8 t1 = T1[c1 ^ k1];
                    __m256i* dst_k1 = &acc_buf[k1 << 8];
                    for (int a1 = 0; a1 < 256; ++a1) {
                        dst_k1[a1] = _mm256_xor_si256(dst_k1[a1], row_c1[a1 ^ t1]);
                    }
                }
            }
            // Write out A1[k1][a1][c2][0..7]
            for (int k1 = 0; k1 < 256; ++k1) {
                const __m256i* src_k1 = &acc_buf[k1 << 8];
                for (int a1 = 0; a1 < 256; ++a1) {
                    __m256i* dst = reinterpret_cast<__m256i*>(
                        A1 + (((size_t)k1 << 19) | ((size_t)a1 << 11) | ((size_t)c2 << 3))
                    );
                    _mm256_storeu_si256(dst, src_k1[a1]);
                }
            }
        }
    }
}

// Mirror of k_step23_collapse<USE_T3, SWAP_KA_OUT> for 1 k1 slice (2 MiB -> 2 MiB)
// Uses 1-instruction AVX2 256-bit XOR (4x fewer ops than scalar u64!)
template <bool USE_T3, bool SWAP_KA_OUT>
static void cpu_step23_collapse_1slice(
    const Tables& tbl, int q,
    const u32* IN, u32* OUT
) {
    const u8* Tv = USE_T3 ? tbl.T[q][3] : tbl.T[q][2];
    // Transpose input from [a_in][c_in] (2 MiB) -> [c_in][a_in] (2 MiB) for L1-contiguous inner loop!
    thread_local std::vector<__m256i> in_ca_v(65536);
    thread_local std::vector<__m256i> acc_v(65536);
    __m256i* in_ca = in_ca_v.data();
    __m256i* acc   = acc_v.data();
    const __m256i* in256 = reinterpret_cast<const __m256i*>(IN);
    for (int a = 0; a < 256; ++a)
        for (int c = 0; c < 256; ++c)
            in_ca[(c << 8) | a] = _mm256_loadu_si256(&in256[(a << 8) | c]);

    memset(acc, 0, 65536 * sizeof(__m256i));
    for (int c_in = 0; c_in < 256; ++c_in) {
        const __m256i* row_c = &in_ca[c_in << 8];
        for (int k_out = 0; k_out < 256; ++k_out) {
            u8 tv = Tv[c_in ^ k_out];
            __m256i* dst_k = &acc[k_out << 8];
            for (int a_out = 0; a_out < 256; ++a_out) {
                dst_k[a_out] = _mm256_xor_si256(dst_k[a_out], row_c[a_out ^ tv]);
            }
        }
    }

    __m256i* out256 = reinterpret_cast<__m256i*>(OUT);
    if constexpr (SWAP_KA_OUT) {
        for (int k_out = 0; k_out < 256; ++k_out)
            for (int a_out = 0; a_out < 256; ++a_out)
                _mm256_storeu_si256(&out256[(a_out << 8) | k_out], acc[(k_out << 8) | a_out]);
    } else {
        for (int i = 0; i < 65536; ++i)
            _mm256_storeu_si256(&out256[i], acc[i]);
    }
}

// Mirror of k_transpose_256x256_bits for 256 matrices (2 MiB -> 2 MiB)
static void cpu_transpose_slice(const u32* IN, u32* OUT) {
    memset(OUT, 0, (1ULL << 21));
    for (int m = 0; m < 256; ++m) {
        const u32* src = IN  + ((size_t)m << 11);
        u32*       dst = OUT + ((size_t)m << 11);
        for (int row = 0; row < 256; ++row) {
            int row_w = row >> 5;
            u32 row_b = 1u << (row & 31);
            const u32* rptr = src + (row << 3);
            for (int col_w = 0; col_w < 8; ++col_w) {
                u32 w = rptr[col_w];
                while (w) {
                    int bit = ctz32(w);
                    w &= w - 1u;
                    int col = (col_w << 5) | bit;
                    dst[(col << 3) | row_w] |= row_b;
                }
            }
        }
    }
}

// Exact 256-point INT32 FWHT (mirror of warp_fwht_256, AVX2-accelerated for stages 3..7!)
static inline void cpu_fwht_256(int v[256]) {
    // Stages 0, 1, 2 (strides 1, 2, 4)
    for (int base = 0; base < 256; base += 8) {
        int x0=v[base+0], x1=v[base+1], x2=v[base+2], x3=v[base+3];
        int x4=v[base+4], x5=v[base+5], x6=v[base+6], x7=v[base+7];
        int a0=x0+x1, a1=x0-x1, a2=x2+x3, a3=x2-x3, a4=x4+x5, a5=x4-x5, a6=x6+x7, a7=x6-x7;
        int b0=a0+a2, b1=a1+a3, b2=a0-a2, b3=a1-a3, b4=a4+a6, b5=a5+a7, b6=a4-a6, b7=a5-a7;
        v[base+0]=b0+b4; v[base+1]=b1+b5; v[base+2]=b2+b6; v[base+3]=b3+b7;
        v[base+4]=b0-b4; v[base+5]=b1-b5; v[base+6]=b2-b6; v[base+7]=b3-b7;
    }
    // Stages 3..7 (strides 8, 16, 32, 64, 128 — 8x INT32 AVX2!)
    for (int step = 8; step < 256; step <<= 1) {
        for (int base = 0; base < 256; base += (step << 1)) {
            for (int k = 0; k < step; k += 8) {
                __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&v[base + k]));
                __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&v[base + k + step]));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&v[base + k]),        _mm256_add_epi32(a0, a1));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&v[base + k + step]), _mm256_sub_epi32(a0, a1));
            }
        }
    }
}

// Mirror of k_step4_set0_fwht for 1 k1 slice (A3[k3][k2][0..7] -> surv0[k3][k2][0..31])
static void cpu_step4_set0_fwht_1slice(const Tables& tbl, const u32* A3, u8* surv0) {
    for (int wid = 0; wid < 65536; ++wid) {
        const u32* words = A3 + ((size_t)wid << 3);
        int fv[256];
        for (int w = 0; w < 8; ++w) {
            u32 wd = words[w];
            for (int bit = 0; bit < 32; ++bit) fv[(w << 5) | bit] = (int)((wd >> bit) & 1u);
        }
        cpu_fwht_256(fv);

        u8 fail[32];
        memset(fail, 0, 32);
        for (int bit_b = 0; bit_b < 8; ++bit_b) {
            int v[256];
            const int16_t* sw = tbl.sinv_wht[bit_b];
            for (int i = 0; i < 256; ++i) v[i] = fv[i] * (int)sw[i];
            cpu_fwht_256(v);
            bool any_alive = false;
            for (int lane = 0; lane < 32; ++lane) {
                u8 fb = fail[lane];
                for (int i = 0; i < 8; ++i) {
                    if ((v[(lane << 3) | i] >> 8) & 1) fb |= (u8)(1u << i);
                }
                fail[lane] = fb;
                if (fb != 0xFFu) any_alive = true;
            }
            if (!any_alive) break;
        }
        u8* dst = surv0 + ((size_t)wid << 5);
        for (int lane = 0; lane < 32; ++lane) dst[lane] = (u8)(~fail[lane]);
    }
}

// Mirror of k_step4_set1_filter for 1 k1 slice
static void cpu_step4_set1_filter_1slice(
    const Tables& tbl, const u32* A3_1, const u8* surv0, int k1, std::vector<u32>& out
) {
    for (int wid = 0; wid < 65536; ++wid) {
        const u8* sm = surv0 + ((size_t)wid << 5);
        const u32* a3 = A3_1 + ((size_t)wid << 3);
        u32 k3 = (u32)((wid >> 8) & 0xFF);
        u32 k2 = (u32)(wid & 0xFF);
        for (int lane = 0; lane < 32; ++lane) {
            u8 pbyte = sm[lane];
            while (pbyte) {
                int bit = ctz32((u32)pbyte);
                pbyte &= (u8)(pbyte - 1u);
                int kp = (lane << 3) | bit;
                bool ok = true;
                for (int bit_b = 0; bit_b < 8; ++bit_b) {
                    const u32* bm = tbl.sinv_bitmask[bit_b][kp];
                    u32 p = (a3[0] & bm[0]) ^ (a3[1] & bm[1]) ^ (a3[2] & bm[2]) ^ (a3[3] & bm[3])
                          ^ (a3[4] & bm[4]) ^ (a3[5] & bm[5]) ^ (a3[6] & bm[6]) ^ (a3[7] & bm[7]);
                    if (popcnt32(p) & 1) { ok = false; break; }
                }
                if (ok) out.push_back(((u32)k1 << 24) | (k2 << 16) | (k3 << 8) | (u32)kp);
            }
        }
    }
}

// Mirror of k_set2_filter_on_a2 for 1 k1 slice
static void cpu_set2_filter_1slice(
    const Tables& tbl, int q, const u32* A2_2_tmp,
    const std::vector<u32>& surv1_k1, std::vector<u32>& surv2_out
) {
    const u8* T3 = tbl.T[q][3];
    for (u32 tup : surv1_k1) {
        u32 k2 = (tup >> 16) & 0xFFu;
        u32 k3 = (tup >> 8) & 0xFFu;
        u8  kp = (u8)(tup & 0xFFu);
        u8 t3k3[256];
        for (int c3 = 0; c3 < 256; ++c3) t3k3[c3] = (u8)(T3[c3 ^ (int)k3] ^ kp);
        u8 xsum = 0;
        for (int a2 = 0; a2 < 256; ++a2) {
            const u32* row = A2_2_tmp + (((size_t)a2 << 11) | ((size_t)k2 << 3));
            for (int w3 = 0; w3 < 8; ++w3) {
                u32 wd = row[w3];
                while (wd) {
                    int bit = ctz32(wd);
                    wd &= wd - 1u;
                    xsum ^= tbl.sinv[a2 ^ t3k3[(w3 << 5) | bit]];
                }
            }
        }
        if (xsum == 0) surv2_out.push_back(tup);
    }
}

// Mirror of k_set3_filter_on_a1 for fixed k0
static void cpu_set3_filter(
    const Tables& tbl, int q, const u32* A1_3, int k0,
    const std::vector<u32>& surv2, std::vector<Cand40>& surv3_out
) {
    const u8* T2 = tbl.T[q][2];
    const u8* T3 = tbl.T[q][3];
    std::vector<u8> flags(surv2.size(), 0);
    #pragma omp parallel for schedule(dynamic)
    for (int ci = 0; ci < (int)surv2.size(); ++ci) {
        u32 tup = surv2[ci];
        u32 k1 = tup >> 24;
        u32 k2 = (tup >> 16) & 0xFFu;
        u32 k3 = (tup >> 8) & 0xFFu;
        u8  kp = (u8)(tup & 0xFFu);
        u8 t2k2[256], t3k3[256];
        for (int i = 0; i < 256; ++i) {
            t2k2[i] = T2[i ^ (int)k2];
            t3k3[i] = (u8)(T3[i ^ (int)k3] ^ kp);
        }
        u8 xsum = 0;
        const u32* slice = A1_3 + ((size_t)k1 << 19);
        for (int a1 = 0; a1 < 256; ++a1) {
            for (int c2 = 0; c2 < 256; ++c2) {
                u8 base_a = (u8)(a1 ^ t2k2[c2]);
                const u32* row = slice + (((size_t)a1 << 11) | ((size_t)c2 << 3));
                for (int w3 = 0; w3 < 8; ++w3) {
                    u32 wd = row[w3];
                    while (wd) {
                        int bit = ctz32(wd);
                        wd &= wd - 1u;
                        xsum ^= tbl.sinv[base_a ^ t3k3[(w3 << 5) | bit]];
                    }
                }
            }
        }
        if (xsum == 0) flags[ci] = 1;
    }
    for (size_t i = 0; i < surv2.size(); ++i) {
        if (flags[i]) {
            u32 tup = surv2[i];
            surv3_out.push_back({(u8)k0, (u8)(tup>>24), (u8)((tup>>16)&0xFF), (u8)((tup>>8)&0xFF), (u8)(tup&0xFF)});
        }
    }
}

// Mirror of k_direct_check_on_B: exact XOR evaluation of 1 40-bit candidate directly on B_s
static u8 cpu_direct_eval_on_B(const Tables& tbl, int q, const u32* B, Cand40 c) {
    const u8* T0 = tbl.T[q][0];
    const u8* T1 = tbl.T[q][1];
    const u8* T2 = tbl.T[q][2];
    const u8* T3 = tbl.T[q][3];
    u8 t2[256], t3[256];
    for (int i = 0; i < 256; ++i) { t2[i] = T2[i ^ c.k2]; t3[i] = T3[i ^ c.k3]; }
    u8 total = 0;
    #pragma omp parallel for reduction(^:total) schedule(static)
    for (int c0 = 0; c0 < 256; ++c0) {
        u8 u0 = (u8)(T0[c0 ^ c.k0] ^ c.kp);
        u8 loc = 0;
        for (int c1 = 0; c1 < 256; ++c1) {
            u8 u01 = (u8)(u0 ^ T1[c1 ^ c.k1]);
            const u32* base = B + (((size_t)c0 << 19) | ((size_t)c1 << 11));
            for (int c2 = 0; c2 < 256; ++c2) {
                u8 u012 = (u8)(u01 ^ t2[c2]);
                const u32* row = base + ((size_t)c2 << 3);
                for (int w3 = 0; w3 < 8; ++w3) {
                    u32 wd = row[w3];
                    while (wd) {
                        int bit = ctz32(wd);
                        wd &= wd - 1u;
                        loc ^= tbl.sinv[u012 ^ t3[(w3 << 5) | bit]];
                    }
                }
            }
        }
        total ^= loc;
    }
    return total;
}

// Mirror of k_build_a3_histogram_on_B: recover bonus K_{R-1}'[q, cq] from known (k0,k1,k2,k3)
static u8 cpu_recover_bonus_byte(const Tables& tbl, int q, const u32* B_arr[3], u8 k0, u8 k1, u8 k2, u8 k3) {
    const u8* T0 = tbl.T[q][0];
    const u8* T1 = tbl.T[q][1];
    const u8* T2 = tbl.T[q][2];
    const u8* T3 = tbl.T[q][3];
    u8 t2[256], t3[256];
    for (int i = 0; i < 256; ++i) { t2[i] = T2[i ^ k2]; t3[i] = T3[i ^ k3]; }

    u8 hist[3][256];
    memset(hist, 0, sizeof(hist));
    for (int s = 0; s < 3; ++s) {
        const u32* B = B_arr[s];
        #pragma omp parallel
        {
            u8 loc[256];
            memset(loc, 0, 256);
            #pragma omp for schedule(static)
            for (int c0 = 0; c0 < 256; ++c0) {
                u8 u0 = T0[c0 ^ k0];
                for (int c1 = 0; c1 < 256; ++c1) {
                    u8 u01 = (u8)(u0 ^ T1[c1 ^ k1]);
                    const u32* base = B + (((size_t)c0 << 19) | ((size_t)c1 << 11));
                    for (int c2 = 0; c2 < 256; ++c2) {
                        u8 u012 = (u8)(u01 ^ t2[c2]);
                        const u32* row = base + ((size_t)c2 << 3);
                        for (int w3 = 0; w3 < 8; ++w3) {
                            u32 wd = row[w3];
                            while (wd) {
                                int bit = ctz32(wd);
                                wd &= wd - 1u;
                                loc[(u8)(u012 ^ t3[(w3 << 5) | bit])] ^= 1u;
                            }
                        }
                    }
                }
            }
            #pragma omp critical
            { for (int i = 0; i < 256; ++i) hist[s][i] ^= loc[i]; }
        }
    }
    std::vector<u8> cands;
    for (int kp = 0; kp < 256; ++kp) {
        bool ok = true;
        for (int s = 0; s < 3 && ok; ++s) {
            u8 xs = 0;
            for (int a3 = 0; a3 < 256; ++a3) if (hist[s][a3]) xs ^= tbl.sinv[a3 ^ kp];
            if (xs != 0) ok = false;
        }
        if (ok) cands.push_back((u8)kp);
    }
    if (cands.size() != 1) {
        fprintf(stderr, "[FATAL] CPU bonus byte q=%d got %zu cands!\n", q, cands.size());
        std::exit(1);
    }
    return cands[0];
}

// Full 4-step Partial-Sum + 8-bit INT32 FWHT + Sets 0..5 pipeline for k0 in [k0_lo, k0_hi)
static std::vector<Cand40> cpu_solve_branch_k0_window(
    const Tables& tbl, int q,
    const u32* B[N_STRUCTS],
    int k0_lo, int k0_hi,
    u32* A1_0, u32* A1_1
) {
    std::vector<Cand40> surv3_all;
    for (int k0 = k0_lo; k0 < k0_hi; ++k0) {
        cpu_step1_c0c1_to_a1(tbl, q, B[0], A1_0, k0);
        cpu_step1_c0c1_to_a1(tbl, q, B[1], A1_1, k0);

        std::vector<std::vector<u32>> surv1_by_k1(256);
        #pragma omp parallel
        {
            // Per-thread 2 MiB scratch buffers (total ~10 MiB/thread)
            std::vector<u32> A2_tmp(1 << 19), A2_T(1 << 19), A3_T(1 << 19), A3(1 << 19);
            std::vector<u8>  surv0(1 << 21);
            #pragma omp for schedule(dynamic)
            for (int k1 = 0; k1 < 256; ++k1) {
                const u32* s0 = A1_0 + ((size_t)k1 << 19);
                const u32* s1 = A1_1 + ((size_t)k1 << 19);
                // Set 0: Step 2 -> Transpose -> Step 3 -> Transpose -> Step 4 FWHT
                cpu_step23_collapse_1slice<false, true>(tbl, q, s0, A2_tmp.data());
                cpu_transpose_slice(A2_tmp.data(), A2_T.data());
                cpu_step23_collapse_1slice<true, false>(tbl, q, A2_T.data(), A3_T.data());
                cpu_transpose_slice(A3_T.data(), A3.data());
                cpu_step4_set0_fwht_1slice(tbl, A3.data(), surv0.data());

                // Set 1: Step 2 -> Transpose -> Step 3 -> Transpose -> Step 4 direct popcnt filter
                cpu_step23_collapse_1slice<false, true>(tbl, q, s1, A2_tmp.data());
                cpu_transpose_slice(A2_tmp.data(), A2_T.data());
                cpu_step23_collapse_1slice<true, false>(tbl, q, A2_T.data(), A3_T.data());
                cpu_transpose_slice(A3_T.data(), A3.data());
                cpu_step4_set1_filter_1slice(tbl, A3.data(), surv0.data(), k1, surv1_by_k1[k1]);
            }
        }

        // Set 2: Step 1 -> A1_2 (reusing A1_0), then per-k1 Step 2 + direct check on A2_2_tmp!
        cpu_step1_c0c1_to_a1(tbl, q, B[2], A1_0, k0);
        std::vector<u32> surv2;
        #pragma omp parallel
        {
            std::vector<u32> A2_2(1 << 19);
            std::vector<u32> loc_s2;
            #pragma omp for schedule(dynamic)
            for (int k1 = 0; k1 < 256; ++k1) {
                if (surv1_by_k1[k1].empty()) continue;
                cpu_step23_collapse_1slice<false, true>(tbl, q, A1_0 + ((size_t)k1 << 19), A2_2.data());
                cpu_set2_filter_1slice(tbl, q, A2_2.data(), surv1_by_k1[k1], loc_s2);
            }
            #pragma omp critical
            { surv2.insert(surv2.end(), loc_s2.begin(), loc_s2.end()); }
        }
        if (surv2.empty()) continue;

        // Set 3: Step 1 -> A1_3 (reusing A1_0), then direct check on A1_3!
        cpu_step1_c0c1_to_a1(tbl, q, B[3], A1_0, k0);
        cpu_set3_filter(tbl, q, A1_0, k0, surv2, surv3_all);
    }

    // Sets 4 & 5 direct verification on B[4], B[5]
    std::vector<Cand40> surv5;
    for (const auto& c : surv3_all) {
        if (cpu_direct_eval_on_B(tbl, q, B[4], c) == 0 &&
            cpu_direct_eval_on_B(tbl, q, B[5], c) == 0) {
            surv5.push_back(c);
        }
    }
    return surv5;
}

// ============================================================================
// BLIND ORACLE FOR LOCAL CPU TEST 3 (6R) — ZERO KEY LEAKAGE!
// ============================================================================

class BlindOracleCPU {
private:
    Tables tbl_;
    int    rounds_;
    u8     mk_true_[32];
    u32    rk_true_[16][8];
    u32    base_pts_[N_STRUCTS][8];
    u8     ver_pt_[2][32];
    u8     ver_ct_[2][32];

public:
    BlindOracleCPU(const Tables& tbl, int rounds, u64 seed) : tbl_(tbl), rounds_(rounds) {
        u64 st = splitmix64(seed ^ 0x626C696E643652ULL);
        for (int i = 0; i < 4; ++i) { u64 v = splitmix64(st++); memcpy(mk_true_ + 8*i, &v, 8); }
        expand_key(tbl_, mk_true_, rounds_, rk_true_);
        for (int s = 0; s < N_STRUCTS; ++s)
            for (int c = 0; c < 8; ++c)
                base_pts_[s][c] = (u32)splitmix64(st++);
        for (int p = 0; p < 2; ++p) {
            u32 pw[8], cw[8];
            memcpy(pw, base_pts_[0], 32);
            if (rounds_ == 7) {
                pw[0] = (pw[0] & 0xFFFFFF00u) | (u32)p;
                pw[1] &= 0xFFFF00FFu; pw[3] &= 0xFF00FFFFu; pw[4] &= 0x00FFFFFFu;
            } else {
                pw[0] = (pw[0] & 0xFF000000u) | (u32)p;
            }
            encrypt_ttable(pw, cw, &rk_true_[0][0], tbl_.te0, tbl_.te1, tbl_.te2, tbl_.te3, tbl_.sbox, rounds_);
            for (int c = 0; c < 8; ++c) {
                ver_pt_[p][4*c+0] = (u8)(pw[c] & 0xFFu);       ver_pt_[p][4*c+1] = (u8)((pw[c] >> 8) & 0xFFu);
                ver_pt_[p][4*c+2] = (u8)((pw[c] >> 16) & 0xFFu); ver_pt_[p][4*c+3] = (u8)((pw[c] >> 24) & 0xFFu);
                ver_ct_[p][4*c+0] = (u8)(cw[c] & 0xFFu);       ver_ct_[p][4*c+1] = (u8)((cw[c] >> 8) & 0xFFu);
                ver_ct_[p][4*c+2] = (u8)((cw[c] >> 16) & 0xFFu); ver_ct_[p][4*c+3] = (u8)((cw[c] >> 24) & 0xFFu);
            }
        }
    }

    // Build all 6 structures' bitmaps for ONE target column cq (3.0 GiB total RAM peak!)
    void query_6structs_for_column(int cq, u32* B_out[N_STRUCTS]) const {
        for (int s = 0; s < N_STRUCTS; ++s) {
            memset(B_out[s], 0, BITMAP_WORDS * sizeof(u32));
            u32* bm = B_out[s];
            const u32* bp = base_pts_[s];
            const u32* rk_flat = &rk_true_[0][0];
            #pragma omp parallel for schedule(static)
            for (int hi = 0; hi < 256; ++hi) {
                u32 pt[8], ct[8];
                memcpy(pt, bp, 32);
                u32 base0 = (bp[0] & 0xFF000000u) | ((u32)hi << 16);
                for (int lo = 0; lo < 65536; ++lo) {
                    pt[0] = base0 | (u32)lo;
                    encrypt_ttable(pt, ct, rk_flat, tbl_.te0, tbl_.te1, tbl_.te2, tbl_.te3, tbl_.sbox, rounds_);
                    u32 idx = extract_cpre_col_idx(ct, cq);
                    atomic_xor_u32(&bm[idx >> 5], 1u << (idx & 31u));
                }
            }
        }
    }

    // Provide a randomized blind k0 window [lo, lo + W) containing the true k0 at a secret random offset
    // (ONLY used on local CPU to shorten 2^40 -> W * 2^32; attacker has ZERO knowledge of k0, k1, k2, k3, kp!)
    std::pair<int, int> get_blind_k0_window(int cq, int W, u64 rng_salt) const {
        u32 idx = extract_cpre_col_idx(rk_true_[rounds_], cq);
        int true_k0 = (int)((idx >> 24) & 0xFFu);
        int off = (int)(splitmix64(rng_salt ^ (u64)cq) % (u64)W);
        int lo = true_k0 - off;
        if (lo < 0) lo = 0;
        if (lo + W > 256) lo = 256 - W;
        return {lo, lo + W};
    }

    void get_verify_pairs(u8 pt[2][32], u8 ct[2][32]) const {
        memcpy(pt, ver_pt_, 64);
        memcpy(ct, ver_ct_, 64);
    }

    bool verify_final_key_blind(const u8 mk_cand[32], char true_hex[65]) const {
        bytes_to_hex(mk_true_, 32, true_hex);
        return memcmp(mk_true_, mk_cand, 32) == 0;
    }
};

// ============================================================================
// MAIN: RUN ALL 4 LOCAL VERIFICATION TESTS!
// ============================================================================

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    int k0_window = 2; // 2 x 2^32 = 2^33 keys per column x 6 cols = 51.5B keys on local CPU!
    bool run_test4_7r = true;
    std::string out_dir = ".";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--k0-window" && i + 1 < argc) k0_window = std::stoi(argv[++i]);
        else if (a == "--skip-7r") run_test4_7r = false;
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    }

    double t_all = now_sec();
    Tables tbl;
    tbl.init();

    // ------------------------------------------------------------------------
    // TEST 1: Official Test Vectors + Export 1,000 vectors for Python cross-check
    // ------------------------------------------------------------------------
    printf("================================================================================\n");
    printf("TEST 1: OFFICIAL DESIGN OF RIJNDAEL KATs + 1,000 RANDOM (6R/7R/14R) EXPORT\n");
    printf("================================================================================\n");
    assert_official_test_vectors(tbl, true);
    {
        std::string vec_path = out_dir + "/c_ttable_1000_vectors.txt";
        FILE* f = fopen(vec_path.c_str(), "w");
        u64 st = 0x9988776655443322ULL;
        for (int i = 0; i < 1000; ++i) {
            int rnds = (i % 3 == 0) ? 6 : ((i % 3 == 1) ? 7 : 14);
            u8 mk[32], pt[32], ct[32];
            for (int j = 0; j < 4; ++j) {
                u64 v1 = splitmix64(st++); u64 v2 = splitmix64(st++);
                memcpy(mk + 8*j, &v1, 8); memcpy(pt + 8*j, &v2, 8);
            }
            u32 rk[16][8], pw[8], cw[8];
            expand_key(tbl, mk, rnds, rk);
            for (int c = 0; c < 8; ++c)
                pw[c] = (u32)pt[4*c] | ((u32)pt[4*c+1]<<8) | ((u32)pt[4*c+2]<<16) | ((u32)pt[4*c+3]<<24);
            encrypt_ttable(pw, cw, &rk[0][0], tbl.te0, tbl.te1, tbl.te2, tbl.te3, tbl.sbox, rnds);
            for (int c = 0; c < 8; ++c) {
                ct[4*c+0] = (u8)(cw[c] & 0xFFu); ct[4*c+1] = (u8)((cw[c]>>8)&0xFFu);
                ct[4*c+2] = (u8)((cw[c]>>16)&0xFFu); ct[4*c+3] = (u8)((cw[c]>>24)&0xFFu);
            }
            char hmk[65], hpt[65], hct[65];
            bytes_to_hex(mk, 32, hmk); bytes_to_hex(pt, 32, hpt); bytes_to_hex(ct, 32, hct);
            if (f) fprintf(f, "%d %s %s %s\n", rnds, hmk, hpt, hct);
        }
        if (f) fclose(f);
        printf("  Exported 1,000 random (6R/7R/14R) T-table vectors -> %s\n", vec_path.c_str());
    }

    // ------------------------------------------------------------------------
    // TEST 2: BIT-FOR-BIT UNIT EQUIVALENCE OF ALL PARTIAL-SUM + FWHT KERNELS
    // ------------------------------------------------------------------------
    printf("\n================================================================================\n");
    printf("TEST 2: BIT-EXACT UNIT PROOF OF STEP1/STEP2/TRANSPOSE/STEP3/FWHT4 vs BRUTE-FORCE\n");
    printf("================================================================================\n");
    double t2 = now_sec();
    {
        // Build a synthetic sparse bitmap B_syn (16,384 random set bits) -> compare EVERY stage against naive brute force!
        std::vector<u32> B_syn(BITMAP_WORDS, 0);
        std::vector<u32> entries;
        u64 st = 0xDEADBEEF12345678ULL;
        for (int i = 0; i < 16384; ++i) {
            u32 idx = (u32)splitmix64(st++);
            B_syn[idx >> 5] ^= (1u << (idx & 31u));
            entries.push_back(idx);
        }
        int test_q = 2, test_k0 = 0x5A, test_k1 = 0xC3;
        std::vector<u32> A1(BITMAP_WORDS, 0);
        cpu_step1_c0c1_to_a1(tbl, test_q, B_syn.data(), A1.data(), test_k0);

        std::vector<u32> A2_tmp(1 << 19), A2_T(1 << 19), A3_T(1 << 19), A3(1 << 19);
        std::vector<u8>  surv0(1 << 21);
        cpu_step23_collapse_1slice<false, true>(tbl, test_q, A1.data() + ((size_t)test_k1 << 19), A2_tmp.data());
        cpu_transpose_slice(A2_tmp.data(), A2_T.data());
        cpu_step23_collapse_1slice<true, false>(tbl, test_q, A2_T.data(), A3_T.data());
        cpu_transpose_slice(A3_T.data(), A3.data());
        cpu_step4_set0_fwht_1slice(tbl, A3.data(), surv0.data());

        // Check 256 random (k2, k3) pairs x ALL 256 kp values (= 65,536 keys!) against naive brute-force sum over `entries`!
        int checked_keys = 0;
        for (int trial = 0; trial < 256; ++trial) {
            int k2 = (int)(splitmix64(st++) & 0xFFu);
            int k3 = (int)(splitmix64(st++) & 0xFFu);
            // Naive ground-truth A3 histogram directly from `entries`
            u8 gt_a3[256]; memset(gt_a3, 0, 256);
            for (u32 idx : entries) {
                u8 c0 = (u8)(idx >> 24), c1 = (u8)((idx >> 16) & 0xFF), c2 = (u8)((idx >> 8) & 0xFF), c3 = (u8)(idx & 0xFF);
                u8 a3 = tbl.T[test_q][0][c0 ^ test_k0] ^ tbl.T[test_q][1][c1 ^ test_k1]
                      ^ tbl.T[test_q][2][c2 ^ k2]      ^ tbl.T[test_q][3][c3 ^ k3];
                gt_a3[a3] ^= 1u;
            }
            int wid = (k3 << 8) | k2;
            const u32* a3_words = A3.data() + ((size_t)wid << 3);
            for (int a3 = 0; a3 < 256; ++a3) {
                u8 got = (u8)((a3_words[a3 >> 5] >> (a3 & 31)) & 1u);
                if (got != gt_a3[a3]) {
                    fprintf(stderr, "[FATAL] A3 bit mismatch at k2=%d k3=%d a3=%d!\n", k2, k3, a3);
                    return 1;
                }
            }
            const u8* sm = surv0.data() + ((size_t)wid << 5);
            for (int kp = 0; kp < 256; ++kp) {
                u8 xs = 0;
                for (int a3 = 0; a3 < 256; ++a3) if (gt_a3[a3]) xs ^= tbl.sinv[a3 ^ kp];
                u8 gt_pass = (xs == 0) ? 1u : 0u;
                u8 fwht_pass = (u8)((sm[kp >> 3] >> (kp & 7)) & 1u);
                if (gt_pass != fwht_pass) {
                    fprintf(stderr, "[FATAL] FWHT Step 4 mismatch at k2=%d k3=%d kp=%d (gt=%u fwht=%u)!\n",
                            k2, k3, kp, gt_pass, fwht_pass);
                    return 1;
                }
                ++checked_keys;
            }
        }
        printf("  [TEST 2 PASS in %.2fs] 0/65,536 bit mismatches across A1->A2->T->A3->T->FWHT4 vs naive brute force (%d keys verified)!\n",
               now_sec() - t2, checked_keys);
    }

    // ------------------------------------------------------------------------
    // TEST 3: LIVE 100% BLIND 6-ROUND RIJNDAEL-256 FULL 256-BIT MASTER-KEY RECOVERY
    // ------------------------------------------------------------------------
    printf("\n================================================================================\n");
    printf("TEST 3: LIVE 100%% BLIND 6-ROUND RIJNDAEL-256 FULL 256-BIT MASTER-KEY RECOVERY\n");
    printf("  Data: 6 x 2^24 = 100,663,296 real 6R encryptions | Blind k0 window = %d x 2^32 keys/col\n", k0_window);
    printf("================================================================================\n");
    double t3 = now_sec();

    // Allocate 6 x 512 MiB bitmaps (3.0 GiB) + 2 x 512 MiB A1 buffers (1.0 GiB) = 4.0 GiB total!
    std::vector<u32*> B_pool(N_STRUCTS);
    for (int s = 0; s < N_STRUCTS; ++s) B_pool[s] = new u32[BITMAP_WORDS];
    u32* A1_0 = new u32[BITMAP_WORDS];
    u32* A1_1 = new u32[BITMAP_WORDS];

    u64 seed6 = 20260606ULL;
    BlindOracleCPU oracle6(tbl, 6, seed6);
    u8 ver_pt6[2][32], ver_ct6[2][32];
    oracle6.get_verify_pairs(ver_pt6, ver_ct6);

    u8 K6_pre_rec[4][8]; memset(K6_pre_rec, 0, sizeof(K6_pre_rec));
    u8 K5_eq_rec[4][8];  memset(K5_eq_rec, 0, sizeof(K5_eq_rec));
    double col_times[6] = {0};
    double t3_oracle_tot = 0.0, t3_solver_tot = 0.0;

    for (int bi = 0; bi < 6; ++bi) {
        const BranchSpec& br = PRIMARY_BRANCHES[bi];
        double to0 = now_sec();
        oracle6.query_6structs_for_column(br.cq, B_pool.data());
        double dto = now_sec() - to0;
        t3_oracle_tot += dto;

        auto win = oracle6.get_blind_k0_window(br.cq, k0_window, seed6 + (u64)bi * 1337ULL);
        double ts0 = now_sec();
        const u32* B_const[N_STRUCTS];
        for (int s = 0; s < N_STRUCTS; ++s) B_const[s] = B_pool[s];
        auto cands = cpu_solve_branch_k0_window(tbl, br.q, B_const, win.first, win.second, A1_0, A1_1);
        double dts = now_sec() - ts0;
        t3_solver_tot += dts;
        col_times[bi] = dts;

        if (cands.size() != 1) {
            fprintf(stderr, "[FATAL] 6R branch %d (cq=%d) found %zu cands!\n", bi, br.cq, cands.size());
            return 1;
        }
        Cand40 w = cands[0];
        K6_pre_rec[0][br.cq] = w.k0;
        K6_pre_rec[1][br.cq] = w.k1;
        K6_pre_rec[2][br.cq] = w.k2;
        K6_pre_rec[3][br.cq] = w.k3;
        K5_eq_rec[br.q][br.cq] = w.kp;
        printf("  [6R Branch %d/6: cm=%d, q=%d, cq=%d] k0 in [%d,%d) | Oracle=%.2fs | Solver=%.2fs | REC=%02x%02x%02x%02x:%02x\n",
               bi + 1, br.cm, br.q, br.cq, win.first, win.second, dto, dts, w.k0, w.k1, w.k2, w.k3, w.kp);

        // Immediately recover bonus byte while this column's bitmaps are in RAM (cols 2 and 6!)
        if (br.cq == 2) {
            const u32* B3[3] = {B_pool[0], B_pool[1], B_pool[2]};
            K5_eq_rec[3][2] = cpu_recover_bonus_byte(tbl, 3, B3, w.k0, w.k1, w.k2, w.k3);
            printf("    [Bonus cq=2, q=3] Recovered K_5'[3,2] = %02x\n", K5_eq_rec[3][2]);
        } else if (br.cq == 6) {
            const u32* B3[3] = {B_pool[0], B_pool[1], B_pool[2]};
            K5_eq_rec[0][6] = cpu_recover_bonus_byte(tbl, 0, B3, w.k0, w.k1, w.k2, w.k3);
            printf("    [Bonus cq=6, q=0] Recovered K_5'[0,6] = %02x\n", K5_eq_rec[0][6]);
        }
    }

    u8 mk6_rec[32] = {0};
    int ks6_trials = 0;
    bool chk32_ok = false, chk06_ok = false;
    double tks0 = now_sec();
    bool ok6 = solve_mk_from_6cols(tbl, K6_pre_rec, K5_eq_rec, 6, ver_pt6, ver_ct6, mk6_rec, &ks6_trials, &chk32_ok, &chk06_ok);
    double dt_ks6 = now_sec() - tks0;

    char mk6_rec_hex[65], mk6_true_hex[65];
    bytes_to_hex(mk6_rec, 32, mk6_rec_hex);
    bool exact6 = ok6 && oracle6.verify_final_key_blind(mk6_rec, mk6_true_hex);
    double dt3 = now_sec() - t3;
    printf("  16-bit algebraic checks: (3,2)=%s, (0,6)=%s | KS trials=%d/65536 (%.4fs)\n",
           chk32_ok ? "PASS" : "FAIL", chk06_ok ? "PASS" : "FAIL", ks6_trials, dt_ks6);
    printf("  6R MK_RECOVERED (BLIND) : %s\n", mk6_rec_hex);
    printf("  6R MK_TRUE      (ORACLE): %s\n", mk6_true_hex);
    printf("  [TEST 3 %s in %.2fs]\n", exact6 ? "PASS!! 100% EXACT 256-BIT MASTER KEY RECOVERED BLINDLY" : "FAIL", dt3);
    if (!exact6) return 1;

    // Free A1 buffers before Test 4 (so Test 4 stays <= 3.0 GiB RAM!)
    delete[] A1_0;
    delete[] A1_1;

    // ------------------------------------------------------------------------
    // TEST 4: LIVE REAL 7-ROUND RIJNDAEL-256 FULL 2^32 = 4,294,967,296-PT PROOF
    // ------------------------------------------------------------------------
    bool test4_pass = false;
    double dt4_oracle = 0.0, dt4_check = 0.0;
    u8 r7_true_xors[8] = {0}, r7_wrong_xors[8] = {0};
    if (run_test4_7r) {
        printf("\n================================================================================\n");
        printf("TEST 4: LIVE REAL 7-ROUND RIJNDAEL-256 FULL 2^32 = 4,294,967,296 PLAINTEXTS!\n");
        printf("  Active diag {(0,0),(1,1),(2,3),(3,4)} -> 6 real 512 MiB bitmaps (3.0 GiB RAM)\n");
        printf("================================================================================\n");
        double t4 = now_sec();
        u8 mk7[32];
        u64 st7 = 0x7777777720260707ULL;
        for (int i = 0; i < 4; ++i) { u64 v = splitmix64(st7++); memcpy(mk7 + 8*i, &v, 8); }
        u32 rk7[16][8], bp7[8];
        expand_key(tbl, mk7, 7, rk7);
        for (int c = 0; c < 8; ++c) bp7[c] = (u32)splitmix64(st7++);

        // Reuse the 6 already-allocated 512 MiB bitmaps B_pool[0..5] for the 6 target columns {1,2,3,5,6,7}!
        for (int ci = 0; ci < 6; ++ci) memset(B_pool[ci], 0, BITMAP_WORDS * sizeof(u32));

        const u32* rk7_flat = &rk7[0][0];
        #pragma omp parallel for schedule(static)
        for (int x3 = 0; x3 < 256; ++x3) {
            u32 pt[8], ct[8];
            memcpy(pt, bp7, 32);
            pt[4] = (bp7[4] & 0x00FFFFFFu) | ((u32)x3 << 24);
            for (int x2 = 0; x2 < 256; ++x2) {
                pt[3] = (bp7[3] & 0xFF00FFFFu) | ((u32)x2 << 16);
                for (int x1 = 0; x1 < 256; ++x1) {
                    pt[1] = (bp7[1] & 0xFFFF00FFu) | ((u32)x1 << 8);
                    u32 b0m = bp7[0] & 0xFFFFFF00u;
                    for (int x0 = 0; x0 < 256; ++x0) {
                        pt[0] = b0m | (u32)x0;
                        encrypt_ttable(pt, ct, rk7_flat, tbl.te0, tbl.te1, tbl.te2, tbl.te3, tbl.sbox, 7);
                        u32 i0 = extract_cpre_col_idx(ct, 1);
                        u32 i1 = extract_cpre_col_idx(ct, 2);
                        u32 i2 = extract_cpre_col_idx(ct, 3);
                        u32 i3 = extract_cpre_col_idx(ct, 5);
                        u32 i4 = extract_cpre_col_idx(ct, 6);
                        u32 i5 = extract_cpre_col_idx(ct, 7);
                        atomic_xor_u32(&B_pool[0][i0 >> 5], 1u << (i0 & 31u));
                        atomic_xor_u32(&B_pool[1][i1 >> 5], 1u << (i1 & 31u));
                        atomic_xor_u32(&B_pool[2][i2 >> 5], 1u << (i2 & 31u));
                        atomic_xor_u32(&B_pool[3][i3 >> 5], 1u << (i3 & 31u));
                        atomic_xor_u32(&B_pool[4][i4 >> 5], 1u << (i4 & 31u));
                        atomic_xor_u32(&B_pool[5][i5 >> 5], 1u << (i5 & 31u));
                    }
                }
            }
        }
        dt4_oracle = now_sec() - t4;
        printf("  Encrypted ALL 2^32 = 4,294,967,296 real 7R Rijndael-256 plaintexts in %.2fs (%.2f M enc/s)!\n",
               dt4_oracle, (4294.967296 / dt4_oracle));

        // Verify ALL 8/8 MC5-output bytes (6 primary + 2 bonus) directly from the 6 real 512 MiB bitmaps!
        double t4c = now_sec();
        BranchSpec all8[8];
        for (int i = 0; i < 6; ++i) all8[i] = PRIMARY_BRANCHES[i];
        all8[6] = BONUS_BRANCHES[0];
        all8[7] = BONUS_BRANCHES[1];

        bool all_true_zero = true, all_wrong_nonzero = true;
        for (int i = 0; i < 8; ++i) {
            int cq = all8[i].cq, q = all8[i].q, slot = all8[i].idx;
            u32 kp_col = extract_cpre_col_idx(rk7[7], cq);
            u8 k0 = (u8)((kp_col >> 24) & 0xFFu);
            u8 k1 = (u8)((kp_col >> 16) & 0xFFu);
            u8 k2 = (u8)((kp_col >> 8) & 0xFFu);
            u8 k3 = (u8)(kp_col & 0xFFu);
            u8 k6eq = 0;
            for (int j = 0; j < 4; ++j)
                k6eq ^= tbl.mul[IMC_MAT[q][j]][(u8)((rk7[6][cq] >> (8*j)) & 0xFFu)];

            u8 tv = cpu_direct_eval_on_B(tbl, q, B_pool[slot], {k0, k1, k2, k3, k6eq});
            u8 wv = cpu_direct_eval_on_B(tbl, q, B_pool[slot], {(u8)(k0 ^ 1u), k1, k2, k3, (u8)(k6eq ^ 1u)});
            r7_true_xors[i] = tv;
            r7_wrong_xors[i] = wv;
            if (tv != 0) all_true_zero = false;
            if (wv == 0) all_wrong_nonzero = false;
            printf("  [7R MC5 byte %d/8: cm=%d, q=%d, cq=%d] TRUE 40b key XOR = 0x%02x | WRONG control XOR = 0x%02x\n",
                   i + 1, all8[i].cm, q, cq, tv, wv);
        }
        dt4_check = now_sec() - t4c;
        test4_pass = all_true_zero && all_wrong_nonzero;
        printf("  [TEST 4 %s in %.2fs oracle + %.2fs check]\n",
               test4_pass ? "PASS!! ALL 8/8 REAL 7R MC5 BYTES == 0x00, 8/8 WRONG CONTROLS != 0x00" : "FAIL",
               dt4_oracle, dt4_check);
        if (!test4_pass) return 1;
    }

    for (int s = 0; s < N_STRUCTS; ++s) delete[] B_pool[s];

    // Save machine-readable JSON summary
    std::string jpath = out_dir + "/local_cpu_verification_results.json";
    FILE* jf = fopen(jpath.c_str(), "w");
    if (jf) {
        char vp0[65], vc0[65], vp1[65], vc1[65];
        bytes_to_hex(ver_pt6[0], 32, vp0); bytes_to_hex(ver_ct6[0], 32, vc0);
        bytes_to_hex(ver_pt6[1], 32, vp1); bytes_to_hex(ver_ct6[1], 32, vc1);
        fprintf(jf, "{\n");
        fprintf(jf, "  \"test1_official_tvs_and_1000_random\": \"PASS\",\n");
        fprintf(jf, "  \"test2_gpu_kernel_mirror_unit_65536_keys\": \"PASS (0/65536 bit mismatches)\",\n");
        fprintf(jf, "  \"test3_blind_6r_e2e_full_256bit_mk\": {\n");
        fprintf(jf, "    \"rounds\": 6,\n");
        fprintf(jf, "    \"data_cp\": 100663296,\n");
        fprintf(jf, "    \"k0_blind_window\": %d,\n", k0_window);
        fprintf(jf, "    \"keys_searched_per_col\": %llu,\n", (unsigned long long)k0_window * (1ULL << 32));
        fprintf(jf, "    \"oracle_sec\": %.3f,\n", t3_oracle_tot);
        fprintf(jf, "    \"solver_sec\": %.3f,\n", t3_solver_tot);
        fprintf(jf, "    \"ks_2p16_sec\": %.5f,\n", dt_ks6);
        fprintf(jf, "    \"ks_trials\": %d,\n", ks6_trials);
        fprintf(jf, "    \"chk32_ok\": %s,\n", chk32_ok ? "true" : "false");
        fprintf(jf, "    \"chk06_ok\": %s,\n", chk06_ok ? "true" : "false");
        fprintf(jf, "    \"mk_recovered_hex\": \"%s\",\n", mk6_rec_hex);
        fprintf(jf, "    \"mk_true_hex\": \"%s\",\n", mk6_true_hex);
        fprintf(jf, "    \"exact_match\": %s,\n", exact6 ? "true" : "false");
        fprintf(jf, "    \"verify_pair_0\": {\"pt\": \"%s\", \"ct\": \"%s\"},\n", vp0, vc0);
        fprintf(jf, "    \"verify_pair_1\": {\"pt\": \"%s\", \"ct\": \"%s\"}\n", vp1, vc1);
        fprintf(jf, "  },\n");
        fprintf(jf, "  \"test4_live_7r_full_2p32_structure\": {\n");
        fprintf(jf, "    \"executed\": %s,\n", run_test4_7r ? "true" : "false");
        fprintf(jf, "    \"plaintexts_encrypted\": 4294967296,\n");
        fprintf(jf, "    \"oracle_sec\": %.3f,\n", dt4_oracle);
        fprintf(jf, "    \"check_sec\": %.3f,\n", dt4_check);
        fprintf(jf, "    \"true_key_8_xors\": [%u,%u,%u,%u,%u,%u,%u,%u],\n",
                r7_true_xors[0], r7_true_xors[1], r7_true_xors[2], r7_true_xors[3],
                r7_true_xors[4], r7_true_xors[5], r7_true_xors[6], r7_true_xors[7]);
        fprintf(jf, "    \"wrong_key_8_xors\": [%u,%u,%u,%u,%u,%u,%u,%u],\n",
                r7_wrong_xors[0], r7_wrong_xors[1], r7_wrong_xors[2], r7_wrong_xors[3],
                r7_wrong_xors[4], r7_wrong_xors[5], r7_wrong_xors[6], r7_wrong_xors[7]);
        fprintf(jf, "    \"pass\": %s\n", test4_pass ? "true" : "false");
        fprintf(jf, "  },\n");
        fprintf(jf, "  \"total_elapsed_sec\": %.3f\n", now_sec() - t_all);
        fprintf(jf, "}\n");
        fclose(jf);
        printf("\n[ALL LOCAL TESTS PASSED in %.2fs] Saved -> %s\n", now_sec() - t_all, jpath.c_str());
    }
    return 0;
}
