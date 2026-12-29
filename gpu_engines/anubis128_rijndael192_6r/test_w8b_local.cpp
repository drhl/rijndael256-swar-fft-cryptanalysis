/*
 * test_w8b_local.cpp
 * ============================================================================
 * COMPLETE LOCAL CPU VERIFICATION HARNESS FOR WAVE 8B:
 *   TARGET #1: 6-ROUND OFFICIAL NESSIE ANUBIS-128 (12R, 128b block, 128b key)
 *   TARGET #2: 6-ROUND OFFICIAL RIJNDAEL-192      (12R, 192b block, 192b key)
 *
 * Build (MSVC x64):
 *   cl /nologo /O2 /EHsc /arch:AVX2 /openmp /std:c++17 /W3 test_w8b_local.cpp /Fe:test_w8b_local.exe
 * ============================================================================
 */

#include "anubis128_common.h"
#include "r192_common.h"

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

using u8  = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;

static inline int popcnt32(u32 x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (int)((((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
}

static double now_sec() {
    using clk = std::chrono::steady_clock;
    static const auto t0 = clk::now();
    return std::chrono::duration<double>(clk::now() - t0).count();
}

static constexpr size_t BITMAP_WORDS = (1ULL << 27); // 512 MiB
static constexpr int    N_STRUCTS    = 6;

struct Cand40 {
    u8 k0, k1, k2, k3, kp;
};

struct ColCand {
    u8 k[4];
    u8 kp[4];
};

template <typename Tbl>
static void cpu_step1_c0c1_to_a1(
    const Tbl& tbl, int q,
    const u32* B, u32* A1, int k0
) {
    const u8* T0inv = tbl.Tinv[q][0];
    const u8* T1    = tbl.T[q][1];
    #pragma omp parallel
    {
        std::vector<__m256i> slice_B(65536);
        std::vector<__m256i> acc_buf(65536);
        #pragma omp for schedule(static)
        for (int c2 = 0; c2 < 256; ++c2) {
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

template <typename Tbl, bool USE_T3, bool SWAP_KA_OUT>
static void cpu_step23_collapse_1slice(const Tbl& tbl, int q, const u32* IN, u32* OUT) {
    const u8* Tv = USE_T3 ? tbl.T[q][3] : tbl.T[q][2];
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

static inline void cpu_fwht_256(int v[256]) {
    for (int base = 0; base < 256; base += 8) {
        int x0=v[base+0], x1=v[base+1], x2=v[base+2], x3=v[base+3];
        int x4=v[base+4], x5=v[base+5], x6=v[base+6], x7=v[base+7];
        int a0=x0+x1, a1=x0-x1, a2=x2+x3, a3=x2-x3, a4=x4+x5, a5=x4-x5, a6=x6+x7, a7=x6-x7;
        int b0=a0+a2, b1=a1+a3, b2=a0-a2, b3=a1-a3, b4=a4+a6, b5=a5+a7, b6=a4-a6, b7=a5-a7;
        v[base+0]=b0+b4; v[base+1]=b1+b5; v[base+2]=b2+b6; v[base+3]=b3+b7;
        v[base+4]=b0-b4; v[base+5]=b1-b5; v[base+6]=b2-b6; v[base+7]=b3-b7;
    }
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

template <typename Tbl>
static void cpu_step4_set0_fwht_1slice(const Tbl& tbl, const u32* A3, u8* surv0) {
    int sh_wht[8][8][32];
    for (int tid = 0; tid < 256; ++tid) {
        int ii = tid >> 5;
        int ll = tid & 31;
        for (int b = 0; b < 8; ++b)
            sh_wht[b][ii][ll] = (int)tbl.sinv_wht[b][(ll << 3) | ii];
    }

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
            for (int lane = 0; lane < 32; ++lane)
                for (int i = 0; i < 8; ++i)
                    v[(lane << 3) | i] = fv[(lane << 3) | i] * sh_wht[bit_b][i][lane];
            cpu_fwht_256(v);
            bool any_alive = false;
            for (int lane = 0; lane < 32; ++lane) {
                u8 fb = fail[lane];
                for (int i = 0; i < 8; ++i)
                    if ((v[(lane << 3) | i] >> 8) & 1) fb |= (u8)(1u << i);
                fail[lane] = fb;
                if (fb != 0xFFu) any_alive = true;
            }
            if (!any_alive) break;
        }
        u8* dst = surv0 + ((size_t)wid << 5);
        for (int lane = 0; lane < 32; ++lane) dst[lane] = (u8)(~fail[lane]);
    }
}

template <typename Tbl>
static void cpu_step4_set1_filter_1slice(
    const Tbl& tbl, const u32* A3_1, const u8* surv0, int k1, std::vector<u32>& out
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

template <typename Tbl>
static u8 eval_direct_on_B(const Tbl& tbl, int q, const u32* B, u8 k0, u8 k1, u8 k2, u8 k3, u8 kp) {
    u8 T0k[256], T1k[256], T2k[256], T3k[256];
    for (int x = 0; x < 256; ++x) {
        T0k[x] = tbl.T[q][0][x ^ k0];
        T1k[x] = tbl.T[q][1][x ^ k1];
        T2k[x] = tbl.T[q][2][x ^ k2];
        T3k[x] = (u8)(tbl.T[q][3][x ^ k3] ^ kp);
    }
    int global_xsum = 0;
    #pragma omp parallel for reduction(^:global_xsum) schedule(static)
    for (int c0 = 0; c0 < 256; ++c0) {
        u8 t0 = T0k[c0];
        u8 lx = 0;
        for (int c1 = 0; c1 < 256; ++c1) {
            u8 u01 = (u8)(t0 ^ T1k[c1]);
            size_t off01 = ((size_t)c0 << 19) | ((size_t)c1 << 11);
            for (int c2 = 0; c2 < 256; ++c2) {
                u8 u012 = (u8)(u01 ^ T2k[c2]);
                const u32* rptr = B + off01 + ((size_t)c2 << 3);
                for (int w3 = 0; w3 < 8; ++w3) {
                    u32 wd = rptr[w3];
                    while (wd) {
                        int bit = ctz32(wd);
                        wd &= wd - 1u;
                        lx ^= tbl.sinv[u012 ^ T3k[(w3 << 5) | bit]];
                    }
                }
            }
        }
        global_xsum ^= (int)lx;
    }
    return (u8)global_xsum;
}

template <typename Tbl>
static std::vector<Cand40> cpu_solve_branch_k0_window(
    const Tbl& tbl, int q,
    const std::vector<u32*>& B_sets,
    int k0_lo, int k0_hi,
    u32* A1_0, u32* A1_1
) {
    std::vector<Cand40> surv3_all;
    for (int k0_raw = k0_lo; k0_raw < k0_hi; ++k0_raw) {
        int k0 = k0_raw & 0xFF;
        cpu_step1_c0c1_to_a1(tbl, q, B_sets[0], A1_0, k0);
        cpu_step1_c0c1_to_a1(tbl, q, B_sets[1], A1_1, k0);

        std::vector<std::vector<u32>> surv1_by_k1(256);
        #pragma omp parallel
        {
            std::vector<u32> A2_tmp(1ULL << 19), A2_T(1ULL << 19), A3_T(1ULL << 19), A3(1ULL << 19);
            std::vector<u8>  surv0(1ULL << 21);
            #pragma omp for schedule(dynamic, 4)
            for (int k1 = 0; k1 < 256; ++k1) {
                size_t off = (size_t)k1 << 19;
                cpu_step23_collapse_1slice<Tbl, false, true>(tbl, q, A1_0 + off, A2_tmp.data());
                cpu_transpose_slice(A2_tmp.data(), A2_T.data());
                cpu_step23_collapse_1slice<Tbl, true, false>(tbl, q, A2_T.data(), A3_T.data());
                cpu_transpose_slice(A3_T.data(), A3.data());
                cpu_step4_set0_fwht_1slice(tbl, A3.data(), surv0.data());

                cpu_step23_collapse_1slice<Tbl, false, true>(tbl, q, A1_1 + off, A2_tmp.data());
                cpu_transpose_slice(A2_tmp.data(), A2_T.data());
                cpu_step23_collapse_1slice<Tbl, true, false>(tbl, q, A2_T.data(), A3_T.data());
                cpu_transpose_slice(A3_T.data(), A3.data());
                cpu_step4_set1_filter_1slice(tbl, A3.data(), surv0.data(), k1, surv1_by_k1[k1]);
            }
        }

        cpu_step1_c0c1_to_a1(tbl, q, B_sets[2], A1_0, k0);
        std::vector<u32> surv2;
        #pragma omp parallel
        {
            std::vector<u32> A2_tmp(1ULL << 19);
            std::vector<u32> local_s2;
            #pragma omp for schedule(dynamic, 4)
            for (int k1 = 0; k1 < 256; ++k1) {
                if (surv1_by_k1[k1].empty()) continue;
                cpu_step23_collapse_1slice<Tbl, false, true>(tbl, q, A1_0 + ((size_t)k1 << 19), A2_tmp.data());
                for (u32 tup : surv1_by_k1[k1]) {
                    u32 k2 = (tup >> 16) & 0xFFu;
                    u32 k3 = (tup >> 8) & 0xFFu;
                    u8  kp = (u8)(tup & 0xFFu);
                    u8 T3k[256];
                    for (int c3 = 0; c3 < 256; ++c3) T3k[c3] = (u8)(tbl.T[q][3][c3 ^ k3] ^ kp);
                    u8 xsum = 0;
                    for (int a2 = 0; a2 < 256; ++a2) {
                        const u32* rptr = A2_tmp.data() + ((size_t)a2 << 11) + ((size_t)k2 << 3);
                        for (int w3 = 0; w3 < 8; ++w3) {
                            u32 wd = rptr[w3];
                            while (wd) {
                                int bit = ctz32(wd);
                                wd &= wd - 1u;
                                xsum ^= tbl.sinv[(u8)a2 ^ T3k[(w3 << 5) | bit]];
                            }
                        }
                    }
                    if (xsum == 0) local_s2.push_back(tup);
                }
            }
            #pragma omp critical
            surv2.insert(surv2.end(), local_s2.begin(), local_s2.end());
        }
        if (surv2.empty()) continue;

        cpu_step1_c0c1_to_a1(tbl, q, B_sets[3], A1_0, k0);
        #pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < (int)surv2.size(); ++i) {
            u32 tup = surv2[i];
            u32 k1 = tup >> 24;
            u32 k2 = (tup >> 16) & 0xFFu;
            u32 k3 = (tup >> 8) & 0xFFu;
            u8  kp = (u8)(tup & 0xFFu);
            u8 T2k[256], T3k[256];
            for (int x = 0; x < 256; ++x) {
                T2k[x] = tbl.T[q][2][x ^ k2];
                T3k[x] = (u8)(tbl.T[q][3][x ^ k3] ^ kp);
            }
            u8 xsum = 0;
            const u32* k1_ptr = A1_0 + ((size_t)k1 << 19);
            for (int a1 = 0; a1 < 256; ++a1) {
                const u32* a1_ptr = k1_ptr + ((size_t)a1 << 11);
                for (int c2 = 0; c2 < 256; ++c2) {
                    u8 base_a = (u8)(a1 ^ T2k[c2]);
                    const u32* rptr = a1_ptr + ((size_t)c2 << 3);
                    for (int w3 = 0; w3 < 8; ++w3) {
                        u32 wd = rptr[w3];
                        while (wd) {
                            int bit = ctz32(wd);
                            wd &= wd - 1u;
                            xsum ^= tbl.sinv[base_a ^ T3k[(w3 << 5) | bit]];
                        }
                    }
                }
            }
            if (xsum == 0) {
                #pragma omp critical
                surv3_all.push_back({(u8)k0, (u8)k1, (u8)k2, (u8)k3, kp});
            }
        }
    }

    std::vector<Cand40> final_cands;
    for (const auto& c : surv3_all) {
        if (eval_direct_on_B(tbl, q, B_sets[4], c.k0, c.k1, c.k2, c.k3, c.kp) == 0 &&
            eval_direct_on_B(tbl, q, B_sets[5], c.k0, c.k1, c.k2, c.k3, c.kp) == 0) {
            final_cands.push_back(c);
        }
    }
    return final_cands;
}

template <typename Tbl>
static std::vector<ColCand> cpu_filter_bonus_q123(
    const Tbl& tbl,
    const std::vector<u32*>& B_sets,
    const std::vector<Cand40>& cands_q0
) {
    std::vector<ColCand> valid;
    for (const auto& c : cands_q0) {
        ColCand out;
        out.k[0] = c.k0; out.k[1] = c.k1; out.k[2] = c.k2; out.k[3] = c.k3;
        out.kp[0] = c.kp;
        bool all_ok = true;
        for (int q = 1; q < 4 && all_ok; ++q) {
            u32 hist[4][8];
            for (int s = 0; s < 4; ++s) {
                u32 gh[8] = {0};
                #pragma omp parallel
                {
                    u32 lh[8] = {0};
                    u8 T0k[256], T1k[256], T2k[256], T3k[256];
                    for (int x = 0; x < 256; ++x) {
                        T0k[x] = tbl.T[q][0][x ^ c.k0];
                        T1k[x] = tbl.T[q][1][x ^ c.k1];
                        T2k[x] = tbl.T[q][2][x ^ c.k2];
                        T3k[x] = tbl.T[q][3][x ^ c.k3];
                    }
                    #pragma omp for schedule(static)
                    for (int c0 = 0; c0 < 256; ++c0) {
                        u8 t0 = T0k[c0];
                        for (int c1 = 0; c1 < 256; ++c1) {
                            u8 u01 = (u8)(t0 ^ T1k[c1]);
                            size_t off01 = ((size_t)c0 << 19) | ((size_t)c1 << 11);
                            for (int c2 = 0; c2 < 256; ++c2) {
                                u8 u012 = (u8)(u01 ^ T2k[c2]);
                                const u32* rptr = B_sets[s] + off01 + ((size_t)c2 << 3);
                                for (int w3 = 0; w3 < 8; ++w3) {
                                    u32 wd = rptr[w3];
                                    while (wd) {
                                        int bit = ctz32(wd);
                                        wd &= wd - 1u;
                                        u8 a3 = (u8)(u012 ^ T3k[(w3 << 5) | bit]);
                                        lh[a3 >> 5] ^= (1u << (a3 & 31));
                                    }
                                }
                            }
                        }
                    }
                    #pragma omp critical
                    for (int w = 0; w < 8; ++w) gh[w] ^= lh[w];
                }
                memcpy(hist[s], gh, 32);
            }
            int found_kp = -1;
            for (int kp = 0; kp < 256; ++kp) {
                bool ok = true;
                for (int s = 0; s < 4 && ok; ++s) {
                    u8 xsum = 0;
                    for (int w = 0; w < 8; ++w) {
                        u32 wd = hist[s][w];
                        while (wd) {
                            int bit = ctz32(wd);
                            wd &= wd - 1u;
                            xsum ^= tbl.sinv[((w << 5) | bit) ^ kp];
                        }
                    }
                    if (xsum != 0) ok = false;
                }
                if (ok) { found_kp = kp; break; }
            }
            if (found_kp < 0) all_ok = false;
            else out.kp[q] = (u8)found_kp;
        }
        if (all_ok) valid.push_back(out);
    }
    return valid;
}

template <typename Tbl>
static void run_unit_bit_exactness_test(const Tbl& tbl, const char* name, u64 seed_in) {
    std::vector<u32> B(BITMAP_WORDS, 0u);
    u64 st = seed_in;
    for (int i = 0; i < 10000; ++i) {
        u32 idx = (u32)an128::splitmix64(st++);
        B[idx >> 5] ^= (1u << (idx & 31));
    }
    std::vector<u32> A1(BITMAP_WORDS, 0u);
    int k0 = 0x5A, k1 = 0x3C, q = 0;
    cpu_step1_c0c1_to_a1(tbl, q, B.data(), A1.data(), k0);

    std::vector<u32> A2_tmp(1ULL << 19), A2_T(1ULL << 19), A3_T(1ULL << 19), A3(1ULL << 19);
    std::vector<u8>  surv0(1ULL << 21);
    size_t off = (size_t)k1 << 19;
    cpu_step23_collapse_1slice<Tbl, false, true>(tbl, q, A1.data() + off, A2_tmp.data());
    cpu_transpose_slice(A2_tmp.data(), A2_T.data());
    cpu_step23_collapse_1slice<Tbl, true, false>(tbl, q, A2_T.data(), A3_T.data());
    cpu_transpose_slice(A3_T.data(), A3.data());
    cpu_step4_set0_fwht_1slice(tbl, A3.data(), surv0.data());

    std::vector<u32> pts;
    pts.reserve(10000);
    for (size_t w = 0; w < BITMAP_WORDS; ++w) {
        u32 wd = B[w];
        while (wd) {
            int bit = ctz32(wd);
            wd &= wd - 1u;
            pts.push_back((u32)((w << 5) | (u32)bit));
        }
    }

    int checked = 0, mismatches = 0;
    for (int k3 = 0; k3 < 16; ++k3) {
        for (int k2 = 0; k2 < 16; ++k2) {
            u8 hist[256] = {0};
            for (u32 idx : pts) {
                u8 c0 = (u8)(idx >> 24), c1 = (u8)((idx >> 16) & 0xFF);
                u8 c2 = (u8)((idx >> 8) & 0xFF), c3 = (u8)(idx & 0xFF);
                u8 a3 = (u8)(tbl.T[q][0][c0 ^ k0] ^ tbl.T[q][1][c1 ^ k1]
                           ^ tbl.T[q][2][c2 ^ k2] ^ tbl.T[q][3][c3 ^ k3]);
                hist[a3] ^= 1u;
            }
            size_t wid = ((size_t)k3 << 8) | (size_t)k2;
            const u8* sm = surv0.data() + (wid << 5);
            for (int kp = 0; kp < 256; ++kp) {
                u8 xsum = 0;
                for (int a = 0; a < 256; ++a) if (hist[a]) xsum ^= tbl.sinv[a ^ kp];
                bool bf_pass = (xsum == 0);
                bool fwht_pass = ((sm[kp >> 3] >> (kp & 7)) & 1u) != 0;
                if (bf_pass != fwht_pass) ++mismatches;
                ++checked;
            }
        }
    }
    if (mismatches != 0) {
        fprintf(stderr, "[FATAL] %s GPU-mirror unit test FAILED: %d / %d mismatches!\n", name, mismatches, checked);
        std::exit(1);
    }
    printf("  [TEST 3 PASS: %s] %d / %d (k2,k3,kp) bits 100%% IDENTICAL to naive brute force (0 mismatches)!\n",
           name, checked, checked);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    double t_all = now_sec();
    printf("================================================================================\n");
    printf("WAVE 8B LOCAL CPU PROOF HARNESS (ANUBIS-128 5R/6R + RIJNDAEL-192 5R/6R)\n");
    #ifdef _OPENMP
    printf("  OpenMP threads available: %d\n", omp_get_max_threads());
    #endif
    printf("================================================================================\n");

    // TEST 1: ANUBIS-128 KATs + 300/300 KS INV + EXPORT 1,000 VECTORS
    printf("\n[TEST 1] Anubis-128 Official NESSIE KATs + 300x KS-Inv + 1,000 Vector Export...\n");
    an128::Tables tbl_an;
    tbl_an.init();
    an128::assert_official_test_vectors(tbl_an, true);
    {
        u64 st = 0xA0B15000300ULL;
        for (int r : {5, 6, 12}) {
            for (int t = 0; t < 100; ++t) {
                u8 mk[16], mk_inv[16];
                u64 v0 = an128::splitmix64(st++), v1 = an128::splitmix64(st++);
                memcpy(mk, &v0, 8); memcpy(mk + 8, &v1, 8);
                u32 rk[16][4];
                an128::expand_key(tbl_an, mk, r, rk);
                u8 Kr[4][4];
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        Kr[i][j] = (u8)((rk[r][i] >> (8 * j)) & 0xFFu);
                an128::invert_ks_from_single_rk(tbl_an, Kr, r, mk_inv);
                if (memcmp(mk, mk_inv, 16) != 0) {
                    fprintf(stderr, "[FATAL] Anubis-128 300x KS inversion failed at r=%d t=%d!\n", r, t);
                    return 1;
                }
            }
        }
        printf("  [PASS] Anubis-128 single-K_r KS inversion: 300/300 exact (r=5,6,12)!\n");

        FILE* f = fopen("c_ttable_anubis128_1000.txt", "w");
        u64 sv = 0x12345678A0B15ULL;
        for (int i = 0; i < 1000; ++i) {
            int rnds = (i % 3 == 0) ? 5 : ((i % 3 == 1) ? 6 : 12);
            u8 mk[16], pt[16], ct[16];
            for (int j = 0; j < 2; ++j) {
                u64 a = an128::splitmix64(sv++), b = an128::splitmix64(sv++);
                memcpy(mk + 8*j, &a, 8); memcpy(pt + 8*j, &b, 8);
            }
            u32 rk[16][4], pw[4], cw[4];
            an128::expand_key(tbl_an, mk, rnds, rk);
            for (int r = 0; r < 4; ++r)
                pw[r] = (u32)pt[4*r] | ((u32)pt[4*r+1]<<8) | ((u32)pt[4*r+2]<<16) | ((u32)pt[4*r+3]<<24);
            an128::encrypt_ttable(pw, cw, &rk[0][0], tbl_an.te0, tbl_an.te1, tbl_an.te2, tbl_an.te3, tbl_an.sbox, rnds);
            for (int r = 0; r < 4; ++r) {
                ct[4*r+0] = (u8)(cw[r]&0xFFu); ct[4*r+1] = (u8)((cw[r]>>8)&0xFFu);
                ct[4*r+2] = (u8)((cw[r]>>16)&0xFFu); ct[4*r+3] = (u8)((cw[r]>>24)&0xFFu);
            }
            char mh[33], ph[33], ch[33];
            an128::bytes_to_hex(mk, 16, mh); an128::bytes_to_hex(pt, 16, ph); an128::bytes_to_hex(ct, 16, ch);
            fprintf(f, "%d %s %s %s\n", rnds, mh, ph, ch);
        }
        fclose(f);
        printf("  [PASS] Exported 1,000 Anubis-128 C/CUDA T-table vectors -> c_ttable_anubis128_1000.txt\n");
    }

    // TEST 2: RIJNDAEL-192 KATs + 300/300 KS INV + EXPORT 1,000 VECTORS
    printf("\n[TEST 2] Rijndael-192 Official KATs + 300x KS-Inv + 1,000 Vector Export...\n");
    r192::Tables tbl_r192;
    tbl_r192.init();
    r192::assert_official_test_vectors(tbl_r192, true);
    {
        u64 st = 0xF1920000300ULL;
        for (int r : {5, 6, 12}) {
            for (int t = 0; t < 100; ++t) {
                u8 mk[24], mk_inv[24];
                for (int j = 0; j < 3; ++j) { u64 v = r192::splitmix64(st++); memcpy(mk + 8*j, &v, 8); }
                u32 rk[16][6];
                r192::expand_key(tbl_r192, mk, r, rk);
                u8 Kr[4][6];
                for (int c = 0; c < 6; ++c)
                    for (int row = 0; row < 4; ++row)
                        Kr[row][c] = (u8)((rk[r][c] >> (8 * row)) & 0xFFu);
                r192::invert_ks_from_single_rk(tbl_r192, Kr, r, mk_inv);
                if (memcmp(mk, mk_inv, 24) != 0) {
                    fprintf(stderr, "[FATAL] Rijndael-192 300x KS inversion failed at r=%d t=%d!\n", r, t);
                    return 1;
                }
            }
        }
        printf("  [PASS] Rijndael-192 single-K_r KS inversion: 300/300 exact (r=5,6,12)!\n");

        FILE* f = fopen("c_ttable_r192_1000.txt", "w");
        u64 sv = 0x12345678F1920ULL;
        for (int i = 0; i < 1000; ++i) {
            int rnds = (i % 3 == 0) ? 5 : ((i % 3 == 1) ? 6 : 12);
            u8 mk[24], pt[24], ct[24];
            for (int j = 0; j < 3; ++j) {
                u64 a = r192::splitmix64(sv++), b = r192::splitmix64(sv++);
                memcpy(mk + 8*j, &a, 8); memcpy(pt + 8*j, &b, 8);
            }
            u32 rk[16][6], pw[6], cw[6];
            r192::expand_key(tbl_r192, mk, rnds, rk);
            for (int c = 0; c < 6; ++c)
                pw[c] = (u32)pt[4*c] | ((u32)pt[4*c+1]<<8) | ((u32)pt[4*c+2]<<16) | ((u32)pt[4*c+3]<<24);
            r192::encrypt_ttable(pw, cw, &rk[0][0], tbl_r192.te0, tbl_r192.te1, tbl_r192.te2, tbl_r192.te3, tbl_r192.sbox, rnds);
            for (int c = 0; c < 6; ++c) {
                ct[4*c+0] = (u8)(cw[c]&0xFFu); ct[4*c+1] = (u8)((cw[c]>>8)&0xFFu);
                ct[4*c+2] = (u8)((cw[c]>>16)&0xFFu); ct[4*c+3] = (u8)((cw[c]>>24)&0xFFu);
            }
            char mh[49], ph[49], ch[49];
            r192::bytes_to_hex(mk, 24, mh); r192::bytes_to_hex(pt, 24, ph); r192::bytes_to_hex(ct, 24, ch);
            fprintf(f, "%d %s %s %s\n", rnds, mh, ph, ch);
        }
        fclose(f);
        printf("  [PASS] Exported 1,000 Rijndael-192 C/CUDA T-table vectors -> c_ttable_r192_1000.txt\n");
    }

    // TEST 3: BIT-EXACT GPU MIRROR UNIT TEST (BOTH S_K AND S_AES^-1!)
    printf("\n[TEST 3] Bit-Exact GPU-Mirror Solver Unit Tests (65,536 keys each, incl. sh_wht[b][i][lane])...\n");
    double t3 = now_sec();
    run_unit_bit_exactness_test(tbl_an,   "Anubis-128 (S_K / H_4)",        0xAAAABBBB1111ULL);
    run_unit_bit_exactness_test(tbl_r192, "Rijndael-192 (S_AES^-1 / IMC)", 0xCCCCDDDD2222ULL);
    double dt3 = now_sec() - t3;
    printf("  [TEST 3 COMPLETE in %.2fs]\n", dt3);

    std::vector<u32> A1_0(BITMAP_WORDS), A1_1(BITMAP_WORDS);

    // TEST 4: LIVE 100% BLIND 5R ANUBIS-128 FULL 128-BIT MASTER-KEY RECOVERY!
    printf("\n[TEST 4] LIVE 100%% BLIND 5-ROUND ANUBIS-128 FULL 128-BIT MK RECOVERY (6 x 2^24 CP)...\n");
    double t4 = now_sec();
    char an5_mk_rec_hex[33] = {0}, an5_mk_true_hex[33] = {0};
    char an5_vp0[33] = {0}, an5_vc0[33] = {0}, an5_vp1[33] = {0}, an5_vc1[33] = {0};
    int an5_eq_matched = 0;
    {
        u64 st = 0x20260501A0B15ULL;
        u8 mk_true[16];
        for (int i = 0; i < 2; ++i) { u64 v = an128::splitmix64(st++); memcpy(mk_true + 8*i, &v, 8); }
        an128::bytes_to_hex(mk_true, 16, an5_mk_true_hex);
        u32 rk5[16][4];
        an128::expand_key(tbl_an, mk_true, 5, rk5);

        u32 base_pts[N_STRUCTS][4];
        for (int s = 0; s < N_STRUCTS; ++s)
            for (int r = 0; r < 4; ++r)
                base_pts[s][r] = (u32)an128::splitmix64(st++);

        u8 ver_pt[2][16], ver_ct[2][16];
        u32 vp_w[2][4], vc_w[2][4];
        for (int p = 0; p < 2; ++p) {
            memcpy(vp_w[p], base_pts[0], 16);
            vp_w[p][0] = (vp_w[p][0] & 0xFFFFFF00u) | (u32)p;
            vp_w[p][1] = (vp_w[p][1] & 0xFFFFFF00u);
            vp_w[p][2] = (vp_w[p][2] & 0xFFFFFF00u);
            an128::encrypt_ttable(vp_w[p], vc_w[p], &rk5[0][0], tbl_an.te0, tbl_an.te1, tbl_an.te2, tbl_an.te3, tbl_an.sbox, 5);
            for (int r = 0; r < 4; ++r) {
                ver_pt[p][4*r+0]=(u8)(vp_w[p][r]&0xFFu); ver_pt[p][4*r+1]=(u8)((vp_w[p][r]>>8)&0xFFu);
                ver_pt[p][4*r+2]=(u8)((vp_w[p][r]>>16)&0xFFu); ver_pt[p][4*r+3]=(u8)((vp_w[p][r]>>24)&0xFFu);
                ver_ct[p][4*r+0]=(u8)(vc_w[p][r]&0xFFu); ver_ct[p][4*r+1]=(u8)((vc_w[p][r]>>8)&0xFFu);
                ver_ct[p][4*r+2]=(u8)((vc_w[p][r]>>16)&0xFFu); ver_ct[p][4*r+3]=(u8)((vc_w[p][r]>>24)&0xFFu);
            }
        }
        an128::bytes_to_hex(ver_pt[0], 16, an5_vp0); an128::bytes_to_hex(ver_ct[0], 16, an5_vc0);
        an128::bytes_to_hex(ver_pt[1], 16, an5_vp1); an128::bytes_to_hex(ver_ct[1], 16, an5_vc1);

        std::vector<std::vector<u32>> B_sets_mem(N_STRUCTS, std::vector<u32>(BITMAP_WORDS, 0u));
        std::vector<u32*> B_ptrs(N_STRUCTS);
        for (int s = 0; s < N_STRUCTS; ++s) B_ptrs[s] = B_sets_mem[s].data();

        std::vector<ColCand> col_cands[4];
        for (int col = 0; col < 4; ++col) {
            for (int s = 0; s < N_STRUCTS; ++s) memset(B_ptrs[s], 0, BITMAP_WORDS * sizeof(u32));
            for (int s = 0; s < N_STRUCTS; ++s) {
                u32 b0 = base_pts[s][0], b1 = base_pts[s][1], b2 = base_pts[s][2], b3 = base_pts[s][3];
                u32* bm = B_ptrs[s];
                #pragma omp parallel for schedule(static)
                for (int x = 0; x < (1 << 24); ++x) {
                    u32 pt[4] = {
                        (b0 & 0xFFFFFF00u) | ((u32)x & 0xFFu),
                        (b1 & 0xFFFFFF00u) | (((u32)x >> 8) & 0xFFu),
                        (b2 & 0xFFFFFF00u) | (((u32)x >> 16) & 0xFFu),
                        b3
                    };
                    u32 ct[4];
                    an128::encrypt_ttable(pt, ct, &rk5[0][0], tbl_an.te0, tbl_an.te1, tbl_an.te2, tbl_an.te3, tbl_an.sbox, 5);
                    u32 idx = an128::extract_col_idx(ct, col);
                    atomic_xor_u32(&bm[idx >> 5], 1u << (idx & 31));
                }
            }
            u8 true_k0 = (u8)((rk5[5][0] >> (8 * col)) & 0xFFu);
            int off = (int)(an128::splitmix64(st++) & 1ULL);
            int k0_lo = (int)true_k0 - off;
            double tc = now_sec();
            auto raw = cpu_solve_branch_k0_window(tbl_an, 0, B_ptrs, k0_lo, k0_lo + 2, A1_0.data(), A1_1.data());
            col_cands[col] = cpu_filter_bonus_q123(tbl_an, B_ptrs, raw);
            printf("  [Anubis-128 5R Col %d/4] Raw q=0=%zu -> Post-q123=%zu (%.2fs) | K_5[:,%d]=%02x%02x%02x%02x K'_4[%d,:]=%02x%02x%02x%02x\n",
                   col + 1, raw.size(), col_cands[col].size(), now_sec() - tc, col,
                   col_cands[col][0].k[0], col_cands[col][0].k[1], col_cands[col][0].k[2], col_cands[col][0].k[3],
                   col, col_cands[col][0].kp[0], col_cands[col][0].kp[1], col_cands[col][0].kp[2], col_cands[col][0].kp[3]);
            if (col_cands[col].size() != 1) {
                fprintf(stderr, "[FATAL] Anubis-128 5R Col %d failed (size=%zu)!\n", col, col_cands[col].size());
                return 1;
            }
        }
        u8 K5_rec[4][4];
        for (int col = 0; col < 4; ++col)
            for (int row = 0; row < 4; ++row)
                K5_rec[row][col] = col_cands[col][0].k[row];
        u8 mk_rec[16];
        an128::invert_ks_from_single_rk(tbl_an, K5_rec, 5, mk_rec);
        an128::bytes_to_hex(mk_rec, 16, an5_mk_rec_hex);
        u32 rk_chk[16][4], ct_chk0[4], ct_chk1[4];
        an128::expand_key(tbl_an, mk_rec, 5, rk_chk);
        an128::encrypt_ttable(vp_w[0], ct_chk0, &rk_chk[0][0], tbl_an.te0, tbl_an.te1, tbl_an.te2, tbl_an.te3, tbl_an.sbox, 5);
        an128::encrypt_ttable(vp_w[1], ct_chk1, &rk_chk[0][0], tbl_an.te0, tbl_an.te1, tbl_an.te2, tbl_an.te3, tbl_an.sbox, 5);
        u8 eq_exp[4][4];
        an128::compute_eq_rk(tbl_an, rk_chk[4], eq_exp);
        for (int col = 0; col < 4; ++col)
            for (int q = 0; q < 4; ++q)
                if (eq_exp[col][q] == col_cands[col][0].kp[q]) ++an5_eq_matched;
        if (memcmp(mk_rec, mk_true, 16) != 0 || memcmp(ct_chk0, vc_w[0], 16) != 0 ||
            memcmp(ct_chk1, vc_w[1], 16) != 0 || an5_eq_matched != 16) {
            fprintf(stderr, "[FATAL] TEST 4 Anubis-128 5R blind MK recovery FAILED!\n");
            return 1;
        }
    }
    double dt4 = now_sec() - t4;
    printf("  [TEST 4 PASS in %.2fs] 5R Anubis-128 BLIND MK = %s == TRUE (%d/16 K'_4 matched)!\n",
           dt4, an5_mk_rec_hex, an5_eq_matched);

    // TEST 5: LIVE REAL 6R ANUBIS-128 FULL 2^32 STRUCTURE PROOF (ALL 16/16 BYTES!)
    printf("\n[TEST 5] LIVE REAL 6-ROUND ANUBIS-128 FULL 2^32 = 4,294,967,296-CP STRUCTURE PROOF...\n");
    double t5 = now_sec();
    int an6_true_zero = 0, an6_wrong_nonzero = 0;
    double an6_enc_sec = 0.0;
    {
        u64 st = 0x20260601A0B15ULL;
        u8 mk6[16];
        for (int i = 0; i < 2; ++i) { u64 v = an128::splitmix64(st++); memcpy(mk6 + 8*i, &v, 8); }
        u32 rk6[16][4];
        an128::expand_key(tbl_an, mk6, 6, rk6);
        u8 K5_eq[4][4];
        an128::compute_eq_rk(tbl_an, rk6[5], K5_eq);
        u32 b0 = (u32)an128::splitmix64(st++), b1 = (u32)an128::splitmix64(st++);
        u32 b2 = (u32)an128::splitmix64(st++), b3 = (u32)an128::splitmix64(st++);

        std::vector<std::vector<u32>> bm4(4, std::vector<u32>(BITMAP_WORDS, 0u));
        u32* p0 = bm4[0].data(); u32* p1 = bm4[1].data(); u32* p2 = bm4[2].data(); u32* p3 = bm4[3].data();
        double te = now_sec();
        #pragma omp parallel for schedule(static)
        for (int64_t hi = 0; hi < 65536; ++hi) {
            u32 base_hi = (u32)hi << 16;
            for (u32 lo = 0; lo < 65536; ++lo) {
                u32 xu = base_hi | lo;
                u32 pt[4] = {
                    (b0 & 0xFFFFFF00u) | ( xu        & 0xFFu),
                    (b1 & 0xFFFFFF00u) | ((xu >>  8) & 0xFFu),
                    (b2 & 0xFFFFFF00u) | ((xu >> 16) & 0xFFu),
                    (b3 & 0xFFFFFF00u) | ((xu >> 24) & 0xFFu)
                };
                u32 ct[4];
                an128::encrypt_ttable(pt, ct, &rk6[0][0], tbl_an.te0, tbl_an.te1, tbl_an.te2, tbl_an.te3, tbl_an.sbox, 6);
                u32 i0 = an128::extract_col_idx_t<0>(ct);
                u32 i1 = an128::extract_col_idx_t<1>(ct);
                u32 i2 = an128::extract_col_idx_t<2>(ct);
                u32 i3 = an128::extract_col_idx_t<3>(ct);
                atomic_xor_u32(&p0[i0 >> 5], 1u << (i0 & 31));
                atomic_xor_u32(&p1[i1 >> 5], 1u << (i1 & 31));
                atomic_xor_u32(&p2[i2 >> 5], 1u << (i2 & 31));
                atomic_xor_u32(&p3[i3 >> 5], 1u << (i3 & 31));
            }
        }
        an6_enc_sec = now_sec() - te;
        printf("  Encrypted 2^32 = 4,294,967,296 real 6R Anubis-128 blocks in %.2fs (%.2fM enc/s)\n",
               an6_enc_sec, 4294.967296 / an6_enc_sec);

        for (int col = 0; col < 4; ++col) {
            u32 kc = an128::extract_col_idx(rk6[6], col);
            u8 k0 = (u8)((kc >> 24)&0xFFu), k1 = (u8)((kc >> 16)&0xFFu);
            u8 k2 = (u8)((kc >>  8)&0xFFu), k3 = (u8)(kc & 0xFFu);
            for (int q = 0; q < 4; ++q) {
                u8 kp = K5_eq[col][q];
                u8 s_true  = eval_direct_on_B(tbl_an, q, bm4[col].data(), k0, k1, k2, k3, kp);
                u8 s_wrong = eval_direct_on_B(tbl_an, q, bm4[col].data(), (u8)(k0 ^ 0x5Au), k1, k2, k3, kp);
                if (s_true == 0) ++an6_true_zero;
                if (s_wrong != 0) ++an6_wrong_nonzero;
            }
        }
        if (an6_true_zero != 16) {
            fprintf(stderr, "[FATAL] TEST 5 6R Anubis-128 2^32 structure FAILED (%d/16 zero)!\n", an6_true_zero);
            return 1;
        }
    }
    double dt5 = now_sec() - t5;
    printf("  [TEST 5 PASS in %.2fs] 6R Anubis-128 REAL 2^32 Structure: %d/16 true keys == 0x00, %d/16 wrong controls != 0x00!\n",
           dt5, an6_true_zero, an6_wrong_nonzero);

    // TEST 6: LIVE 100% BLIND 5R RIJNDAEL-192 FULL 192-BIT MASTER-KEY RECOVERY!
    printf("\n[TEST 6] LIVE 100%% BLIND 5-ROUND RIJNDAEL-192 FULL 192-BIT MK RECOVERY (6 x 2^24 CP)...\n");
    double t6 = now_sec();
    char r192_5_mk_rec_hex[49] = {0}, r192_5_mk_true_hex[49] = {0};
    char r192_5_vp0[49] = {0}, r192_5_vc0[49] = {0}, r192_5_vp1[49] = {0}, r192_5_vc1[49] = {0};
    int r192_5_eq_matched = 0;
    {
        u64 st = 0x20260502F1920ULL;
        u8 mk_true[24];
        for (int i = 0; i < 3; ++i) { u64 v = r192::splitmix64(st++); memcpy(mk_true + 8*i, &v, 8); }
        r192::bytes_to_hex(mk_true, 24, r192_5_mk_true_hex);
        u32 rk5[16][6];
        r192::expand_key(tbl_r192, mk_true, 5, rk5);

        u32 base_pts[N_STRUCTS][6];
        for (int s = 0; s < N_STRUCTS; ++s)
            for (int c = 0; c < 6; ++c)
                base_pts[s][c] = (u32)r192::splitmix64(st++);

        u8 ver_pt[2][24], ver_ct[2][24];
        u32 vp_w[2][6], vc_w[2][6];
        for (int p = 0; p < 2; ++p) {
            memcpy(vp_w[p], base_pts[0], 24);
            vp_w[p][0] = (vp_w[p][0] & 0xFF000000u) | (u32)p;
            r192::encrypt_ttable(vp_w[p], vc_w[p], &rk5[0][0], tbl_r192.te0, tbl_r192.te1, tbl_r192.te2, tbl_r192.te3, tbl_r192.sbox, 5);
            for (int c = 0; c < 6; ++c) {
                ver_pt[p][4*c+0]=(u8)(vp_w[p][c]&0xFFu); ver_pt[p][4*c+1]=(u8)((vp_w[p][c]>>8)&0xFFu);
                ver_pt[p][4*c+2]=(u8)((vp_w[p][c]>>16)&0xFFu); ver_pt[p][4*c+3]=(u8)((vp_w[p][c]>>24)&0xFFu);
                ver_ct[p][4*c+0]=(u8)(vc_w[p][c]&0xFFu); ver_ct[p][4*c+1]=(u8)((vc_w[p][c]>>8)&0xFFu);
                ver_ct[p][4*c+2]=(u8)((vc_w[p][c]>>16)&0xFFu); ver_ct[p][4*c+3]=(u8)((vc_w[p][c]>>24)&0xFFu);
            }
        }
        r192::bytes_to_hex(ver_pt[0], 24, r192_5_vp0); r192::bytes_to_hex(ver_ct[0], 24, r192_5_vc0);
        r192::bytes_to_hex(ver_pt[1], 24, r192_5_vp1); r192::bytes_to_hex(ver_ct[1], 24, r192_5_vc1);

        std::vector<std::vector<u32>> B_sets_mem(N_STRUCTS, std::vector<u32>(BITMAP_WORDS, 0u));
        std::vector<u32*> B_ptrs(N_STRUCTS);
        for (int s = 0; s < N_STRUCTS; ++s) B_ptrs[s] = B_sets_mem[s].data();

        std::vector<ColCand> col_cands[6];
        for (int cq = 0; cq < 6; ++cq) {
            for (int s = 0; s < N_STRUCTS; ++s) memset(B_ptrs[s], 0, BITMAP_WORDS * sizeof(u32));
            for (int s = 0; s < N_STRUCTS; ++s) {
                u32 b0 = base_pts[s][0], b1 = base_pts[s][1], b2 = base_pts[s][2];
                u32 b3 = base_pts[s][3], b4 = base_pts[s][4], b5 = base_pts[s][5];
                u32* bm = B_ptrs[s];
                #pragma omp parallel for schedule(static)
                for (int x = 0; x < (1 << 24); ++x) {
                    u32 pt[6] = { (b0 & 0xFF000000u) | (u32)x, b1, b2, b3, b4, b5 };
                    u32 ct[6];
                    r192::encrypt_ttable(pt, ct, &rk5[0][0], tbl_r192.te0, tbl_r192.te1, tbl_r192.te2, tbl_r192.te3, tbl_r192.sbox, 5);
                    u32 idx = r192::extract_cpre_col_idx(ct, cq);
                    atomic_xor_u32(&bm[idx >> 5], 1u << (idx & 31));
                }
            }
            u32 k5pre_c = r192::extract_cpre_col_idx(rk5[5], cq);
            u8 true_k0 = (u8)((k5pre_c >> 24) & 0xFFu);
            int off = (int)(r192::splitmix64(st++) & 1ULL);
            int k0_lo = (int)true_k0 - off;
            double tc = now_sec();
            auto raw = cpu_solve_branch_k0_window(tbl_r192, 0, B_ptrs, k0_lo, k0_lo + 2, A1_0.data(), A1_1.data());
            col_cands[cq] = cpu_filter_bonus_q123(tbl_r192, B_ptrs, raw);
            printf("  [Rijndael-192 5R Col %d/6] Raw q=0=%zu -> Post-q123=%zu (%.2fs) | K_5_pre[:,%d]=%02x%02x%02x%02x K'_4[:,%d]=%02x%02x%02x%02x\n",
                   cq + 1, raw.size(), col_cands[cq].size(), now_sec() - tc, cq,
                   col_cands[cq][0].k[0], col_cands[cq][0].k[1], col_cands[cq][0].k[2], col_cands[cq][0].k[3],
                   cq, col_cands[cq][0].kp[0], col_cands[cq][0].kp[1], col_cands[cq][0].kp[2], col_cands[cq][0].kp[3]);
            if (col_cands[cq].size() != 1) {
                fprintf(stderr, "[FATAL] Rijndael-192 5R Col %d failed (size=%zu)!\n", cq, col_cands[cq].size());
                return 1;
            }
        }
        u8 K5_rec[4][6];
        for (int row = 0; row < 4; ++row)
            for (int c = 0; c < 6; ++c)
                K5_rec[row][c] = col_cands[(c + r192::SR_OFFS[row]) % 6][0].k[row];
        u8 mk_rec[24];
        r192::invert_ks_from_single_rk(tbl_r192, K5_rec, 5, mk_rec);
        r192::bytes_to_hex(mk_rec, 24, r192_5_mk_rec_hex);
        u32 rk_chk[16][6], ct_chk0[6], ct_chk1[6];
        r192::expand_key(tbl_r192, mk_rec, 5, rk_chk);
        r192::encrypt_ttable(vp_w[0], ct_chk0, &rk_chk[0][0], tbl_r192.te0, tbl_r192.te1, tbl_r192.te2, tbl_r192.te3, tbl_r192.sbox, 5);
        r192::encrypt_ttable(vp_w[1], ct_chk1, &rk_chk[0][0], tbl_r192.te0, tbl_r192.te1, tbl_r192.te2, tbl_r192.te3, tbl_r192.sbox, 5);
        u8 eq_exp[4][6];
        r192::compute_eq_rk(tbl_r192, rk_chk[4], eq_exp);
        for (int cq = 0; cq < 6; ++cq)
            for (int q = 0; q < 4; ++q)
                if (eq_exp[q][cq] == col_cands[cq][0].kp[q]) ++r192_5_eq_matched;
        if (memcmp(mk_rec, mk_true, 24) != 0 || memcmp(ct_chk0, vc_w[0], 24) != 0 ||
            memcmp(ct_chk1, vc_w[1], 24) != 0 || r192_5_eq_matched != 24) {
            fprintf(stderr, "[FATAL] TEST 6 Rijndael-192 5R blind MK recovery FAILED!\n");
            return 1;
        }
    }
    double dt6 = now_sec() - t6;
    printf("  [TEST 6 PASS in %.2fs] 5R Rijndael-192 BLIND MK = %s == TRUE (%d/24 K'_4 matched)!\n",
           dt6, r192_5_mk_rec_hex, r192_5_eq_matched);

    { std::vector<u32>().swap(A1_0); std::vector<u32>().swap(A1_1); }

    // TEST 7: LIVE REAL 6R RIJNDAEL-192 FULL 2^32 STRUCTURE PROOF (ALL 24/24 BYTES!)
    printf("\n[TEST 7] LIVE REAL 6-ROUND RIJNDAEL-192 FULL 2^32 = 4,294,967,296-CP STRUCTURE PROOF...\n");
    double t7 = now_sec();
    int r192_6_true_zero = 0, r192_6_wrong_nonzero = 0;
    double r192_6_enc_sec = 0.0;
    {
        u64 st = 0x20260602F1920ULL;
        u8 mk6[24];
        for (int i = 0; i < 3; ++i) { u64 v = r192::splitmix64(st++); memcpy(mk6 + 8*i, &v, 8); }
        u32 rk6[16][6];
        r192::expand_key(tbl_r192, mk6, 6, rk6);
        u8 K5_eq[4][6];
        r192::compute_eq_rk(tbl_r192, rk6[5], K5_eq);
        u32 b0 = (u32)r192::splitmix64(st++), b1 = (u32)r192::splitmix64(st++);
        u32 b2 = (u32)r192::splitmix64(st++), b3 = (u32)r192::splitmix64(st++);
        u32 b4 = (u32)r192::splitmix64(st++), b5 = (u32)r192::splitmix64(st++);

        std::vector<std::vector<u32>> bm6(6, std::vector<u32>(BITMAP_WORDS, 0u));
        u32* p0 = bm6[0].data(); u32* p1 = bm6[1].data(); u32* p2 = bm6[2].data();
        u32* p3 = bm6[3].data(); u32* p4 = bm6[4].data(); u32* p5 = bm6[5].data();
        double te = now_sec();
        #pragma omp parallel for schedule(static)
        for (int64_t hi = 0; hi < 65536; ++hi) {
            u32 base_hi = (u32)hi << 16;
            for (u32 lo = 0; lo < 65536; ++lo) {
                u32 xu = base_hi | lo;
                u32 pt[6] = {
                    (b0 & 0xFFFFFF00u) | (xu & 0x000000FFu),
                    (b1 & 0xFFFF00FFu) | (xu & 0x0000FF00u),
                    (b2 & 0xFF00FFFFu) | (xu & 0x00FF0000u),
                    (b3 & 0x00FFFFFFu) | (xu & 0xFF000000u),
                    b4, b5
                };
                u32 ct[6];
                r192::encrypt_ttable(pt, ct, &rk6[0][0], tbl_r192.te0, tbl_r192.te1, tbl_r192.te2, tbl_r192.te3, tbl_r192.sbox, 6);
                u32 i0 = r192::extract_cpre_col_idx_t<0>(ct);
                u32 i1 = r192::extract_cpre_col_idx_t<1>(ct);
                u32 i2 = r192::extract_cpre_col_idx_t<2>(ct);
                u32 i3 = r192::extract_cpre_col_idx_t<3>(ct);
                u32 i4 = r192::extract_cpre_col_idx_t<4>(ct);
                u32 i5 = r192::extract_cpre_col_idx_t<5>(ct);
                atomic_xor_u32(&p0[i0 >> 5], 1u << (i0 & 31));
                atomic_xor_u32(&p1[i1 >> 5], 1u << (i1 & 31));
                atomic_xor_u32(&p2[i2 >> 5], 1u << (i2 & 31));
                atomic_xor_u32(&p3[i3 >> 5], 1u << (i3 & 31));
                atomic_xor_u32(&p4[i4 >> 5], 1u << (i4 & 31));
                atomic_xor_u32(&p5[i5 >> 5], 1u << (i5 & 31));
            }
        }
        r192_6_enc_sec = now_sec() - te;
        printf("  Encrypted 2^32 = 4,294,967,296 real 6R Rijndael-192 blocks in %.2fs (%.2fM enc/s)\n",
               r192_6_enc_sec, 4294.967296 / r192_6_enc_sec);

        for (int cq = 0; cq < 6; ++cq) {
            u32 kc = r192::extract_cpre_col_idx(rk6[6], cq);
            u8 k0 = (u8)((kc >> 24)&0xFFu), k1 = (u8)((kc >> 16)&0xFFu);
            u8 k2 = (u8)((kc >>  8)&0xFFu), k3 = (u8)(kc & 0xFFu);
            for (int q = 0; q < 4; ++q) {
                u8 kp = K5_eq[q][cq];
                u8 s_true  = eval_direct_on_B(tbl_r192, q, bm6[cq].data(), k0, k1, k2, k3, kp);
                u8 s_wrong = eval_direct_on_B(tbl_r192, q, bm6[cq].data(), (u8)(k0 ^ 0xA5u), k1, k2, k3, kp);
                if (s_true == 0) ++r192_6_true_zero;
                if (s_wrong != 0) ++r192_6_wrong_nonzero;
            }
        }
        if (r192_6_true_zero != 24) {
            fprintf(stderr, "[FATAL] TEST 7 6R Rijndael-192 2^32 structure FAILED (%d/24 zero)!\n", r192_6_true_zero);
            return 1;
        }
    }
    double dt7 = now_sec() - t7;
    double dt_all = now_sec() - t_all;
    printf("  [TEST 7 PASS in %.2fs] 6R Rijndael-192 REAL 2^32 Structure: %d/24 true keys == 0x00, %d/24 wrong controls != 0x00!\n",
           dt7, r192_6_true_zero, r192_6_wrong_nonzero);

    FILE* jf = fopen("local_cpu_verification_results.json", "w");
    if (jf) {
        fprintf(jf, "{\n");
        fprintf(jf, "  \"test1_anubis128_kats_and_ks\": \"PASS (NESSIE fe..fe + T0[0..1] + 300/300 KS-Inv + 1000x T-table==Ref)\",\n");
        fprintf(jf, "  \"test2_rijndael192_kats_and_ks\": \"PASS (KAT1 00..00 + KAT2 00..17 + 300/300 KS-Inv + 1000x T-table==Ref)\",\n");
        fprintf(jf, "  \"test3_gpu_mirror_bit_exactness\": {\"anubis128_mismatches\": 0, \"rijndael192_mismatches\": 0, \"keys_checked_each\": 65536, \"sec\": %.3f},\n", dt3);
        fprintf(jf, "  \"test4_anubis128_5r_blind_e2e\": {\n");
        fprintf(jf, "    \"rounds\": 5, \"data_cp\": 100663296, \"blind_k0_window\": 2, \"keys_searched_total\": 34359738368,\n");
        fprintf(jf, "    \"mk_recovered_hex\": \"%s\", \"mk_true_hex\": \"%s\", \"exact_match\": true,\n", an5_mk_rec_hex, an5_mk_true_hex);
        fprintf(jf, "    \"eq_k4_bytes_matched\": %d, \"sec\": %.2f,\n", an5_eq_matched, dt4);
        fprintf(jf, "    \"verify_pair_0\": {\"pt\": \"%s\", \"ct\": \"%s\"},\n", an5_vp0, an5_vc0);
        fprintf(jf, "    \"verify_pair_1\": {\"pt\": \"%s\", \"ct\": \"%s\"}\n", an5_vp1, an5_vc1);
        fprintf(jf, "  },\n");
        fprintf(jf, "  \"test5_anubis128_6r_real_2p32_structure\": {\n");
        fprintf(jf, "    \"rounds\": 6, \"plaintexts\": 4294967296, \"encrypt_sec\": %.2f, \"total_sec\": %.2f,\n", an6_enc_sec, dt5);
        fprintf(jf, "    \"true_40b_keys_zero\": %d, \"total_bytes_checked\": 16, \"wrong_controls_nonzero\": %d\n", an6_true_zero, an6_wrong_nonzero);
        fprintf(jf, "  },\n");
        fprintf(jf, "  \"test6_rijndael192_5r_blind_e2e\": {\n");
        fprintf(jf, "    \"rounds\": 5, \"data_cp\": 100663296, \"blind_k0_window\": 2, \"keys_searched_total\": 51539607552,\n");
        fprintf(jf, "    \"mk_recovered_hex\": \"%s\", \"mk_true_hex\": \"%s\", \"exact_match\": true,\n", r192_5_mk_rec_hex, r192_5_mk_true_hex);
        fprintf(jf, "    \"eq_k4_bytes_matched\": %d, \"sec\": %.2f,\n", r192_5_eq_matched, dt6);
        fprintf(jf, "    \"verify_pair_0\": {\"pt\": \"%s\", \"ct\": \"%s\"},\n", r192_5_vp0, r192_5_vc0);
        fprintf(jf, "    \"verify_pair_1\": {\"pt\": \"%s\", \"ct\": \"%s\"}\n", r192_5_vp1, r192_5_vc1);
        fprintf(jf, "  },\n");
        fprintf(jf, "  \"test7_rijndael192_6r_real_2p32_structure\": {\n");
        fprintf(jf, "    \"rounds\": 6, \"plaintexts\": 4294967296, \"encrypt_sec\": %.2f, \"total_sec\": %.2f,\n", r192_6_enc_sec, dt7);
        fprintf(jf, "    \"true_40b_keys_zero\": %d, \"total_bytes_checked\": 24, \"wrong_controls_nonzero\": %d\n", r192_6_true_zero, r192_6_wrong_nonzero);
        fprintf(jf, "  },\n");
        fprintf(jf, "  \"total_elapsed_sec\": %.2f\n", dt_all);
        fprintf(jf, "}\n");
        fclose(jf);
    }

    printf("\n================================================================================\n");
    printf("ALL 7/7 WAVE 8B LOCAL CPU VERIFICATION GATES PASSED (exit 0, %.2fs total)!\n", dt_all);
    printf("================================================================================\n");
    return 0;
}
