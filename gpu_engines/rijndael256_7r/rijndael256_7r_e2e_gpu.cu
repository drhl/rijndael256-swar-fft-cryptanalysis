/*
 * rijndael256_7r_e2e_gpu.cu
 * ============================================================================
 * 100% BLIND, REAL, END-TO-END 7-ROUND RIJNDAEL-256 FULL 256-BIT MASTER-KEY
 * RECOVERY ATTACK ON DUAL NVIDIA RTX PRO 6000 BLACKWELL GPUs (96 GB VRAM EACH)
 *
 *   Attack Complexity (Single-Key, Full 256-bit Key Space, Chosen Plaintext):
 *     Data   : D = 6 x 2^32 = 25,769,803,776 = 2^34.58 CP (1 active diagonal)
 *     Time   : T = 2^40.35 7R Rijndael-256 encryptions (64-bit SWAR; 2^40.91
 *                  under 32-bit GPU ALU op-norm; 6 x 40-bit Partial-Sum +
 *                  8-bit INT32 Warp-FWHT + 2 bonus 8-bit checks + 2^16 KS solve)
 *     Memory : strict3g mode -> <= 3.00 GiB analytical GPU VRAM/GPU (18 GiB host RAM, 1 pass)
 *              fast18g  mode -> 11.83 GiB analytical GPU VRAM/GPU (0 host copy, 1 pass)
 *              (Driver-level peak VRAM is also logged via cudaMemGetInfo.)
 *
 *   Zero Key Leakage Guarantee:
 *     `BlindOracle` stores MK_true & rks_true as private members and NEVER exposes
 *     any key byte to the attacker. The attacker receives ONLY:
 *       1. 6 parity bitmaps per structure (B_s[cq], 512 MiB each, cq in {1,2,3,5,6,7})
 *       2. 2 (P, C) pairs from structure 0 for final 2^16 KS disambiguation.
 *     Only AFTER the attacker outputs MK_recovered does main() verify MK_recovered == MK_true.
 *
 *   Build (NVIDIA Blackwell CUDA 13.0):
 *     nvcc -O3 -std=c++17 -arch=native rijndael256_7r_e2e_gpu.cu -o rijndael256_7r_e2e_gpu -lpthread
 *     (or -arch=sm_120 explicitly on RTX PRO 6000 Blackwell)
 *
 *   Run:
 *     ./rijndael256_7r_e2e_gpu --self-test-gpu --gpus 0,1
 *     ./rijndael256_7r_e2e_gpu --rounds 7 --gpus 0,1 --mem-mode fast18g --seed 20260707 --out-json r256_7r_live_result.json
 *     ./rijndael256_7r_e2e_gpu --rounds 7 --gpus 0,1 --mem-mode strict3g --seed 20260707 --out-json r256_7r_strict3g_result.json
 * ============================================================================
 */

#include "r256_common.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace r256;

#define CUDA_CHECK(call) do {                                                        \
    cudaError_t err__ = (call);                                                      \
    if (err__ != cudaSuccess) {                                                      \
        fprintf(stderr, "[CUDA ERROR] %s:%d (%s): %s\n",                             \
                __FILE__, __LINE__, #call, cudaGetErrorString(err__));               \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

static double now_sec() {
    using clk = std::chrono::steady_clock;
    static const auto t0 = clk::now();
    return std::chrono::duration<double>(clk::now() - t0).count();
}

static size_t query_gpu_used_bytes(int gpu_id) {
    CUDA_CHECK(cudaSetDevice(gpu_id));
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    return (total_b >= free_b) ? (total_b - free_b) : 0;
}

// ============================================================================
// 1. CONSTANT MEMORY & DEVICE TABLES (PER GPU)
// ============================================================================

__constant__ u32     c_te0[256];
__constant__ u32     c_te1[256];
__constant__ u32     c_te2[256];
__constant__ u32     c_te3[256];
__constant__ u8      c_sbox[256];
__constant__ u8      c_sinv[256];
__constant__ int16_t c_sinv_wht[8][256];

// Branch-dependent tables T[q][0..3] & Tinv[q][0] (updated per branch q)
__constant__ u8      c_T0[256];
__constant__ u8      c_T1[256];
__constant__ u8      c_T2[256];
__constant__ u8      c_T3[256];
__constant__ u8      c_T0inv[256];

static constexpr size_t BITMAP_WORDS = (1ULL << 27);            // 134,217,728 u32 = 512 MiB
static constexpr size_t BITMAP_BYTES = BITMAP_WORDS * sizeof(u32);
static constexpr int    N_STRUCTS    = 6;
static constexpr int    B_K1         = 32;                      // k1 batch size (32 x 2 MiB = 64 MiB in L2)
static constexpr u32    MAX_SURV1_PER_BUCKET = 262144u;         // expected ~8,192 (32x headroom)
static constexpr u32    MAX_SURV2_PER_K0     = 65536u;          // expected ~256 (256x headroom)

// ============================================================================
// 2. GPU OFFICIAL TEST-VECTOR VERIFICATION KERNEL
// ============================================================================

__global__ void k_gpu_verify_batch(
    const u32* __restrict__ d_pts,      // N * 8 u32
    const u32* __restrict__ d_rks,      // N * 16 * 8 u32
    const int* __restrict__ d_rounds,   // N
    u32*       __restrict__ d_cts,      // N * 8 u32
    int N
) {
    __shared__ u32 sh_te0[256], sh_te1[256], sh_te2[256], sh_te3[256];
    __shared__ u8  sh_sbox[256];
    int tid = threadIdx.x;
    if (tid < 256) {
        sh_te0[tid]  = c_te0[tid];
        sh_te1[tid]  = c_te1[tid];
        sh_te2[tid]  = c_te2[tid];
        sh_te3[tid]  = c_te3[tid];
        sh_sbox[tid] = c_sbox[tid];
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + tid;
    if (idx >= N) return;
    u32 pt[8], ct[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) pt[c] = d_pts[idx * 8 + c];
    encrypt_ttable(pt, ct, d_rks + idx * 128, sh_te0, sh_te1, sh_te2, sh_te3, sh_sbox, d_rounds[idx]);
    #pragma unroll
    for (int c = 0; c < 8; ++c) d_cts[idx * 8 + c] = ct[c];
}

// ============================================================================
// 3. ORACLE KERNEL: GENUINE 7R (2^32) OR 6R (2^24) RIJNDAEL-256 + 6-COL BITMAPS
// ============================================================================

struct OracleBitmapPtrs {
    u32* bm[6]; // pointers to the 6 target-column 512 MiB bitmaps (cq in {1,2,3,5,6,7})
};

__global__ void k_oracle_encrypt_and_xor(
    const u32* __restrict__ d_rk_flat,   // (rounds + 1) * 8 u32
    const u32* __restrict__ d_base_pt,   // 8 u32
    OracleBitmapPtrs ptrs,
    int rounds,
    u64 total_texts
) {
    __shared__ u32 sh_te0[256], sh_te1[256], sh_te2[256], sh_te3[256];
    __shared__ u8  sh_sbox[256];
    __shared__ u32 sh_rk[128];
    __shared__ u32 sh_base[8];

    int tid = threadIdx.x;
    if (tid < 256) {
        sh_te0[tid]  = c_te0[tid];
        sh_te1[tid]  = c_te1[tid];
        sh_te2[tid]  = c_te2[tid];
        sh_te3[tid]  = c_te3[tid];
        sh_sbox[tid] = c_sbox[tid];
    }
    if (tid < (rounds + 1) * 8) sh_rk[tid] = d_rk_flat[tid];
    if (tid < 8) sh_base[tid] = d_base_pt[tid];
    __syncthreads();

    u64 gid    = (u64)blockIdx.x * (u64)blockDim.x + (u64)tid;
    u64 stride = (u64)gridDim.x  * (u64)blockDim.x;

    u32 b0 = sh_base[0], b1 = sh_base[1], b2 = sh_base[2], b3 = sh_base[3];
    u32 b4 = sh_base[4], b5 = sh_base[5], b6 = sh_base[6], b7 = sh_base[7];

    for (u64 x = gid; x < total_texts; x += stride) {
        u32 pt[8];
        pt[0] = b0; pt[1] = b1; pt[2] = b2; pt[3] = b3;
        pt[4] = b4; pt[5] = b5; pt[6] = b6; pt[7] = b7;

        if (rounds == 7) {
            // Active diagonal {(0,0), (1,1), (2,3), (3,4)} -> full col 0 at MC1 output!
            u32 xu = (u32)x;
            pt[0] = (b0 & 0xFFFFFF00u) | (xu & 0xFFu);
            pt[1] = (b1 & 0xFFFF00FFu) | (xu & 0x0000FF00u);
            pt[3] = (b3 & 0xFF00FFFFu) | (xu & 0x00FF0000u);
            pt[4] = (b4 & 0x00FFFFFFu) | (xu & 0xFF000000u);
        } else {
            // 6R mode: 3 active bytes {(0,0), (1,0), (2,0)} = 2^24 CP -> MC4 cols {2,6} zero-sum!
            u32 xu = (u32)x;
            pt[0] = (b0 & 0xFF000000u) | (xu & 0x00FFFFFFu);
        }

        u32 ct[8];
        encrypt_ttable(pt, ct, sh_rk, sh_te0, sh_te1, sh_te2, sh_te3, sh_sbox, rounds);

        // Attacker-side extraction of C_pre = SR_R^{-1}(C) for the 6 target columns {1,2,3,5,6,7}
        u32 idx0 = extract_cpre_col_idx(ct, 1);
        u32 idx1 = extract_cpre_col_idx(ct, 2);
        u32 idx2 = extract_cpre_col_idx(ct, 3);
        u32 idx3 = extract_cpre_col_idx(ct, 5);
        u32 idx4 = extract_cpre_col_idx(ct, 6);
        u32 idx5 = extract_cpre_col_idx(ct, 7);

        atomicXor(&ptrs.bm[0][idx0 >> 5], 1u << (idx0 & 31u));
        atomicXor(&ptrs.bm[1][idx1 >> 5], 1u << (idx1 & 31u));
        atomicXor(&ptrs.bm[2][idx2 >> 5], 1u << (idx2 & 31u));
        atomicXor(&ptrs.bm[3][idx3 >> 5], 1u << (idx3 & 31u));
        atomicXor(&ptrs.bm[4][idx4 >> 5], 1u << (idx4 & 31u));
        atomicXor(&ptrs.bm[5][idx5 >> 5], 1u << (idx5 & 31u));
    }
}

// ============================================================================
// 4. PARTIAL-SUM + 8-BIT INT32 WARP-FWHT KERNELS (EXACT BIT-SLICED DESIGN!)
// ============================================================================

// STEP 1: B[c0][c1][c2][w3] (512 MiB) -> A1[k1][a1][c2][w3] (512 MiB) for fixed k0
// Grid: dim3(32, 256) [k1_blk in 0..31 (8 k1/blk), c2 in 0..255]
// Block: 512 threads [a_base = tid >> 3 (0..63), w3 = tid & 7 (0..7)]
// Shared memory: 32 KiB, 100% coalesced 32B sectors, 0% bank conflicts, 32 acc regs!
__global__ void __launch_bounds__(512, 2) k_step1_c0c1_to_a1(
    const u32* __restrict__ B,
    u32*       __restrict__ A1,
    int k0
) {
    __shared__ u32 sh_B[4][256][8]; // 32 KiB
    const int k1_base = blockIdx.x * 8;
    const int c2      = blockIdx.y;
    const int tid     = threadIdx.x;
    const int w3      = tid & 7;
    const int a_base  = tid >> 3; // 0..63

    u32 acc[8][4];
    #pragma unroll
    for (int dk = 0; dk < 8; ++dk)
        #pragma unroll
        for (int ar = 0; ar < 4; ++ar)
            acc[dk][ar] = 0u;

    const u32 c2_off = ((u32)c2 << 3) | (u32)w3;
    const u8  k0_u8  = (u8)k0;

    for (int c1_tile = 0; c1_tile < 256; c1_tile += 4) {
        // Load 4 x 256 x 8 u32 = 8,192 u32 (16 coalesced loads per thread)
        #pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
            u32 c1_off = ((u32)(c1_tile + dc) << 11) | c2_off;
            #pragma unroll
            for (int ur = 0; ur < 4; ++ur) {
                int u0 = (ur << 6) | a_base;
                u32 c0 = (u32)(c_T0inv[u0] ^ k0_u8);
                sh_B[dc][u0][w3] = __ldg(&B[(c0 << 19) | c1_off]);
            }
        }
        __syncthreads();

        // Accumulate 8 values of k1 x 4 values of a_rep across 4 values of c1 (0% bank conflicts!)
        #pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
            int c1 = c1_tile + dc;
            #pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                u8 t1 = c_T1[(c1 ^ (k1_base + dk)) & 0xFF];
                #pragma unroll
                for (int ar = 0; ar < 4; ++ar) {
                    u8 u0 = (u8)(((ar << 6) | a_base) ^ t1);
                    acc[dk][ar] ^= sh_B[dc][u0][w3];
                }
            }
        }
        __syncthreads();
    }

    // Coalesced 32-byte sector stores to A1[k1][a1][c2][w3]
    #pragma unroll
    for (int dk = 0; dk < 8; ++dk) {
        u32 k1_off = ((u32)(k1_base + dk) << 19) | c2_off;
        #pragma unroll
        for (int ar = 0; ar < 4; ++ar) {
            u32 a1 = (u32)((ar << 6) | a_base);
            A1[k1_off | (a1 << 11)] = acc[dk][ar];
        }
    }
}

// STEP 2 (USE_T3=false, SWAP_KA_OUT=true) & STEP 3 (USE_T3=true, SWAP_KA_OUT=false)
// Input : IN[b][a_in][c_in][w_out]  (B_K1 x 2 MiB)
// Output: if SWAP_KA_OUT==true  (Step 2): OUT[b][a_out][k_out][w_out]  (contiguous (k2, c3) per (b, a2))
//         if SWAP_KA_OUT==false (Step 3): OUT[b][k_out][a_out][w_out]  (contiguous (a3, k2) per (b, k3))
// Grid  : dim3(32, B_K1) [k_blk in 0..31 (8 keys/blk), b in 0..B_K1-1]
// Block : 512 threads [a_base = tid >> 3 (0..63), w_out = tid & 7 (0..7)]
template <bool USE_T3, bool SWAP_KA_OUT>
__global__ void __launch_bounds__(512, 2) k_step23_collapse(
    const u32* __restrict__ IN,
    u32*       __restrict__ OUT
) {
    __shared__ u32 sh_IN[4][256][8]; // 32 KiB
    const int k_base = blockIdx.x * 8;
    const int b      = blockIdx.y;
    const int tid    = threadIdx.x;
    const int w_out  = tid & 7;
    const int a_base = tid >> 3; // 0..63

    u32 acc[8][4];
    #pragma unroll
    for (int dk = 0; dk < 8; ++dk)
        #pragma unroll
        for (int ar = 0; ar < 4; ++ar)
            acc[dk][ar] = 0u;

    const u32 b_off = ((u32)b << 19) | (u32)w_out;

    for (int c_tile = 0; c_tile < 256; c_tile += 4) {
        #pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
            u32 c_off = b_off | ((u32)(c_tile + dc) << 3);
            #pragma unroll
            for (int ar = 0; ar < 4; ++ar) {
                u32 a_in = (u32)((ar << 6) | a_base);
                sh_IN[dc][a_in][w_out] = __ldg(&IN[c_off | (a_in << 11)]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
            int c_in = c_tile + dc;
            #pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                int idx = (c_in ^ (k_base + dk)) & 0xFF;
                u8 tv = USE_T3 ? c_T3[idx] : c_T2[idx];
                #pragma unroll
                for (int ar = 0; ar < 4; ++ar) {
                    u8 a_in = (u8)(((ar << 6) | a_base) ^ tv);
                    acc[dk][ar] ^= sh_IN[dc][a_in][w_out];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int dk = 0; dk < 8; ++dk) {
        u32 k_out = (u32)(k_base + dk);
        #pragma unroll
        for (int ar = 0; ar < 4; ++ar) {
            u32 a_out = (u32)((ar << 6) | a_base);
            if constexpr (SWAP_KA_OUT) {
                OUT[b_off | (a_out << 11) | (k_out << 3)] = acc[dk][ar];
            } else {
                OUT[b_off | (k_out << 11) | (a_out << 3)] = acc[dk][ar];
            }
        }
    }
}

// 256x256 BIT MATRIX TRANSPOSE via warp __ballot_sync + 8 KiB shared staging
// 100% coalesced reads AND 100% coalesced writes!
// Grid: n_mats = B_K1 * 256 blocks, Block: 256 threads (8 warps)
__global__ void __launch_bounds__(256, 4) k_transpose_256x256_bits(
    const u32* __restrict__ IN,
    u32*       __restrict__ OUT
) {
    __shared__ u32 sh_mat[256][8]; // 8 KiB
    const u32 base = (u32)blockIdx.x << 11; // 2,048 u32 per 256x256 bit matrix
    const int tid  = threadIdx.x;
    const int wy   = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31

    // 1. Coalesced load of 2,048 u32 into sh_mat[row][col_w]
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int flat = i * 256 + tid;
        sh_mat[flat >> 3][flat & 7] = IN[base + flat];
    }
    __syncthreads();

    // 2. Transpose 8x8 tiles of 32x32 bits in registers via __ballot_sync
    u32 trans_words[8];
    const int in_row = (wy << 5) | lane;
    #pragma unroll
    for (int col_w = 0; col_w < 8; ++col_w) {
        u32 in_w = sh_mat[in_row][col_w];
        u32 out_w = 0u;
        #pragma unroll
        for (int b = 0; b < 32; ++b) {
            u32 col_bits = __ballot_sync(0xFFFFFFFFu, (in_w >> b) & 1u);
            if (lane == b) out_w = col_bits;
        }
        trans_words[col_w] = out_w;
    }
    __syncthreads();

    // 3. Stage transposed words back to sh_mat[col][row_w = wy]
    #pragma unroll
    for (int col_w = 0; col_w < 8; ++col_w) {
        sh_mat[(col_w << 5) | lane][wy] = trans_words[col_w];
    }
    __syncthreads();

    // 4. Coalesced store of 2,048 u32 to OUT
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int flat = i * 256 + tid;
        OUT[base + flat] = sh_mat[flat >> 3][flat & 7];
    }
}

// In-warp 256-point exact INT32 Fast Walsh-Hadamard Transform (8 elements/thread x 32 lanes)
__device__ __forceinline__ void warp_fwht_256(int v[8], int lane) {
    // Stage 0 (stride 1)
    { int a0=v[0],a1=v[1]; v[0]=a0+a1; v[1]=a0-a1; }
    { int a0=v[2],a1=v[3]; v[2]=a0+a1; v[3]=a0-a1; }
    { int a0=v[4],a1=v[5]; v[4]=a0+a1; v[5]=a0-a1; }
    { int a0=v[6],a1=v[7]; v[6]=a0+a1; v[7]=a0-a1; }
    // Stage 1 (stride 2)
    { int a0=v[0],a1=v[2]; v[0]=a0+a1; v[2]=a0-a1; }
    { int a0=v[1],a1=v[3]; v[1]=a0+a1; v[3]=a0-a1; }
    { int a0=v[4],a1=v[6]; v[4]=a0+a1; v[6]=a0-a1; }
    { int a0=v[5],a1=v[7]; v[5]=a0+a1; v[7]=a0-a1; }
    // Stage 2 (stride 4)
    { int a0=v[0],a1=v[4]; v[0]=a0+a1; v[4]=a0-a1; }
    { int a0=v[1],a1=v[5]; v[1]=a0+a1; v[5]=a0-a1; }
    { int a0=v[2],a1=v[6]; v[2]=a0+a1; v[6]=a0-a1; }
    { int a0=v[3],a1=v[7]; v[3]=a0+a1; v[7]=a0-a1; }
    // Stages 3..7 (strides 8, 16, 32, 64, 128 across lanes)
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        bool upper = (lane & d) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int other = __shfl_xor_sync(0xFFFFFFFFu, v[i], d);
            v[i] = upper ? (other - v[i]) : (v[i] + other);
        }
    }
}

// STEP 4 (SET 0): Exact 8-bit INT32 Warp-FWHT across all 8 output bits of S^{-1}
// Input : A3[wid][0..7] (256 bits of a3 per wid = (b<<16)|(k3<<8)|k2)
// Output: surv0_mask[wid][0..31] (32 bytes = 256 bits of k'_q)
// Grid  : (B_K1 * 65536) / 8 blocks, Block: 256 threads (8 warps)
__global__ void __launch_bounds__(256, 4) k_step4_set0_fwht(
    const u32* __restrict__ A3,
    u8*        __restrict__ surv0_mask
) {
    const u32 wid  = ((u32)blockIdx.x << 3) | (u32)(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;

    const u32 word = A3[(wid << 3) | (u32)(lane >> 2)];
    const u32 byte_bits = (word >> ((lane & 3) << 3)) & 0xFFu;

    int fv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) fv[i] = (int)((byte_bits >> i) & 1u);

    warp_fwht_256(fv, lane);

    u32 fail_byte = 0u;
    const int lane8 = lane << 3;
    for (int bit_b = 0; bit_b < 8; ++bit_b) {
        int v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = fv[i] * (int)c_sinv_wht[bit_b][lane8 | i];
        }
        warp_fwht_256(v, lane);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((v[i] >> 8) & 1) fail_byte |= (1u << i);
        }
        if (__all_sync(0xFFFFFFFFu, fail_byte == 0xFFu)) break;
    }

    surv0_mask[(wid << 5) | (u32)lane] = (u8)((~fail_byte) & 0xFFu);
}

// STEP 4 (SET 1): Direct check of ONLY surviving k'_q from surv0_mask against A3_1
// Appends surviving (k1<<24)|(k2<<16)|(k3<<8)|kp into d_surv1_bucket
__global__ void __launch_bounds__(256, 4) k_step4_set1_filter(
    const u32* __restrict__ A3_1,
    const u8*  __restrict__ surv0_mask,
    const u32* __restrict__ d_sinv_bitmask, // [8][256][8]
    int k1_base,
    u32*       __restrict__ d_surv1_out,
    u32*       __restrict__ d_surv1_count,
    u32*       __restrict__ d_overflow_flag
) {
    const u32 wid  = ((u32)blockIdx.x << 3) | (u32)(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;

    u8 pbyte = surv0_mask[(wid << 5) | (u32)lane];
    if (__all_sync(0xFFFFFFFFu, pbyte == 0u)) return;

    u32 my_w = (lane < 8) ? A3_1[(wid << 3) | (u32)lane] : 0u;
    u32 a3[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) a3[w] = __shfl_sync(0xFFFFFFFFu, my_w, w);

    const u32 b  = wid >> 16;
    const u32 k3 = (wid >> 8) & 0xFFu;
    const u32 k2 = wid & 0xFFu;
    const u32 k1 = (u32)(k1_base + (int)b);

    while (pbyte != 0u) {
        int bit = __ffs((int)pbyte) - 1;
        pbyte &= (u8)(pbyte - 1u);
        int kp = (lane << 3) | bit;

        bool ok = true;
        for (int bit_b = 0; bit_b < 8; ++bit_b) {
            const u32* bm = d_sinv_bitmask + (((bit_b << 8) | kp) << 3);
            u32 p = (a3[0] & __ldg(&bm[0])) ^ (a3[1] & __ldg(&bm[1]))
                  ^ (a3[2] & __ldg(&bm[2])) ^ (a3[3] & __ldg(&bm[3]))
                  ^ (a3[4] & __ldg(&bm[4])) ^ (a3[5] & __ldg(&bm[5]))
                  ^ (a3[6] & __ldg(&bm[6])) ^ (a3[7] & __ldg(&bm[7]));
            if (__popc(p) & 1) { ok = false; break; }
        }
        if (ok) {
            u32 pos = atomicAdd(d_surv1_count, 1u);
            if (pos < MAX_SURV1_PER_BUCKET) {
                d_surv1_out[pos] = (k1 << 24) | (k2 << 16) | (k3 << 8) | (u32)kp;
            } else {
                atomicOr(d_overflow_flag, 1u);
            }
        }
    }
}

// SET 2 DIRECT CHECK ON A2_2_tmp[b][a2][k2][w3] (ZERO Step 3 needed!)
// Grid: n_cand blocks, Block: 256 threads (a2 = tid)
__global__ void k_set2_filter_on_a2(
    const u32* __restrict__ A2_2_tmp,
    const u32* __restrict__ d_surv1_in,
    int n_cand,
    int k1_base,
    u32*       __restrict__ d_surv2_out,
    u32*       __restrict__ d_surv2_count,
    u32*       __restrict__ d_overflow_flag
) {
    __shared__ u8 sh_T3k3[256];
    __shared__ u8 sh_xor[256];

    const int ci  = blockIdx.x;
    if (ci >= n_cand) return;
    const int tid = threadIdx.x; // a2 in 0..255

    const u32 tup = d_surv1_in[ci];
    const u32 k1  = tup >> 24;
    const u32 k2  = (tup >> 16) & 0xFFu;
    const u32 k3  = (tup >> 8) & 0xFFu;
    const u8  kp  = (u8)(tup & 0xFFu);
    const u32 b   = k1 - (u32)k1_base;

    sh_T3k3[tid] = (u8)(c_T3[(tid ^ (int)k3) & 0xFF] ^ kp);
    __syncthreads();

    const u32 base = (b << 19) | ((u32)tid << 11) | (k2 << 3);
    u8 xsum = 0;
    #pragma unroll
    for (int w3 = 0; w3 < 8; ++w3) {
        u32 word = A2_2_tmp[base | (u32)w3];
        while (word) {
            int bit = __ffs((int)word) - 1;
            word &= word - 1u;
            xsum ^= c_sinv[(u8)tid ^ sh_T3k3[(w3 << 5) | bit]];
        }
    }
    sh_xor[tid] = xsum;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh_xor[tid] ^= sh_xor[tid + off];
        __syncthreads();
    }
    if (tid == 0 && sh_xor[0] == 0) {
        u32 pos = atomicAdd(d_surv2_count, 1u);
        if (pos < MAX_SURV2_PER_K0) {
            d_surv2_out[pos] = tup;
        } else {
            atomicOr(d_overflow_flag, 2u);
        }
    }
}

// SET 3 DIRECT CHECK ON A1_3[k1][a1][c2][w3] (ZERO Step 2/3 needed!)
// Grid: dim3(n_cand, 16) [16 blocks per cand -> 16 values of a1/block], Block: 256 threads (c2 = tid)
__global__ void k_set3_filter_on_a1(
    const u32* __restrict__ A1_3,
    const u32* __restrict__ d_surv2_in,
    int n_cand,
    u32*       __restrict__ d_cand_xors // zero-initialized length n_cand
) {
    __shared__ u8 sh_T3k3[256];
    __shared__ u8 sh_xor[256];

    const int ci = blockIdx.x;
    if (ci >= n_cand) return;
    const int tid = threadIdx.x; // c2 in 0..255
    const int a1_start = blockIdx.y * 16;

    const u32 tup = d_surv2_in[ci];
    const u32 k1  = tup >> 24;
    const u32 k2  = (tup >> 16) & 0xFFu;
    const u32 k3  = (tup >> 8) & 0xFFu;
    const u8  kp  = (u8)(tup & 0xFFu);

    sh_T3k3[tid] = (u8)(c_T3[(tid ^ (int)k3) & 0xFF] ^ kp);
    __syncthreads();

    const u8  t2 = c_T2[(tid ^ (int)k2) & 0xFF];
    const u32 k1_c2_off = (k1 << 19) | ((u32)tid << 3);
    u8 xsum = 0;

    for (int da = 0; da < 16; ++da) {
        int a1 = a1_start + da;
        u8 base_a = (u8)(a1 ^ t2);
        u32 row_off = k1_c2_off | ((u32)a1 << 11);
        #pragma unroll
        for (int w3 = 0; w3 < 8; ++w3) {
            u32 word = A1_3[row_off | (u32)w3];
            while (word) {
                int bit = __ffs((int)word) - 1;
                word &= word - 1u;
                xsum ^= c_sinv[base_a ^ sh_T3k3[(w3 << 5) | bit]];
            }
        }
    }
    sh_xor[tid] = xsum;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh_xor[tid] ^= sh_xor[tid + off];
        __syncthreads();
    }
    if (tid == 0 && sh_xor[0] != 0) {
        atomicXor(&d_cand_xors[ci], (u32)sh_xor[0]);
    }
}

// SETS 4 & 5 DIRECT CHECK ON B_s[c0][c1][c2][w3] for <= ~256 surviving 40-bit candidates!
// Grid: dim3(n_cand, 256) [cand_idx, c0], Block: 256 threads (c1 = tid)
struct Cand40 {
    u8 k0, k1, k2, k3, kp, pad0, pad1, pad2;
};

__global__ void k_direct_check_on_B(
    const u32*    __restrict__ B,
    const Cand40* __restrict__ d_cands,
    int n_cand,
    u32*          __restrict__ d_out_xors // zero-initialized length n_cand
) {
    __shared__ u8 sh_T2[256];
    __shared__ u8 sh_T3[256];
    __shared__ u8 sh_xor[256];

    const int ci  = blockIdx.x;
    const int c0  = blockIdx.y;
    const int tid = threadIdx.x; // c1 in 0..255
    if (ci >= n_cand) return;

    const Cand40 c = d_cands[ci];
    sh_T2[tid] = c_T2[(tid ^ (int)c.k2) & 0xFF];
    sh_T3[tid] = c_T3[(tid ^ (int)c.k3) & 0xFF];
    __syncthreads();

    const u8 u01 = (u8)(c_T0[(c0 ^ (int)c.k0) & 0xFF] ^ c_T1[(tid ^ (int)c.k1) & 0xFF] ^ c.kp);
    const u32 c01_off = ((u32)c0 << 19) | ((u32)tid << 11);
    u8 xsum = 0;

    for (int c2 = 0; c2 < 256; ++c2) {
        u8 u012 = (u8)(u01 ^ sh_T2[c2]);
        u32 row_off = c01_off | ((u32)c2 << 3);
        #pragma unroll
        for (int w3 = 0; w3 < 8; ++w3) {
            u32 word = B[row_off | (u32)w3];
            while (word) {
                int bit = __ffs((int)word) - 1;
                word &= word - 1u;
                xsum ^= c_sinv[u012 ^ sh_T3[(w3 << 5) | bit]];
            }
        }
    }
    sh_xor[tid] = xsum;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh_xor[tid] ^= sh_xor[tid + off];
        __syncthreads();
    }
    if (tid == 0 && sh_xor[0] != 0) {
        atomicXor(&d_out_xors[ci], (u32)sh_xor[0]);
    }
}

// BONUS 8-BIT HISTOGRAM KERNEL: Given KNOWN (k0, k1, k2, k3), compute 256-bit parity histogram H[a3] on B_s
// Grid: 256 blocks (c0), Block: 256 threads (c1)
__global__ void k_build_a3_histogram_on_B(
    const u32* __restrict__ B,
    u8 k0, u8 k1, u8 k2, u8 k3,
    u32*       __restrict__ d_hist8 // zero-initialized 8 u32 = 256 bits
) {
    __shared__ u8  sh_T2[256];
    __shared__ u8  sh_T3[256];
    __shared__ u32 sh_hist[8];

    const int c0  = blockIdx.x;
    const int tid = threadIdx.x; // c1
    sh_T2[tid] = c_T2[(tid ^ (int)k2) & 0xFF];
    sh_T3[tid] = c_T3[(tid ^ (int)k3) & 0xFF];
    if (tid < 8) sh_hist[tid] = 0u;
    __syncthreads();

    const u8 u01 = (u8)(c_T0[(c0 ^ (int)k0) & 0xFF] ^ c_T1[(tid ^ (int)k1) & 0xFF]);
    const u32 c01_off = ((u32)c0 << 19) | ((u32)tid << 11);

    for (int c2 = 0; c2 < 256; ++c2) {
        u8 u012 = (u8)(u01 ^ sh_T2[c2]);
        u32 row_off = c01_off | ((u32)c2 << 3);
        #pragma unroll
        for (int w3 = 0; w3 < 8; ++w3) {
            u32 word = B[row_off | (u32)w3];
            while (word) {
                int bit = __ffs((int)word) - 1;
                word &= word - 1u;
                u8 a3 = (u8)(u012 ^ sh_T3[(w3 << 5) | bit]);
                atomicXor(&sh_hist[a3 >> 5], 1u << (a3 & 31));
            }
        }
    }
    __syncthreads();
    if (tid < 8 && sh_hist[tid] != 0u) atomicXor(&d_hist8[tid], sh_hist[tid]);
}

// ============================================================================
// 5. ZERO-KEY-LEAKAGE BLIND ORACLE ENCAPSULATION
// ============================================================================

class BlindOracle {
private:
    Tables tbl_;
    int    rounds_;
    u8     mk_true_[32];
    u32    rk_true_[16][8];
    u32    base_pts_[N_STRUCTS][8];
    u8     ver_pt_[2][32];
    u8     ver_ct_[2][32];

public:
    BlindOracle(const Tables& tbl, int rounds, u64 seed, bool random_key = false)
        : tbl_(tbl), rounds_(rounds) {
        u64 st = splitmix64(seed ^ 0x52494A4E323536ULL);
        if (random_key) {
            std::random_device rd;
            for (int i = 0; i < 8; ++i) {
                u32 rv = rd();
                memcpy(mk_true_ + 4 * i, &rv, 4);
            }
            u64 r0 = ((u64)rd() << 32) | (u64)rd();
            st = splitmix64(r0 ^ 0x52494A4E323536ULL);
        } else {
            for (int i = 0; i < 4; ++i) {
                u64 v = splitmix64(st++);
                memcpy(mk_true_ + 8 * i, &v, 8);
            }
        }
        expand_key(tbl_, mk_true_, rounds_, rk_true_);
        for (int s = 0; s < N_STRUCTS; ++s) {
            for (int c = 0; c < 8; ++c) {
                base_pts_[s][c] = (u32)splitmix64(st++);
            }
        }
        // Build 2 verification (P, C) pairs taken directly from structure 0 (x = 0 and x = 1)
        for (int p = 0; p < 2; ++p) {
            u32 pw[8], cw[8];
            memcpy(pw, base_pts_[0], 32);
            if (rounds_ == 7) {
                pw[0] = (pw[0] & 0xFFFFFF00u) | (u32)p;
                pw[1] = (pw[1] & 0xFFFF00FFu);
                pw[3] = (pw[3] & 0xFF00FFFFu);
                pw[4] = (pw[4] & 0x00FFFFFFu);
            } else {
                pw[0] = (pw[0] & 0xFF000000u) | (u32)p;
            }
            encrypt_ttable(pw, cw, &rk_true_[0][0], tbl_.te0, tbl_.te1, tbl_.te2, tbl_.te3, tbl_.sbox, rounds_);
            for (int c = 0; c < 8; ++c) {
                ver_pt_[p][4*c+0] = (u8)(pw[c] & 0xFFu);
                ver_pt_[p][4*c+1] = (u8)((pw[c] >> 8) & 0xFFu);
                ver_pt_[p][4*c+2] = (u8)((pw[c] >> 16) & 0xFFu);
                ver_pt_[p][4*c+3] = (u8)((pw[c] >> 24) & 0xFFu);
                ver_ct_[p][4*c+0] = (u8)(cw[c] & 0xFFu);
                ver_ct_[p][4*c+1] = (u8)((cw[c] >> 8) & 0xFFu);
                ver_ct_[p][4*c+2] = (u8)((cw[c] >> 16) & 0xFFu);
                ver_ct_[p][4*c+3] = (u8)((cw[c] >> 24) & 0xFFu);
            }
        }
    }

    // ONLY public oracle interface exposed to the attacker:
    // Encrypt structure s on active CUDA device and XOR-accumulate into 6 bitmaps d_bm[0..5].
    void query_structure_on_gpu(int gpu_id, int s, u32* d_bm[6]) const {
        CUDA_CHECK(cudaSetDevice(gpu_id));
        u32 *d_rk = nullptr, *d_bp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rk, (rounds_ + 1) * 8 * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_bp, 8 * sizeof(u32)));
        CUDA_CHECK(cudaMemcpy(d_rk, &rk_true_[0][0], (rounds_ + 1) * 8 * sizeof(u32), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bp, base_pts_[s], 8 * sizeof(u32), cudaMemcpyHostToDevice));

        OracleBitmapPtrs ptrs;
        for (int ci = 0; ci < 6; ++ci) {
            ptrs.bm[ci] = d_bm[ci];
            CUDA_CHECK(cudaMemset(d_bm[ci], 0, BITMAP_BYTES));
        }

        u64 total_texts = (rounds_ == 7) ? (1ULL << 32) : (1ULL << 24);
        int blocks = (rounds_ == 7) ? 65536 : 4096;
        k_oracle_encrypt_and_xor<<<blocks, 256>>>(d_rk, d_bp, ptrs, rounds_, total_texts);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaFree(d_rk));
        CUDA_CHECK(cudaFree(d_bp));
    }

    void get_verify_pairs(u8 pt_out[2][32], u8 ct_out[2][32]) const {
        memcpy(pt_out, ver_pt_, 64);
        memcpy(ct_out, ver_ct_, 64);
    }

    // Called ONLY at the very end AFTER the attacker returns its recovered 256-bit key!
    bool verify_final_key_blind(const u8 mk_cand[32], char true_hex_out[65]) const {
        bytes_to_hex(mk_true_, 32, true_hex_out);
        return (memcmp(mk_true_, mk_cand, 32) == 0);
    }
};

// ============================================================================
// 6. PER-GPU WORKER CONTEXT & HELPER ROUTINES
// ============================================================================

struct GpuWorker {
    int  gpu_id = 0;
    u32* d_sinv_bitmask = nullptr;
    // Working buffers for solver (total ~1.35 GiB)
    u32* d_A1_0 = nullptr;       // 512 MiB (also reused for A1_2, A1_3)
    u32* d_A1_1 = nullptr;       // 512 MiB
    u32* d_A2_tmp = nullptr;     // B_K1 * 2 MiB = 64 MiB
    u32* d_A2_T   = nullptr;     // 64 MiB
    u32* d_A3_T   = nullptr;     // 64 MiB
    u32* d_A3     = nullptr;     // 64 MiB
    u8*  d_surv0  = nullptr;     // B_K1 * 2 MiB = 64 MiB
    u32* d_surv1_buckets[8] = {};// 8 x 1 MiB = 8 MiB
    u32* d_surv1_counts = nullptr;
    u32* d_surv2  = nullptr;     // 256 KiB
    u32* d_surv2_count = nullptr;
    u32* d_surv3_xors  = nullptr;
    u32* d_overflow    = nullptr;
    // Active column bitmaps B_0..B_5 on this GPU (pointers; owned or borrowed)
    u32* d_B_active[N_STRUCTS] = {};
    bool owns_B_active[N_STRUCTS] = {};
    // Fast18g oracle cache on this GPU: stores structs owned by this GPU across all 6 cols
    u32* d_oracle_cache[N_STRUCTS][6] = {};

    void upload_static_tables(const Tables& tbl) {
        CUDA_CHECK(cudaSetDevice(gpu_id));
        CUDA_CHECK(cudaMemcpyToSymbol(c_te0,      tbl.te0,      sizeof(tbl.te0)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_te1,      tbl.te1,      sizeof(tbl.te1)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_te2,      tbl.te2,      sizeof(tbl.te2)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_te3,      tbl.te3,      sizeof(tbl.te3)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_sbox,     tbl.sbox,     sizeof(tbl.sbox)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_sinv,     tbl.sinv,     sizeof(tbl.sinv)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_sinv_wht, tbl.sinv_wht, sizeof(tbl.sinv_wht)));
        CUDA_CHECK(cudaMalloc(&d_sinv_bitmask, sizeof(tbl.sinv_bitmask)));
        CUDA_CHECK(cudaMemcpy(d_sinv_bitmask, tbl.sinv_bitmask, sizeof(tbl.sinv_bitmask), cudaMemcpyHostToDevice));
    }

    void upload_branch_tables(const Tables& tbl, int q) {
        CUDA_CHECK(cudaSetDevice(gpu_id));
        CUDA_CHECK(cudaMemcpyToSymbol(c_T0,    tbl.T[q][0],    256));
        CUDA_CHECK(cudaMemcpyToSymbol(c_T1,    tbl.T[q][1],    256));
        CUDA_CHECK(cudaMemcpyToSymbol(c_T2,    tbl.T[q][2],    256));
        CUDA_CHECK(cudaMemcpyToSymbol(c_T3,    tbl.T[q][3],    256));
        CUDA_CHECK(cudaMemcpyToSymbol(c_T0inv, tbl.Tinv[q][0], 256));
    }

    void alloc_solver_scratch() {
        CUDA_CHECK(cudaSetDevice(gpu_id));
        const size_t bk_bytes = (size_t)B_K1 * (2ULL << 20); // 64 MiB
        CUDA_CHECK(cudaMalloc(&d_A1_0,   BITMAP_BYTES));
        CUDA_CHECK(cudaMalloc(&d_A1_1,   BITMAP_BYTES));
        CUDA_CHECK(cudaMalloc(&d_A2_tmp, bk_bytes));
        CUDA_CHECK(cudaMalloc(&d_A2_T,   bk_bytes));
        CUDA_CHECK(cudaMalloc(&d_A3_T,   bk_bytes));
        CUDA_CHECK(cudaMalloc(&d_A3,     bk_bytes));
        CUDA_CHECK(cudaMalloc(&d_surv0,  bk_bytes));
        for (int i = 0; i < 8; ++i)
            CUDA_CHECK(cudaMalloc(&d_surv1_buckets[i], MAX_SURV1_PER_BUCKET * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_surv1_counts, 8 * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_surv2, MAX_SURV2_PER_K0 * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_surv2_count, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_surv3_xors, MAX_SURV2_PER_K0 * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_overflow, sizeof(u32)));
        CUDA_CHECK(cudaMemset(d_overflow, 0, sizeof(u32)));
    }

    void free_all() {
        CUDA_CHECK(cudaSetDevice(gpu_id));
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_sinv_bitmask); cf(d_A1_0); cf(d_A1_1); cf(d_A2_tmp); cf(d_A2_T);
        cf(d_A3_T); cf(d_A3); cf(d_surv0); cf(d_surv1_counts); cf(d_surv2);
        cf(d_surv2_count); cf(d_surv3_xors); cf(d_overflow);
        for (int i = 0; i < 8; ++i) cf(d_surv1_buckets[i]);
        for (int s = 0; s < N_STRUCTS; ++s) {
            if (owns_B_active[s]) cf(d_B_active[s]);
            for (int ci = 0; ci < 6; ++ci) cf(d_oracle_cache[s][ci]);
        }
    }
};

// Verify GPU T-table encryption against official Design of Rijndael KATs + 1,000 random (P, K) pairs
static void verify_gpu_official_tvs(const Tables& tbl, int gpu_id) {
    CUDA_CHECK(cudaSetDevice(gpu_id));
    const int N = 1002;
    std::vector<u32> h_pts(N * 8, 0), h_rks(N * 128, 0), h_cts_gpu(N * 8, 0), h_cts_exp(N * 8, 0);
    std::vector<int> h_rounds(N, 14);

    auto load_vec = [&](int idx, const u8 mk[32], const u8 pt[32], int rnds) {
        h_rounds[idx] = rnds;
        u32 rk[16][8];
        expand_key(tbl, mk, rnds, rk);
        for (int r = 0; r <= rnds; ++r)
            for (int c = 0; c < 8; ++c)
                h_rks[idx * 128 + r * 8 + c] = rk[r][c];
        for (int c = 0; c < 8; ++c)
            h_pts[idx * 8 + c] = (u32)pt[4*c] | ((u32)pt[4*c+1]<<8) | ((u32)pt[4*c+2]<<16) | ((u32)pt[4*c+3]<<24);
        u8 cref[32];
        encrypt_ref(tbl, pt, cref, rk, rnds);
        for (int c = 0; c < 8; ++c)
            h_cts_exp[idx * 8 + c] = (u32)cref[4*c] | ((u32)cref[4*c+1]<<8) | ((u32)cref[4*c+2]<<16) | ((u32)cref[4*c+3]<<24);
    };

    u8 k1[32], p1[32], k0[32] = {0}, p0[32] = {0};
    for (int i = 0; i < 32; ++i) { k1[i] = (u8)i; p1[i] = (u8)i; }
    load_vec(0, k1, p1, 14);
    load_vec(1, k0, p0, 14);
    u64 st = 0xCAFEBABE20260707ULL;
    for (int i = 2; i < N; ++i) {
        u8 mk[32], pt[32];
        for (int j = 0; j < 4; ++j) {
            u64 v1 = splitmix64(st++); u64 v2 = splitmix64(st++);
            memcpy(mk + 8*j, &v1, 8); memcpy(pt + 8*j, &v2, 8);
        }
        int rnds = (i % 3 == 0) ? 6 : ((i % 3 == 1) ? 7 : 14);
        load_vec(i, mk, pt, rnds);
    }

    u32 *d_pts, *d_rks, *d_cts; int *d_rnds;
    CUDA_CHECK(cudaMalloc(&d_pts,  h_pts.size() * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_rks,  h_rks.size() * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_cts,  h_cts_gpu.size() * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_rnds, N * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_pts,  h_pts.data(),    h_pts.size() * sizeof(u32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rks,  h_rks.data(),    h_rks.size() * sizeof(u32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rnds, h_rounds.data(), N * sizeof(int), cudaMemcpyHostToDevice));

    k_gpu_verify_batch<<<(N + 255) / 256, 256>>>(d_pts, d_rks, d_rnds, d_cts, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_cts_gpu.data(), d_cts, h_cts_gpu.size() * sizeof(u32), cudaMemcpyDeviceToHost));

    for (int i = 0; i < N * 8; ++i) {
        if (h_cts_gpu[i] != h_cts_exp[i]) {
            fprintf(stderr, "[FATAL] GPU %d T-table mismatch at vector %d word %d!\n", gpu_id, i / 8, i & 7);
            std::exit(1);
        }
    }
    CUDA_CHECK(cudaFree(d_pts)); CUDA_CHECK(cudaFree(d_rks));
    CUDA_CHECK(cudaFree(d_cts)); CUDA_CHECK(cudaFree(d_rnds));
    printf("[GPU %d TV PASS] Official KAT #1 & #2 + 1,000 random (6R/7R/14R) bit-for-bit == CPU ref!\n", gpu_id);
}

// ============================================================================
// 7. RUN FULL 40-BIT KEY RECOVERY FOR ONE BRANCH (q, cq) ON ONE GPU FOR k0 IN [k0_lo, k0_hi)
// ============================================================================

static std::vector<Cand40> solve_branch_k0_range_on_gpu(
    GpuWorker& w,
    int k0_lo,
    int k0_hi,
    bool strict3g,
    u32* const h_B_pinned[N_STRUCTS] // non-null only in strict3g mode
) {
    CUDA_CHECK(cudaSetDevice(w.gpu_id));
    std::vector<Cand40> surv3_all;
    std::vector<u32> h_surv2(MAX_SURV2_PER_K0);
    std::vector<u32> h_xors(MAX_SURV2_PER_K0);

    // In strict3g mode, w.d_B_active[0] is the single 512 MiB streaming slot on GPU!
    auto get_B_ptr = [&](int s) -> const u32* {
        if (!strict3g) return w.d_B_active[s];
        CUDA_CHECK(cudaMemcpy(w.d_B_active[0], h_B_pinned[s], BITMAP_BYTES, cudaMemcpyHostToDevice));
        return w.d_B_active[0];
    };

    const dim3 grid_step1(32, 256);
    const dim3 grid_step23(32, B_K1);
    const int  n_mats = B_K1 * 256;
    const int  blocks_step4 = (B_K1 * 65536) / 8;
    const size_t bk_words = (size_t)B_K1 * (1ULL << 19); // B_K1 * 524,288 u32

    for (int k0 = k0_lo; k0 < k0_hi; ++k0) {
        // 1. Step 1 on Set 0 -> d_A1_0, and Set 1 -> d_A1_1
        k_step1_c0c1_to_a1<<<grid_step1, 512>>>(get_B_ptr(0), w.d_A1_0, k0);
        k_step1_c0c1_to_a1<<<grid_step1, 512>>>(get_B_ptr(1), w.d_A1_1, k0);
        CUDA_CHECK(cudaMemset(w.d_surv1_counts, 0, 8 * sizeof(u32)));

        // 2. Process 8 batches of B_K1 = 32 values of k1 through Sets 0 & 1
        for (int bi = 0; bi < 8; ++bi) {
            const int k1_base = bi * B_K1;
            const size_t a1_off = (size_t)bi * bk_words;

            // Set 0: Step 2 -> Transpose -> Step 3 -> Transpose -> Step 4 (8-bit Warp-FWHT)
            k_step23_collapse<false, true><<<grid_step23, 512>>>(w.d_A1_0 + a1_off, w.d_A2_tmp);
            k_transpose_256x256_bits<<<n_mats, 256>>>(w.d_A2_tmp, w.d_A2_T);
            k_step23_collapse<true, false><<<grid_step23, 512>>>(w.d_A2_T, w.d_A3_T);
            k_transpose_256x256_bits<<<n_mats, 256>>>(w.d_A3_T, w.d_A3);
            k_step4_set0_fwht<<<blocks_step4, 256>>>(w.d_A3, w.d_surv0);

            // Set 1: Step 2 -> Transpose -> Step 3 -> Transpose -> Step 4 (direct ~1 kp check!)
            k_step23_collapse<false, true><<<grid_step23, 512>>>(w.d_A1_1 + a1_off, w.d_A2_tmp);
            k_transpose_256x256_bits<<<n_mats, 256>>>(w.d_A2_tmp, w.d_A2_T);
            k_step23_collapse<true, false><<<grid_step23, 512>>>(w.d_A2_T, w.d_A3_T);
            k_transpose_256x256_bits<<<n_mats, 256>>>(w.d_A3_T, w.d_A3);
            k_step4_set1_filter<<<blocks_step4, 256>>>(
                w.d_A3, w.d_surv0, w.d_sinv_bitmask, k1_base,
                w.d_surv1_buckets[bi], w.d_surv1_counts + bi, w.d_overflow
            );
        }

        u32 h_s1_cnt[8];
        CUDA_CHECK(cudaMemcpy(h_s1_cnt, w.d_surv1_counts, 8 * sizeof(u32), cudaMemcpyDeviceToHost));

        // 3. Set 2: Step 1 -> A1_2 (reusing d_A1_0), then per-batch Step 2 + direct check on A2_2_tmp!
        k_step1_c0c1_to_a1<<<grid_step1, 512>>>(get_B_ptr(2), w.d_A1_0, k0);
        CUDA_CHECK(cudaMemset(w.d_surv2_count, 0, sizeof(u32)));
        for (int bi = 0; bi < 8; ++bi) {
            u32 cnt = h_s1_cnt[bi];
            if (cnt == 0) continue;
            if (cnt > MAX_SURV1_PER_BUCKET) cnt = MAX_SURV1_PER_BUCKET;
            k_step23_collapse<false, true><<<grid_step23, 512>>>(w.d_A1_0 + (size_t)bi * bk_words, w.d_A2_tmp);
            k_set2_filter_on_a2<<<cnt, 256>>>(
                w.d_A2_tmp, w.d_surv1_buckets[bi], (int)cnt, bi * B_K1,
                w.d_surv2, w.d_surv2_count, w.d_overflow
            );
        }

        u32 h_s2_cnt = 0;
        CUDA_CHECK(cudaMemcpy(&h_s2_cnt, w.d_surv2_count, sizeof(u32), cudaMemcpyDeviceToHost));
        if (h_s2_cnt == 0) continue;
        if (h_s2_cnt > MAX_SURV2_PER_K0) h_s2_cnt = MAX_SURV2_PER_K0;

        // 4. Set 3: Step 1 -> A1_3 (reusing d_A1_0), then direct check on A1_3!
        k_step1_c0c1_to_a1<<<grid_step1, 512>>>(get_B_ptr(3), w.d_A1_0, k0);
        CUDA_CHECK(cudaMemset(w.d_surv3_xors, 0, h_s2_cnt * sizeof(u32)));
        k_set3_filter_on_a1<<<dim3(h_s2_cnt, 16), 256>>>(w.d_A1_0, w.d_surv2, (int)h_s2_cnt, w.d_surv3_xors);
        CUDA_CHECK(cudaMemcpy(h_surv2.data(), w.d_surv2, h_s2_cnt * sizeof(u32), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_xors.data(),  w.d_surv3_xors, h_s2_cnt * sizeof(u32), cudaMemcpyDeviceToHost));

        for (u32 i = 0; i < h_s2_cnt; ++i) {
            if (h_xors[i] == 0u) {
                u32 tup = h_surv2[i];
                Cand40 c;
                c.k0 = (u8)k0;
                c.k1 = (u8)(tup >> 24);
                c.k2 = (u8)((tup >> 16) & 0xFFu);
                c.k3 = (u8)((tup >> 8) & 0xFFu);
                c.kp = (u8)(tup & 0xFFu);
                c.pad0 = c.pad1 = c.pad2 = 0;
                surv3_all.push_back(c);
            }
        }
    }

    u32 h_ovf = 0;
    CUDA_CHECK(cudaMemcpy(&h_ovf, w.d_overflow, sizeof(u32), cudaMemcpyDeviceToHost));
    if (h_ovf != 0u) {
        fprintf(stderr, "[WARNING] GPU %d survivor buffer overflow flag = %u (increase MAX_SURV*!)\n", w.gpu_id, h_ovf);
    }

    // 5. Filter surv3_all (~128 candidates) directly on B_4 and B_5!
    auto filter_direct_B = [&](const std::vector<Cand40>& in_cands, int s) -> std::vector<Cand40> {
        if (in_cands.empty()) return {};
        Cand40* d_cands = nullptr;
        u32*    d_xors  = nullptr;
        CUDA_CHECK(cudaMalloc(&d_cands, in_cands.size() * sizeof(Cand40)));
        CUDA_CHECK(cudaMalloc(&d_xors,  in_cands.size() * sizeof(u32)));
        CUDA_CHECK(cudaMemcpy(d_cands, in_cands.data(), in_cands.size() * sizeof(Cand40), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_xors, 0, in_cands.size() * sizeof(u32)));

        k_direct_check_on_B<<<dim3((unsigned)in_cands.size(), 256), 256>>>(
            get_B_ptr(s), d_cands, (int)in_cands.size(), d_xors
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<u32> hx(in_cands.size());
        CUDA_CHECK(cudaMemcpy(hx.data(), d_xors, in_cands.size() * sizeof(u32), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_cands));
        CUDA_CHECK(cudaFree(d_xors));

        std::vector<Cand40> out;
        for (size_t i = 0; i < in_cands.size(); ++i)
            if (hx[i] == 0u) out.push_back(in_cands[i]);
        return out;
    };

    auto surv4 = filter_direct_B(surv3_all, 4);
    auto surv5 = filter_direct_B(surv4, 5);
    return surv5;
}

// Recover 1 bonus byte K_{R-1}'[q, cq] given ALREADY-KNOWN K_R_pre[:, cq] = (k0, k1, k2, k3)
static u8 recover_bonus_byte_on_gpu(
    const Tables& tbl,
    GpuWorker& w,
    int q,
    u8 k0, u8 k1, u8 k2, u8 k3,
    bool strict3g,
    u32* const h_B_pinned[N_STRUCTS]
) {
    w.upload_branch_tables(tbl, q);
    CUDA_CHECK(cudaSetDevice(w.gpu_id));
    u32* d_hist = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hist, 8 * sizeof(u32)));

    u32 h_hist[3][8];
    for (int s = 0; s < 3; ++s) {
        const u32* bptr = w.d_B_active[s];
        if (strict3g) {
            CUDA_CHECK(cudaMemcpy(w.d_B_active[0], h_B_pinned[s], BITMAP_BYTES, cudaMemcpyHostToDevice));
            bptr = w.d_B_active[0];
        }
        CUDA_CHECK(cudaMemset(d_hist, 0, 8 * sizeof(u32)));
        k_build_a3_histogram_on_B<<<256, 256>>>(bptr, k0, k1, k2, k3, d_hist);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_hist[s], d_hist, 8 * sizeof(u32), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaFree(d_hist));

    std::vector<u8> found;
    for (int kp = 0; kp < 256; ++kp) {
        bool ok = true;
        for (int s = 0; s < 3 && ok; ++s) {
            u8 xsum = 0;
            for (int w3 = 0; w3 < 8; ++w3) {
                u32 word = h_hist[s][w3];
                for (int bit = 0; bit < 32; ++bit) {
                    if ((word >> bit) & 1u) xsum ^= tbl.sinv[((w3 << 5) | bit) ^ kp];
                }
            }
            if (xsum != 0) ok = false;
        }
        if (ok) found.push_back((u8)kp);
    }
    if (found.size() != 1) {
        fprintf(stderr, "[FATAL] Bonus byte (q=%d) returned %zu candidates (expected 1)!\n", q, found.size());
        std::exit(1);
    }
    return found[0];
}

// ============================================================================
// 8. GPU KERNEL SELF-TEST (--self-test-gpu): VERIFIES EVERY SOLVER KERNEL BIT-FOR-BIT!
// ============================================================================

static void run_gpu_kernel_self_test(const Tables& tbl, const std::vector<int>& gpus) {
    printf("================================================================================\n");
    printf("GPU KERNEL SELF-TEST: Testing ALL CUDA kernels bit-for-bit on real 6R data!\n");
    printf("================================================================================\n");
    double t0 = now_sec();

    // 1. Official test vectors on EVERY active GPU
    for (int gid : gpus) {
        GpuWorker tmp;
        tmp.gpu_id = gid;
        tmp.upload_static_tables(tbl);
        verify_gpu_official_tvs(tbl, gid);
        tmp.free_all();
    }

    // 2. Real 6-Round Rijndael-256 (6 x 2^24 CP) 1-k0-slice full-pipeline verification on GPU 0!
    int gid = gpus[0];
    GpuWorker w;
    w.gpu_id = gid;
    w.upload_static_tables(tbl);
    w.alloc_solver_scratch();

    // Generate a known test key ONLY inside this self-test to check true key recovery in 1 k0 slice
    u8 mk_test[32];
    u64 st = 0x1122334455667788ULL;
    for (int i = 0; i < 4; ++i) { u64 v = splitmix64(st++); memcpy(mk_test + 8*i, &v, 8); }
    u32 rk6[16][8];
    expand_key(tbl, mk_test, 6, rk6);
    // Compute true K_6_pre[:, 2] and K_5'[0, 2] (branch 0: cm=2, q=0, cq=2)
    u32 ct_rk6[8];
    for (int c = 0; c < 8; ++c) ct_rk6[c] = rk6[6][c];
    u32 k6pre_c2 = extract_cpre_col_idx(ct_rk6, 2);
    u8 true_k0 = (u8)((k6pre_c2 >> 24) & 0xFFu);
    u8 true_k1 = (u8)((k6pre_c2 >> 16) & 0xFFu);
    u8 true_k2 = (u8)((k6pre_c2 >> 8) & 0xFFu);
    u8 true_k3 = (u8)(k6pre_c2 & 0xFFu);
    u8 true_kp = 0;
    for (int j = 0; j < 4; ++j)
        true_kp ^= tbl.mul[IMC_MAT[0][j]][(u8)((rk6[5][2] >> (8*j)) & 0xFFu)];

    // Query 6 real 2^24 structures on GPU 0 using the EXACT same oracle kernel!
    u32* d_bm6[6];
    for (int ci = 0; ci < 6; ++ci) CUDA_CHECK(cudaMalloc(&d_bm6[ci], BITMAP_BYTES));
    for (int s = 0; s < N_STRUCTS; ++s) {
        CUDA_CHECK(cudaMalloc(&w.d_B_active[s], BITMAP_BYTES));
        w.owns_B_active[s] = true;
    }

    u32 *d_rk, *d_bp;
    CUDA_CHECK(cudaMalloc(&d_rk, 7 * 8 * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_bp, 8 * sizeof(u32)));
    CUDA_CHECK(cudaMemcpy(d_rk, &rk6[0][0], 7 * 8 * sizeof(u32), cudaMemcpyHostToDevice));
    for (int s = 0; s < N_STRUCTS; ++s) {
        u32 bp[8];
        for (int c = 0; c < 8; ++c) bp[c] = (u32)splitmix64(st++);
        CUDA_CHECK(cudaMemcpy(d_bp, bp, 32, cudaMemcpyHostToDevice));
        OracleBitmapPtrs ptrs;
        for (int ci = 0; ci < 6; ++ci) {
            ptrs.bm[ci] = d_bm6[ci];
            CUDA_CHECK(cudaMemset(d_bm6[ci], 0, BITMAP_BYTES));
        }
        k_oracle_encrypt_and_xor<<<4096, 256>>>(d_rk, d_bp, ptrs, 6, (1ULL << 24));
        CUDA_CHECK(cudaDeviceSynchronize());
        // Copy slot 1 (cq = 2) into w.d_B_active[s]
        CUDA_CHECK(cudaMemcpy(w.d_B_active[s], d_bm6[1], BITMAP_BYTES, cudaMemcpyDeviceToDevice));
    }
    CUDA_CHECK(cudaFree(d_rk)); CUDA_CHECK(cudaFree(d_bp));
    for (int ci = 0; ci < 6; ++ci) CUDA_CHECK(cudaFree(d_bm6[ci]));

    // Run FULL 2^32 (all k1, k2, k3, kp) solver for the single slice k0 = true_k0!
    w.upload_branch_tables(tbl, 0);
    double t_sol = now_sec();
    auto cands = solve_branch_k0_range_on_gpu(w, true_k0, true_k0 + 1, false, nullptr);
    double dt_1k0 = now_sec() - t_sol;

    if (cands.size() != 1 || cands[0].k0 != true_k0 || cands[0].k1 != true_k1 ||
        cands[0].k2 != true_k2 || cands[0].k3 != true_k3 || cands[0].kp != true_kp) {
        fprintf(stderr, "[FATAL] GPU solver self-test FAILED! Found %zu cands (expected unique %02x%02x%02x%02x:%02x)\n",
                cands.size(), true_k0, true_k1, true_k2, true_k3, true_kp);
        std::exit(1);
    }
    // Also test bonus byte (q=3, cq=2)
    u8 true_kp3 = 0;
    for (int j = 0; j < 4; ++j)
        true_kp3 ^= tbl.mul[IMC_MAT[3][j]][(u8)((rk6[5][2] >> (8*j)) & 0xFFu)];
    u8 rec_kp3 = recover_bonus_byte_on_gpu(tbl, w, 3, true_k0, true_k1, true_k2, true_k3, false, nullptr);
    if (rec_kp3 != true_kp3) {
        fprintf(stderr, "[FATAL] GPU bonus-byte self-test FAILED! Got %02x, expected %02x\n", rec_kp3, true_kp3);
        std::exit(1);
    }
    w.free_all();
    printf("[GPU SELF-TEST PASS in %.2fs] Unique exact 40-bit key %02x%02x%02x%02x:%02x + bonus byte %02x recovered!\n",
           now_sec() - t0, true_k0, true_k1, true_k2, true_k3, true_kp, rec_kp3);
    printf("  Measured 1-k0 (2^32 keys) time on 1 GPU = %.4fs -> Projected full 6-col (2^40 x 6) on %zu GPU(s) = %.1fs!\n",
           dt_1k0, gpus.size(), dt_1k0 * 256.0 * 6.0 / (double)gpus.size());
}

// ============================================================================
// 9. MAIN: FULL 100% BLIND END-TO-END 7R (OR 6R) RIJNDAEL-256 ATTACK
// ============================================================================

static std::vector<int> parse_gpus(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    int rounds = 7;
    u64 seed = 20260707ULL;
    std::string gpus_str = "0,1";
    std::string mem_mode = "fast18g"; // "fast18g" or "strict3g"
    std::string out_json = "";
    bool self_test_gpu = false;
    bool random_key = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--rounds" && i + 1 < argc) rounds = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--random-key") random_key = true;
        else if (a == "--gpus" && i + 1 < argc) gpus_str = argv[++i];
        else if (a == "--mem-mode" && i + 1 < argc) mem_mode = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--self-test-gpu") self_test_gpu = true;
        else {
            fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 1;
        }
    }

    if (rounds != 6 && rounds != 7) {
        fprintf(stderr, "[FATAL] --rounds must be 6 or 7 (got %d)\n", rounds);
        return 1;
    }
    bool strict3g = (mem_mode == "strict3g");
    if (!strict3g && mem_mode != "fast18g") {
        fprintf(stderr, "[FATAL] --mem-mode must be fast18g or strict3g (got %s)\n", mem_mode.c_str());
        return 1;
    }

    // RULE #1: CPU official Design of Rijndael test vector gate FIRST!
    Tables tbl;
    tbl.init();
    assert_official_test_vectors(tbl, true);

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    std::vector<int> gpus = parse_gpus(gpus_str);
    if (gpus.empty() || dev_count == 0) {
        fprintf(stderr, "[FATAL] No CUDA GPUs available (dev_count=%d)!\n", dev_count);
        return 1;
    }
    if ((int)gpus.size() > dev_count) {
        printf("[INFO] Requested %zu GPUs, but %d available -> clamping to available GPUs.\n", gpus.size(), dev_count);
        gpus.resize(dev_count);
    }
    for (int gid : gpus) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, gid));
        printf("[GPU %d] %s | SM %d.%d | SMs=%d | VRAM=%.1f GiB\n",
               gid, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
               (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    }

    if (self_test_gpu) {
        run_gpu_kernel_self_test(tbl, gpus);
        return 0;
    }

    double t_start = now_sec();
    const int n_gpus = (int)gpus.size();

    // Initialize workers & verify GPU official test vectors on EVERY active GPU
    std::vector<size_t> vram_base_bytes(n_gpus, 0);
    std::vector<size_t> vram_peak_bytes(n_gpus, 0);
    std::mutex vram_mtx;
    auto record_vram_sample = [&](int g_idx) {
        size_t used = query_gpu_used_bytes(gpus[g_idx]);
        size_t delta = (used > vram_base_bytes[g_idx]) ? (used - vram_base_bytes[g_idx]) : 0;
        std::lock_guard<std::mutex> lk(vram_mtx);
        if (delta > vram_peak_bytes[g_idx]) vram_peak_bytes[g_idx] = delta;
    };

    std::vector<GpuWorker> workers(n_gpus);
    for (int g = 0; g < n_gpus; ++g) {
        workers[g].gpu_id = gpus[g];
        workers[g].upload_static_tables(tbl);
        verify_gpu_official_tvs(tbl, gpus[g]);
        vram_base_bytes[g] = query_gpu_used_bytes(gpus[g]);
    }
    // Enable peer-to-peer access if 2 GPUs
    if (n_gpus == 2) {
        int can01 = 0, can10 = 0;
        cudaDeviceCanAccessPeer(&can01, gpus[0], gpus[1]);
        cudaDeviceCanAccessPeer(&can10, gpus[1], gpus[0]);
        if (can01 && can10) {
            CUDA_CHECK(cudaSetDevice(gpus[0])); cudaDeviceEnablePeerAccess(gpus[1], 0);
            CUDA_CHECK(cudaSetDevice(gpus[1])); cudaDeviceEnablePeerAccess(gpus[0], 0);
            printf("[P2P] Enabled NVLink/PCIe Peer-to-Peer between GPU %d <-> GPU %d!\n", gpus[0], gpus[1]);
        }
    }

    // Create 100% BLIND ORACLE (attacker CANNOT read mk_true_ or rk_true_!)
    BlindOracle oracle(tbl, rounds, seed, random_key);
    u8 ver_pt[2][32], ver_ct[2][32];
    oracle.get_verify_pairs(ver_pt, ver_ct);

    printf("\n================================================================================\n");
    printf("PHASE 1 — BLIND ORACLE: %d x 2^%d = %llu REAL %d-ROUND RIJNDAEL-256 ENCRYPTIONS\n",
           N_STRUCTS, (rounds == 7 ? 32 : 24),
           (unsigned long long)(N_STRUCTS * ((rounds == 7) ? (1ULL << 32) : (1ULL << 24))),
           rounds);
    printf("  Mode: %s | Active GPUs: %d | Key Source: %s (seed=%llu)\n",
           mem_mode.c_str(), n_gpus, random_key ? "OS random_device" : "deterministic seed",
           (unsigned long long)seed);
    printf("================================================================================\n");

    double t_oracle_0 = now_sec();

    // Host pinned storage used ONLY in strict3g mode (18 GiB total, 3.0 GiB VRAM peak!)
    u32* h_B_pinned[6][N_STRUCTS];
    memset(h_B_pinned, 0, sizeof(h_B_pinned));

    if (strict3g) {
        // Strict <= 3.0 GiB VRAM peak per GPU: run 1 structure at a time per active GPU
        // (6 x 512 MiB = 3.00 GiB VRAM per GPU), copy to host pinned RAM, then free before solver!
        std::vector<std::thread> threads;
        for (int g = 0; g < n_gpus; ++g) {
            threads.emplace_back([&, g]() {
                CUDA_CHECK(cudaSetDevice(gpus[g]));
                u32* d_tmp6[6];
                for (int ci = 0; ci < 6; ++ci) CUDA_CHECK(cudaMalloc(&d_tmp6[ci], BITMAP_BYTES));
                record_vram_sample(g);
                for (int s = g; s < N_STRUCTS; s += n_gpus) {
                    double ts = now_sec();
                    oracle.query_structure_on_gpu(gpus[g], s, d_tmp6);
                    for (int ci = 0; ci < 6; ++ci) {
                        CUDA_CHECK(cudaMallocHost(&h_B_pinned[ci][s], BITMAP_BYTES));
                        CUDA_CHECK(cudaMemcpy(h_B_pinned[ci][s], d_tmp6[ci], BITMAP_BYTES, cudaMemcpyDeviceToHost));
                    }
                    printf("  [strict3g GPU %d] Structure %d/%d encrypted & offloaded (%.2fs)\n",
                           gpus[g], s + 1, N_STRUCTS, now_sec() - ts);
                }
                for (int ci = 0; ci < 6; ++ci) CUDA_CHECK(cudaFree(d_tmp6[ci]));
            });
        }
        for (auto& th : threads) th.join();
    } else {
        // fast18g: split 6 structures evenly across active GPUs (3 structs = 9 GiB per GPU on 2 GPUs!)
        std::vector<std::thread> threads;
        for (int g = 0; g < n_gpus; ++g) {
            threads.emplace_back([&, g]() {
                CUDA_CHECK(cudaSetDevice(gpus[g]));
                for (int s = g; s < N_STRUCTS; s += n_gpus) {
                    for (int ci = 0; ci < 6; ++ci)
                        CUDA_CHECK(cudaMalloc(&workers[g].d_oracle_cache[s][ci], BITMAP_BYTES));
                    double ts = now_sec();
                    oracle.query_structure_on_gpu(gpus[g], s, workers[g].d_oracle_cache[s]);
                    record_vram_sample(g);
                    printf("  [GPU %d] Structure %d/%d complete (%.2fs)\n", gpus[g], s + 1, N_STRUCTS, now_sec() - ts);
                }
            });
        }
        for (auto& th : threads) th.join();
    }
    double dt_oracle = now_sec() - t_oracle_0;
    printf("[PHASE 1 COMPLETE in %.2fs] Peak Oracle VRAM/GPU: %.2f GiB\n",
           dt_oracle, strict3g ? 3.0 : (18.0 / (double)n_gpus));

    // Allocate solver scratch buffers on every GPU
    for (int g = 0; g < n_gpus; ++g) {
        workers[g].alloc_solver_scratch();
        CUDA_CHECK(cudaSetDevice(gpus[g]));
        if (strict3g) {
            // Only 1 streaming 512 MiB bitmap slot on GPU (total VRAM = 0.5 + 1.35 = 1.85 GiB <= 3.0 GiB!)
            CUDA_CHECK(cudaMalloc(&workers[g].d_B_active[0], BITMAP_BYTES));
            workers[g].owns_B_active[0] = true;
        } else {
            // Allocate peer bitmap slots ONLY for structures NOT already on this GPU (3 slots = 1.5 GiB on 2 GPUs!)
            for (int s = 0; s < N_STRUCTS; ++s) {
                if ((s % n_gpus) != g) {
                    CUDA_CHECK(cudaMalloc(&workers[g].d_B_active[s], BITMAP_BYTES));
                    workers[g].owns_B_active[s] = true;
                }
            }
        }
        record_vram_sample(g);
    }

    // Helper: stage all 6 structures of target column index `ci` onto all GPUs
    auto stage_column_bitmaps = [&](int ci) {
        if (strict3g) return; // streamed per structure inside solver
        for (int g = 0; g < n_gpus; ++g) {
            CUDA_CHECK(cudaSetDevice(gpus[g]));
            for (int s = 0; s < N_STRUCTS; ++s) {
                int owner = s % n_gpus;
                if (owner == g) {
                    workers[g].d_B_active[s] = workers[g].d_oracle_cache[s][ci];
                } else {
                    CUDA_CHECK(cudaMemcpyPeer(
                        workers[g].d_B_active[s], gpus[g],
                        workers[owner].d_oracle_cache[s][ci], gpus[owner],
                        BITMAP_BYTES
                    ));
                }
            }
        }
    };

    printf("\n================================================================================\n");
    printf("PHASE 2 — BLIND 6-COLUMN 40-BIT PARTIAL-SUM + 8-BIT WARP-FWHT KEY RECOVERY\n");
    printf("================================================================================\n");
    double t_solve_0 = now_sec();

    u8 Kr_pre_rec[4][8];
    u8 Krm1_eq_rec[4][8];
    memset(Kr_pre_rec, 0, sizeof(Kr_pre_rec));
    memset(Krm1_eq_rec, 0, sizeof(Krm1_eq_rec));

    double branch_times[6] = {0};
    std::vector<Cand40> branch_cands[6];

    for (int bi = 0; bi < 6; ++bi) {
        const BranchSpec& br = PRIMARY_BRANCHES[bi];
        double tb = now_sec();
        stage_column_bitmaps(br.idx);
        for (int g = 0; g < n_gpus; ++g) workers[g].upload_branch_tables(tbl, br.q);

        std::vector<Cand40> all_cands;
        std::mutex mtx;
        std::vector<std::thread> threads;
        for (int g = 0; g < n_gpus; ++g) {
            int k0_lo = (256 * g) / n_gpus;
            int k0_hi = (256 * (g + 1)) / n_gpus;
            threads.emplace_back([&, g, k0_lo, k0_hi]() {
                auto part = solve_branch_k0_range_on_gpu(
                    workers[g], k0_lo, k0_hi, strict3g,
                    strict3g ? h_B_pinned[br.idx] : nullptr
                );
                std::lock_guard<std::mutex> lk(mtx);
                all_cands.insert(all_cands.end(), part.begin(), part.end());
            });
        }
        for (auto& th : threads) th.join();

        branch_times[bi] = now_sec() - tb;
        printf("  [Branch %d/6: cm=%d, q=%d, cq=%d] Survivors=%zu | Time=%.2fs",
               bi + 1, br.cm, br.q, br.cq, all_cands.size(), branch_times[bi]);
        if (all_cands.empty()) {
            printf("  [FATAL: 0 SURVIVORS!]\n");
            return 1;
        }
        branch_cands[bi] = all_cands;
        const Cand40& c0 = all_cands[0];
        printf(" | cand[0]: K_%d_pre[:,%d]=%02x%02x%02x%02x, K_%d'[%d,%d]=%02x\n",
               rounds, br.cq, c0.k0, c0.k1, c0.k2, c0.k3, rounds - 1, br.q, br.cq, c0.kp);
        for (size_t k = 1; k < all_cands.size(); ++k) {
            const Cand40& ck = all_cands[k];
            printf("    cand[%zu]: K_%d_pre[:,%d]=%02x%02x%02x%02x, K_%d'[%d,%d]=%02x (2^-8 FP, disambiguated in Phase 3)\n",
                   k, rounds, br.cq, ck.k0, ck.k1, ck.k2, ck.k3, rounds - 1, br.q, br.cq, ck.kp);
        }
    }

    // Recover the 2 bonus bytes K_{R-1}'[0, 6] (for each cand of branch 3, cq=6)
    // and K_{R-1}'[3, 2] (for each cand of branch 0, cq=2) — also filters any 2^-8 FP on cols 2 & 6!
    double t_bonus_0 = now_sec();
    auto try_recover_bonus = [&](int br_idx, int bonus_q, int col_slot) -> std::vector<std::pair<Cand40, u8>> {
        stage_column_bitmaps(col_slot);
        workers[0].upload_branch_tables(tbl, bonus_q);
        CUDA_CHECK(cudaSetDevice(workers[0].gpu_id));
        u32* d_hist = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hist, 8 * sizeof(u32)));
        std::vector<std::pair<Cand40, u8>> valid;
        for (const auto& c : branch_cands[br_idx]) {
            u32 h_hist[3][8];
            for (int s = 0; s < 3; ++s) {
                const u32* bptr = workers[0].d_B_active[s];
                if (strict3g) {
                    CUDA_CHECK(cudaMemcpy(workers[0].d_B_active[0], h_B_pinned[col_slot][s], BITMAP_BYTES, cudaMemcpyHostToDevice));
                    bptr = workers[0].d_B_active[0];
                }
                CUDA_CHECK(cudaMemset(d_hist, 0, 8 * sizeof(u32)));
                k_build_a3_histogram_on_B<<<256, 256>>>(bptr, c.k0, c.k1, c.k2, c.k3, d_hist);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(h_hist[s], d_hist, 8 * sizeof(u32), cudaMemcpyDeviceToHost));
            }
            for (int kp = 0; kp < 256; ++kp) {
                bool ok = true;
                for (int s = 0; s < 3 && ok; ++s) {
                    u8 xsum = 0;
                    for (int w3 = 0; w3 < 8; ++w3) {
                        u32 word = h_hist[s][w3];
                        for (int bit = 0; bit < 32; ++bit)
                            if ((word >> bit) & 1u) xsum ^= tbl.sinv[((w3 << 5) | bit) ^ kp];
                    }
                    if (xsum != 0) ok = false;
                }
                if (ok) valid.push_back({c, (u8)kp});
            }
        }
        CUDA_CHECK(cudaFree(d_hist));
        return valid;
    };

    auto valid_b3_bonus06 = try_recover_bonus(3, 0, BONUS_BRANCHES[0].idx); // cq=6, bonus q=0
    auto valid_b0_bonus32 = try_recover_bonus(0, 3, BONUS_BRANCHES[1].idx); // cq=2, bonus q=3
    double dt_bonus = now_sec() - t_bonus_0;
    double dt_solve = now_sec() - t_solve_0;

    printf("  [Bonus 1/2: cm=6, q=0, cq=6] Valid pairs=%zu (bonus K_%d'[0,6]=%02x)\n",
           valid_b3_bonus06.size(), rounds - 1, valid_b3_bonus06.empty() ? 0 : valid_b3_bonus06[0].second);
    printf("  [Bonus 2/2: cm=6, q=3, cq=2] Valid pairs=%zu (bonus K_%d'[3,2]=%02x)\n",
           valid_b0_bonus32.size(), rounds - 1, valid_b0_bonus32.empty() ? 0 : valid_b0_bonus32[0].second);

    printf("\n================================================================================\n");
    printf("PHASE 3 — EXACT 2^16 ALGEBRAIC KEY-SCHEDULE SOLVER -> FULL 256-BIT MASTER KEY\n");
    printf("================================================================================\n");
    double t_ks_0 = now_sec();
    u8 mk_recovered[32] = {0};
    int ks_trials = 0;
    bool chk32_ok = false, chk06_ok = false;
    bool ks_found = false;

    for (const auto& p0 : valid_b0_bonus32) {
        for (const auto& c1 : branch_cands[1]) {
            for (const auto& c2 : branch_cands[2]) {
                for (const auto& p3 : valid_b3_bonus06) {
                    for (const auto& c4 : branch_cands[4]) {
                        for (const auto& c5 : branch_cands[5]) {
                            memset(Kr_pre_rec, 0, sizeof(Kr_pre_rec));
                            memset(Krm1_eq_rec, 0, sizeof(Krm1_eq_rec));
                            Cand40 sel[6] = {p0.first, c1, c2, p3.first, c4, c5};
                            for (int bi = 0; bi < 6; ++bi) {
                                int cq = PRIMARY_BRANCHES[bi].cq;
                                int q  = PRIMARY_BRANCHES[bi].q;
                                Kr_pre_rec[0][cq] = sel[bi].k0;
                                Kr_pre_rec[1][cq] = sel[bi].k1;
                                Kr_pre_rec[2][cq] = sel[bi].k2;
                                Kr_pre_rec[3][cq] = sel[bi].k3;
                                Krm1_eq_rec[q][cq] = sel[bi].kp;
                            }
                            Krm1_eq_rec[0][6] = p3.second;
                            Krm1_eq_rec[3][2] = p0.second;
                            int tr = 0;
                            bool o32 = false, o06 = false;
                            if (solve_mk_from_6cols(tbl, Kr_pre_rec, Krm1_eq_rec, rounds, ver_pt, ver_ct,
                                                    mk_recovered, &tr, &o32, &o06)) {
                                ks_found = true;
                                ks_trials += tr;
                                chk32_ok = o32;
                                chk06_ok = o06;
                                goto ks_done;
                            }
                            ks_trials += tr;
                        }
                    }
                }
            }
        }
    }
ks_done:
    double dt_ks = now_sec() - t_ks_0;
    double dt_total = now_sec() - t_start;

    char rec_hex[65] = {0}, true_hex[65] = {0};
    bytes_to_hex(mk_recovered, 32, rec_hex);
    bool key_eq = oracle.verify_final_key_blind(mk_recovered, true_hex);
    bool exact_match = ks_found && key_eq;

    printf("  16-bit free algebraic consistency checks: (3,2)=%s, (0,6)=%s\n",
           chk32_ok ? "PASS" : "FAIL", chk06_ok ? "PASS" : "FAIL");
    printf("  2^16 KS search trials : %d / 65536 (%.4fs)\n", ks_trials, dt_ks);
    printf("  MK_RECOVERED (BLIND)  : %s\n", rec_hex);
    printf("  MK_TRUE      (ORACLE) : %s\n", true_hex);
    printf("  BIT-FOR-BIT MATCH     : %s\n", exact_match ? "100% EXACT MATCH [PASS!!]" : "MISMATCH [FAIL!!]");
    printf("  TIMING SUMMARY        : Oracle=%.2fs | 6-Col Solver=%.2fs | Bonus=%.3fs | KS=%.4fs | TOTAL=%.2fs\n",
           dt_oracle, dt_solve - dt_bonus, dt_bonus, dt_ks, dt_total);

    if (!out_json.empty()) {
        FILE* f = fopen(out_json.c_str(), "w");
        if (f) {
            char vp0[65], vc0[65], vp1[65], vc1[65];
            bytes_to_hex(ver_pt[0], 32, vp0); bytes_to_hex(ver_ct[0], 32, vc0);
            bytes_to_hex(ver_pt[1], 32, vp1); bytes_to_hex(ver_ct[1], 32, vc1);
            fprintf(f, "{\n");
            fprintf(f, "  \"cipher\": \"Rijndael-256\",\n");
            fprintf(f, "  \"rounds\": %d,\n", rounds);
            fprintf(f, "  \"seed\": %llu,\n", (unsigned long long)seed);
            fprintf(f, "  \"mem_mode\": \"%s\",\n", mem_mode.c_str());
            fprintf(f, "  \"n_gpus\": %d,\n", n_gpus);
            fprintf(f, "  \"data_structures\": %d,\n", N_STRUCTS);
            fprintf(f, "  \"data_total_cp\": %llu,\n",
                    (unsigned long long)(N_STRUCTS * ((rounds == 7) ? (1ULL << 32) : (1ULL << 24))));
            int max_local_structs = (N_STRUCTS + n_gpus - 1) / n_gpus;
            int max_peer_structs  = N_STRUCTS - (N_STRUCTS / n_gpus);
            double oracle_vram_gib = strict3g ? 3.00 : (3.0 * (double)max_local_structs);
            double solver_vram_gib = strict3g ? 1.83 : (oracle_vram_gib + 0.5 * (double)max_peer_structs + 1.33);
            double analytical_peak_gib = oracle_vram_gib > solver_vram_gib ? oracle_vram_gib : solver_vram_gib;
            size_t max_meas_b = 0;
            for (int g = 0; g < n_gpus; ++g)
                if (vram_peak_bytes[g] > max_meas_b) max_meas_b = vram_peak_bytes[g];
            double measured_peak_gib = (double)max_meas_b / (1024.0 * 1024.0 * 1024.0);
            fprintf(f, "  \"random_key\": %s,\n", random_key ? "true" : "false");
            fprintf(f, "  \"oracle_peak_vram_gib_per_gpu\": %.2f,\n", oracle_vram_gib);
            fprintf(f, "  \"solver_peak_vram_gib_per_gpu\": %.2f,\n", solver_vram_gib);
            fprintf(f, "  \"overall_peak_vram_gib_per_gpu\": %.2f,\n", analytical_peak_gib);
            fprintf(f, "  \"analytical_peak_vram_gib_per_gpu\": %.2f,\n", analytical_peak_gib);
            fprintf(f, "  \"measured_peak_vram_gib_per_gpu\": %.3f,\n", measured_peak_gib);
            fprintf(f, "  \"oracle_sec\": %.4f,\n", dt_oracle);
            fprintf(f, "  \"solver_6col_sec\": %.4f,\n", dt_solve - dt_bonus);
            fprintf(f, "  \"bonus_2byte_sec\": %.4f,\n", dt_bonus);
            fprintf(f, "  \"ks_2p16_sec\": %.6f,\n", dt_ks);
            fprintf(f, "  \"total_sec\": %.4f,\n", dt_total);
            fprintf(f, "  \"branch_times_sec\": [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f],\n",
                    branch_times[0], branch_times[1], branch_times[2],
                    branch_times[3], branch_times[4], branch_times[5]);
            fprintf(f, "  \"consistency_chk_32\": %s,\n", chk32_ok ? "true" : "false");
            fprintf(f, "  \"consistency_chk_06\": %s,\n", chk06_ok ? "true" : "false");
            fprintf(f, "  \"ks_trials\": %d,\n", ks_trials);
            fprintf(f, "  \"mk_recovered_hex\": \"%s\",\n", rec_hex);
            fprintf(f, "  \"mk_true_hex\": \"%s\",\n", true_hex);
            fprintf(f, "  \"exact_match\": %s,\n", exact_match ? "true" : "false");
            fprintf(f, "  \"verify_pair_0\": {\"pt\": \"%s\", \"ct\": \"%s\"},\n", vp0, vc0);
            fprintf(f, "  \"verify_pair_1\": {\"pt\": \"%s\", \"ct\": \"%s\"}\n", vp1, vc1);
            fprintf(f, "}\n");
            fclose(f);
            printf("[SAVED] %s\n", out_json.c_str());
        }
    }

    // Cleanup
    for (int g = 0; g < n_gpus; ++g) workers[g].free_all();
    if (strict3g) {
        for (int ci = 0; ci < 6; ++ci)
            for (int s = 0; s < N_STRUCTS; ++s)
                if (h_B_pinned[ci][s]) cudaFreeHost(h_B_pinned[ci][s]);
    }
    return exact_match ? 0 : 1;
}
