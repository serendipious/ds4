/* Each subgroup owns one output row. Sharing one weight decode across four
 * tokens preserves the per-token accumulation order and amortizes the IQ2
 * codebook lookups. The trailing 1–3 tokens use independent scalar groups. */
#ifdef __METAL_VERSION__
#define ERGO_DEVICE device
#define ERGO_SHARED threadgroup
#define ERGO_INLINE inline
#define ERGO_GRID ds4_metal_iq2xxs_grid
#define ERGO_SIGNS ds4_metal_ksigns_iq2xs
#define ERGO_HALF(bits) float(as_type<half>((ushort)(bits)))
#define ERGO_FLOAT(bits) as_type<float>((uint)(bits))
#else
#define ERGO_DEVICE
#define ERGO_SHARED
#define ERGO_INLINE static __device__ __forceinline__
#define ERGO_GRID cuda_iq2xxs_grid
#define ERGO_SIGNS cuda_ksigns_iq2xs
#define ERGO_HALF(bits) __half2float(__ushort_as_half((unsigned short)(bits)))
#define ERGO_FLOAT(bits) __uint_as_float((unsigned int)(bits))
#endif

/* One codebook lookup produces eight adjacent coefficients. Metal matrix
 * tiles are row-major. CUDA and HIP transpose into padded shared memory
 * so each group of lanes can read neighboring output rows together. */
template <unsigned STRIDE>
ERGO_INLINE void ergo_unpack_eight(ERGO_SHARED float *dst, ERGO_DEVICE const unsigned char *block,
                                   unsigned type, unsigned lane) {
    if (type == 16) {
        unsigned sub = lane / 4, entry = lane % 4;
        ERGO_DEVICE const unsigned short *q = (ERGO_DEVICE const unsigned short *)(block + 2 + 8 * sub);
        unsigned fields = q[2] | ((unsigned)q[3] << 16);
        uint64_t grid = ERGO_GRID[block[2 + 8 * sub + entry]];
        unsigned signs = ERGO_SIGNS[(fields >> (7 * entry)) & 127];
        float scale = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)block) * ((fields >> 28) + 0.5f) * 0.25f;
        for (unsigned j = 0; j < 8; j++) {
            float v = scale * ((grid >> (8 * j)) & 255);
            dst[j * STRIDE] = signs & (1u << j) ? -v : v;
        }
    } else {
        unsigned g = lane / 2, start = 16 + 32 * (g / 8) + 16 * (g % 2) + 8 * (lane % 2);
        unsigned shift = 2 * ((g / 2) % 4);
        float scale = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)(block + 80)) * (block[g] & 15);
        float bias = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)(block + 82)) * (block[g] >> 4);
        for (unsigned j = 0; j < 8; j++)
            dst[j * STRIDE] = scale * ((block[start + j] >> shift) & 3) - bias;
    }
}

ERGO_INLINE float ergo_dot_reduce(float sum) {
#ifdef __METAL_VERSION__
    return simd_sum(sum);
#else
    for (unsigned d = 16; d; d /= 2) {
#ifdef __HIPCC__
        sum += __shfl_down(sum, d, 32);
#else
        sum += __shfl_down_sync(0xffffffffu, sum, d);
#endif
    }
    return sum;
#endif
}

template <unsigned T>
ERGO_INLINE void ergo_dot(ERGO_DEVICE float *out, ERGO_DEVICE const unsigned char *row,
                          ERGO_DEVICE const float *x, unsigned type, unsigned width, unsigned rows,
                          unsigned lane) {
    float sum[T] = {};
    if (type == 30) {
        ERGO_DEVICE const unsigned short *w = (ERGO_DEVICE const unsigned short *)row;
        for (unsigned i = lane; i < width; i += 32) {
            float v = ERGO_FLOAT((unsigned)w[i] << 16);
            for (unsigned t = 0; t < T; t++)
                sum[t] += v * x[t * width + i];
        }
    } else if (type == 8) {
        unsigned part = lane % 4;
        unsigned nblk = width / 32;
        for (unsigned blk_idx = lane / 4; blk_idx < nblk; blk_idx += 8) {
            ERGO_DEVICE const unsigned char *blk = row + (size_t)blk_idx * 34;
            float d = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)blk);
            ERGO_DEVICE const signed char *qs = (ERGO_DEVICE const signed char *)(blk + 2 + part * 8);
            unsigned xoff = blk_idx * 32 + part * 8;
            float partial[T] = {};
            for (unsigned k = 0; k < 8; k++) {
                float q = (float)qs[k];
                for (unsigned t = 0; t < T; t++)
                    partial[t] += q * x[t * width + xoff + k];
            }
            for (unsigned t = 0; t < T; t++)
                sum[t] += partial[t] * d;
        }
    } else if (type == 3) {
        unsigned part = lane % 4;
        unsigned j0 = part * 4;
        unsigned nblk = width / 32;
        for (unsigned blk_idx = lane / 4; blk_idx < nblk; blk_idx += 8) {
            ERGO_DEVICE const unsigned char *blk = row + (size_t)blk_idx * 20;
            float d = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)blk);
            float m = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)(blk + 2));
            unsigned xoff0 = blk_idx * 32 + j0;
            unsigned xoff1 = xoff0 + 16;
            float partial_q[T] = {};
            float partial_x[T] = {};
            for (unsigned k = 0; k < 4; k++) {
                unsigned char b = blk[4 + j0 + k];
                float q0 = (float)(b & 0x0Fu);
                float q1 = (float)(b >> 4);
                for (unsigned t = 0; t < T; t++) {
                    float x0 = x[t * width + xoff0 + k];
                    float x1 = x[t * width + xoff1 + k];
                    partial_q[t] += q0 * x0 + q1 * x1;
                    partial_x[t] += x0 + x1;
                }
            }
            for (unsigned t = 0; t < T; t++)
                sum[t] += partial_q[t] * d + partial_x[t] * m;
        }
    } else if (type == 16) {
        unsigned sub = lane / 4, entry = lane % 4;
        for (unsigned base = 0; base < width; base += 256, row += 66) {
            ERGO_DEVICE const unsigned short *words = (ERGO_DEVICE const unsigned short *)(row + 2 + 8 * sub);
            unsigned fields = words[2] | ((unsigned)words[3] << 16);
            unsigned signs = ERGO_SIGNS[(fields >> (7 * entry)) & 127];
            uint64_t grid = ERGO_GRID[row[2 + 8 * sub + entry]];
            float partial[T] = {};
            for (unsigned k = 0; k < 8; k++) {
                float v = (float)((grid >> (8 * k)) & 255);
                if (signs & (1u << k))
                    v = -v;
                for (unsigned t = 0; t < T; t++)
                    partial[t] += v * x[t * width + base + lane * 8 + k];
            }
            float d =
                ERGO_HALF(*(ERGO_DEVICE const unsigned short *)row) * (0.5f + (float)(fields >> 28)) * 0.25f;
            for (unsigned t = 0; t < T; t++)
                sum[t] += partial[t] * d;
        }
    } else {
        unsigned group = lane / 2, offset = (lane % 2) * 8;
        unsigned q = 16 + 32 * (group / 8) + 16 * (group % 2) + offset;
        unsigned shift = 2 * ((group / 2) % 4);
        for (unsigned base = 0; base < width; base += 256, row += 84) {
            float scale = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)(row + 80)) * (row[group] & 15);
            float minval = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)(row + 82)) * (row[group] >> 4);
            for (unsigned k = 0; k < 8; k++) {
                float v = scale * ((row[q + k] >> shift) & 3) - minval;
                for (unsigned t = 0; t < T; t++)
                    sum[t] += v * x[t * width + base + lane * 8 + k];
            }
        }
    }
    for (unsigned t = 0; t < T; t++) {
        float value = ergo_dot_reduce(sum[t]);
        if (!lane)
            out[t * rows] = value;
    }
}

#ifdef __METAL_VERSION__
kernel void kernel_ergo_project(device float *out [[buffer(0)]],
                                device const unsigned char *weight [[buffer(1)]],
                                device const float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    unsigned row = group.x * 4 + simd;
    if (row < p[2])
        ergo_dot<1>(out + (ulong)group.y * p[2] + row, weight + (ulong)row * p[3], x + (ulong)group.y * p[1],
                    p[0], p[1], p[2], lane);
}

kernel void kernel_ergo_project4(device float *out [[buffer(0)]],
                                 device const unsigned char *weight [[buffer(1)]],
                                 device const float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    unsigned row = group.x * 4 + simd;
    if (row >= p[2])
        return;
    unsigned quads = p[5];
    unsigned token = group.y < quads ? group.y * 4 : group.y + 3 * quads;
    if (group.y < quads)
        ergo_dot<4>(out + (ulong)token * p[2] + row, weight + (ulong)row * p[3], x + (ulong)token * p[1],
                    p[0], p[1], p[2], lane);
    else
        ergo_dot<1>(out + (ulong)token * p[2] + row, weight + (ulong)row * p[3], x + (ulong)token * p[1],
                    p[0], p[1], p[2], lane);
}

kernel void kernel_ergo_project8(device float *out [[buffer(0)]],
                                 device const unsigned char *weight [[buffer(1)]],
                                 device const float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    unsigned row = group.x * 4 + simd;
    if (row >= p[2])
        return;
    unsigned octs = p[5];
    unsigned token = group.y < octs ? group.y * 8 : group.y + 7 * octs;
    if (group.y < octs)
        ergo_dot<8>(out + (ulong)token * p[2] + row, weight + (ulong)row * p[3], x + (ulong)token * p[1],
                    p[0], p[1], p[2], lane);
    else
        ergo_dot<1>(out + (ulong)token * p[2] + row, weight + (ulong)row * p[3], x + (ulong)token * p[1],
                    p[0], p[1], p[2], lane);
}

/* M4/Apple-Silicon hardware simdgroup_matrix tiled prefill kernel (BM=64, BN=32, BK=32).
 * Supports BF16 (30), Q8_0 (8), Q4_1 (3), IQ2_XXS (16), and Q2_K (10) without requiring M5 MPP. */
kernel void kernel_ergo_mm_simdgroup(device float *out [[buffer(0)]],
                                     device const unsigned char *weights [[buffer(1)]],
                                     device const float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr unsigned BM = 64, BN = 32, BK = 32;
    const unsigned type = p[0], width = p[1], rows = p[2], stride = p[3], batch = p[4];
    const unsigned row_base = group.x * BM;
    const unsigned tok_base = group.y * BN;
    const unsigned live_m = row_base < rows ? min(BM, rows - row_base) : 0;
    const unsigned live_n = tok_base < batch ? min(BN, batch - tok_base) : 0;
    if (!live_m || !live_n)
        return;

    threadgroup float sw[BM * BK];
    threadgroup float sx[BN * BK];

    simdgroup_float8x8 acc[4][2];
    for (unsigned ni = 0; ni < 4; ni++)
        for (unsigned mi = 0; mi < 2; mi++)
            acc[ni][mi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const unsigned row_s = simd * 16;

    for (unsigned k = 0; k < width; k += BK) {
        /* 1. Cooperatively unpack BM x BK weight tile into sw[r * 32 + kk] */
        if (type == 30) {
            unsigned r = tid >> 1;
            unsigned half_k = (tid & 1u) * 16u;
            threadgroup float *dst = sw + r * BK + half_k;
            if (r < live_m) {
                device const unsigned short *w =
                    (device const unsigned short *)(weights + (size_t)(row_base + r) * stride) + k + half_k;
                for (unsigned j = 0; j < 16; j++)
                    dst[j] = ERGO_FLOAT((unsigned)w[j] << 16);
            } else {
                for (unsigned j = 0; j < 16; j++)
                    dst[j] = 0.0f;
            }
        } else if (type == 8) {
            unsigned r = tid >> 1;
            unsigned half_k = (tid & 1u) * 16u;
            threadgroup float *dst = sw + r * BK + half_k;
            if (r < live_m) {
                device const unsigned char *blk =
                    weights + (size_t)(row_base + r) * stride + (size_t)(k >> 5) * 34u;
                float d = ERGO_HALF(*(device const unsigned short *)blk);
                device const signed char *qs = (device const signed char *)(blk + 2 + half_k);
                for (unsigned j = 0; j < 16; j++)
                    dst[j] = d * (float)qs[j];
            } else {
                for (unsigned j = 0; j < 16; j++)
                    dst[j] = 0.0f;
            }
        } else if (type == 3) {
            unsigned r = tid >> 1;
            unsigned hi = tid & 1u;
            threadgroup float *dst = sw + r * BK + hi * 16u;
            if (r < live_m) {
                device const unsigned char *blk =
                    weights + (size_t)(row_base + r) * stride + (size_t)(k >> 5) * 20u;
                float d = ERGO_HALF(*(device const unsigned short *)blk);
                float m = ERGO_HALF(*(device const unsigned short *)(blk + 2));
                device const unsigned char *qs = blk + 4;
                if (!hi) {
                    for (unsigned j = 0; j < 16; j++)
                        dst[j] = d * (float)(qs[j] & 0x0Fu) + m;
                } else {
                    for (unsigned j = 0; j < 16; j++)
                        dst[j] = d * (float)(qs[j] >> 4) + m;
                }
            } else {
                for (unsigned j = 0; j < 16; j++)
                    dst[j] = 0.0f;
            }
        } else {
            /* IQ2_XXS (16) or Q2_K (10): 256 groups of 8 elements */
            const unsigned block_size = type == 16 ? 66u : 84u;
            for (unsigned at = tid; at < (BM * BK) / 8; at += 128) {
                unsigned r = at >> 2;
                unsigned col = k + (at & 3u) * 8u;
                if (r < live_m) {
                    device const unsigned char *packed = weights + (size_t)(row_base + r) * stride;
                    ergo_unpack_eight<1>(sw + at * 8u, packed + (col / 256u) * block_size, type,
                                         (col / 8u) & 31u);
                } else {
                    for (unsigned j = 0; j < 8; j++)
                        sw[at * 8u + j] = 0.0f;
                }
            }
        }

        /* 2. Cooperatively load BN x BK activation tile into sx[t * 32 + kk] */
        for (unsigned at = tid; at < (BN * BK) / 4; at += 128) {
            unsigned t = at >> 3;
            unsigned col = (at & 7u) * 4u;
            threadgroup float *dst = sx + t * BK + col;
            if (t < live_n) {
                device const float *src = x + (size_t)(tok_base + t) * width + k + col;
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = src[3];
            } else {
                dst[0] = 0.0f;
                dst[1] = 0.0f;
                dst[2] = 0.0f;
                dst[3] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 3. Hardware simdgroup 8x8 MMA: Out[N,M] += X[N,K] * W[M,K]^T */
        for (unsigned kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 mw0, mw1;
            simdgroup_load(mw0, sw + (row_s + 0) * BK + kk, BK, ulong2(0, 0), true);
            simdgroup_load(mw1, sw + (row_s + 8) * BK + kk, BK, ulong2(0, 0), true);
            for (unsigned ni = 0; ni < 4; ni++) {
                simdgroup_float8x8 mx;
                simdgroup_load(mx, sx + (ni * 8) * BK + kk, BK, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc[ni][0], mx, mw0, acc[ni][0]);
                simdgroup_multiply_accumulate(acc[ni][1], mx, mw1, acc[ni][1]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* 4. Store accumulators (direct when full tile, staged through sw on boundary) */
    if (live_m == BM && live_n == BN) {
        for (unsigned ni = 0; ni < 4; ni++) {
            simdgroup_store(acc[ni][0], out + (size_t)(tok_base + ni * 8) * rows + row_base + row_s, rows);
            simdgroup_store(acc[ni][1], out + (size_t)(tok_base + ni * 8) * rows + row_base + row_s + 8, rows);
        }
    } else {
        /* Reuse sw[32 * 64] as output staging buffer (2048 floats = BM * BN) */
        for (unsigned ni = 0; ni < 4; ni++) {
            simdgroup_store(acc[ni][0], sw + (ni * 8) * BM + row_s, BM);
            simdgroup_store(acc[ni][1], sw + (ni * 8) * BM + row_s + 8, BM);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (unsigned idx = tid; idx < live_n * live_m; idx += 128) {
            unsigned t = idx / live_m;
            unsigned r = idx % live_m;
            out[(size_t)(tok_base + t) * rows + row_base + r] = sw[t * BM + r];
        }
    }
}
#else
static __global__ void kernel_ergo_project(float *out, const unsigned char *weight, const float *x,
                                           unsigned type, unsigned width, unsigned rows, unsigned stride) {
    unsigned lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row < rows)
        ergo_dot<1>(out + (size_t)blockIdx.y * rows + row, weight + (size_t)row * stride,
                    x + (size_t)blockIdx.y * width, type, width, rows, lane);
}
#ifndef __HIPCC__
static __global__ void kernel_ergo_project4(float *out, const unsigned char *weight, const float *x,
                                            unsigned type, unsigned width, unsigned rows, unsigned stride,
                                            unsigned quads) {
    unsigned lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows)
        return;
    unsigned token = blockIdx.y < quads ? blockIdx.y * 4 : blockIdx.y + 3 * quads;
    if (blockIdx.y < quads)
        ergo_dot<4>(out + (size_t)token * rows + row, weight + (size_t)row * stride,
                    x + (size_t)token * width, type, width, rows, lane);
    else
        ergo_dot<1>(out + (size_t)token * rows + row, weight + (size_t)row * stride,
                    x + (size_t)token * width, type, width, rows, lane);
}
#endif
/* Each block shares a 32-row weight tile across 16 or 32 routed tokens.
 * Decode directly to F32. Only the valid token tail is written. */
template <unsigned TYPE, unsigned T>
static __global__ void ergo_tiled_projection(float *out, const unsigned char *weights, const float *x,
                                             unsigned width, unsigned rows, unsigned batch) {
    constexpr unsigned R = 32, K = 32;
    __shared__ float wtile[K * (R + 1)], xtile[T][K];
    float sum[T / 8][2] = {};
    unsigned tid = threadIdx.x, r = tid / 4, entry = tid % 4;
    unsigned row_base = blockIdx.x * R, token_base = blockIdx.y * T;
    const unsigned stride = width / 256 * (TYPE == 16 ? 66 : 84);
    const unsigned char *row = weights + (size_t)(row_base + r) * stride;
    for (unsigned k = 0; k < width; k += K) {
        const unsigned char *block = row + (k / 256) * (TYPE == 16 ? 66 : 84);
        ergo_unpack_eight<R + 1>(wtile + entry * 8 * (R + 1) + r, block, TYPE, (k % 256) / 8 + entry);
        for (unsigned i = tid; i < T * K; i += 128) {
            unsigned t = token_base + i / K;
            xtile[i / K][i % K] = t < batch ? x[(size_t)t * width + k + i % K] : 0;
        }
        __syncthreads();
#pragma unroll
        for (unsigned j = 0; j < K; j++) {
            float a = wtile[j * (R + 1) + tid % 16], b = wtile[j * (R + 1) + tid % 16 + 16];
#pragma unroll
            for (unsigned q = 0; q < T / 8; q++) {
                float v = xtile[q * 8 + tid / 16][j];
                sum[q][0] = fmaf(a, v, sum[q][0]);
                sum[q][1] = fmaf(b, v, sum[q][1]);
            }
        }
        __syncthreads();
    }
    for (unsigned q = 0; q < T / 8; q++) {
        unsigned t = token_base + q * 8 + tid / 16;
        if (t < batch) {
            out[(size_t)t * rows + row_base + tid % 16] = sum[q][0];
            out[(size_t)t * rows + row_base + tid % 16 + 16] = sum[q][1];
        }
    }
}
#endif
#undef ERGO_DEVICE
#undef ERGO_SHARED
#undef ERGO_INLINE
#undef ERGO_GRID
#undef ERGO_SIGNS
#undef ERGO_HALF
#undef ERGO_FLOAT

#ifdef __METAL_VERSION__
/* Keep these values in the same order as ds4_ergo_op in ds4_ergo_gpu.h. */
enum ds4_ergo_op { ERGO_NORM, ERGO_MIX, ERGO_RELU2, ERGO_GATHER, ERGO_ROUTE, ERGO_SUM, ERGO_PREP, ERGO_ATTN };
struct ds4_ergo_args {
    uint op, dim, rows, heads, kv_heads, head_dim, pos, cap, window, used, expert;
    float eps, theta;
};
#define ERGO_PTR device
#define ERGO_FN inline
#define ERGO_REDUCE(x) simd_sum(x)
#define ERGO_BF(x)                                                                                           \
    as_type<float>((as_type<uint>(x) + 0x7fffu + ((as_type<uint>(x) >> 16) & 1u)) & 0xffff0000u)
#define ERGO_TO_BF16_U16(x)                                                                                  \
    ((unsigned short)((as_type<uint>(x) + 0x7fffu + ((as_type<uint>(x) >> 16) & 1u)) >> 16))
#define ERGO_FROM_BF16_U16(h) as_type<float>((uint)(h) << 16)
#define ERGO_RSQRT(x) rsqrt(x)
#define ERGO_ROW_PARAMS                                                                                      \
    constant ds4_ergo_args &p, device float *out, device float *aux, device const float *x,                  \
        device const float *w, device const float *v, device const int *map
#else
#define ERGO_PTR
#define ERGO_FN static __device__ __forceinline__
#define ERGO_BF(x)                                                                                           \
    __uint_as_float((__float_as_uint(x) + 0x7fffu + ((__float_as_uint(x) >> 16) & 1u)) & 0xffff0000u)
#define ERGO_TO_BF16_U16(x)                                                                                  \
    ((unsigned short)((__float_as_uint(x) + 0x7fffu + ((__float_as_uint(x) >> 16) & 1u)) >> 16))
#define ERGO_FROM_BF16_U16(h) __uint_as_float((unsigned int)(h) << 16)
#define ERGO_RSQRT(x) rsqrtf(x)
#define ERGO_ROW_PARAMS                                                                                      \
    const ds4_ergo_args &p, float *out, float *aux, const float *x, const float *w, const float *v,          \
        const int *map
ERGO_FN float ergo_sum32(float x) {
    for (unsigned d = 16; d; d /= 2) {
#ifdef __HIPCC__
        x += __shfl_xor(x, d, 32);
#else
        x += __shfl_xor_sync(0xffffffffu, x, d);
#endif
    }
    return x;
}
#define ERGO_REDUCE(x) ergo_sum32(x)
#endif

ERGO_FN float ergo_bf(float x) { return ERGO_BF(x); }

/* Ops 0..5 operate on residual or expert rows. Preserve the released BF16
 * boundaries, especially each expert's output norm before weighted reduction.
 * Residual accumulation, probabilities and vocabulary logits stay in F32. */
ERGO_FN void ergo_row(ERGO_ROW_PARAMS, unsigned row, unsigned lane) {
    unsigned dim = p.dim;
    size_t off = (size_t)row * dim;
    if (p.op == ERGO_NORM || p.op == ERGO_MIX || p.op == ERGO_ROUTE) {
        float sum = 0;
        for (unsigned i = lane; i < dim; i += 32) {
            float a = x[off + i];
            if (p.op == ERGO_MIX || p.op == ERGO_ROUTE || p.used)
                a = ergo_bf(a);
            sum += a * a;
        }
        float inv = ERGO_RSQRT(ERGO_REDUCE(sum) / dim + p.eps);
        size_t scale = p.op == ERGO_ROUTE ? (size_t)p.expert * dim : 0;
        for (unsigned i = lane; i < dim; i += 32) {
            float a = x[off + i];
            float norm = (p.op == ERGO_NORM && !p.used ? a : ergo_bf(a)) * inv * w[scale + i];
            if (p.op == ERGO_MIX) {
                float g = v[i], branch = 1.f / (1.f + exp(-g));
                out[off + i] = norm * branch + aux[off + i] * sqrt((1.f + branch) / (1.f + exp(g)));
            } else if (p.op == ERGO_ROUTE) {
                unsigned route = map[2 * row + 1];
                out[(size_t)route * dim + i] = ergo_bf(norm) * v[route];
            } else
                out[off + i] = ergo_bf(norm);
        }
    } else if (p.op == ERGO_RELU2 || p.op == ERGO_GATHER || p.op == ERGO_SUM) {
        for (unsigned i = lane; i < dim; i += 32) {
            if (p.op == ERGO_RELU2) {
                float a = fmax(ergo_bf(x[off + i]), 0.f);
                out[off + i] = ergo_bf(a * a);
            } else if (p.op == ERGO_GATHER) {
                out[off + i] = x[(size_t)map[2 * row] * dim + i];
            } else {
                float sum = 0;
                for (unsigned s = 0; s < p.used; s++)
                    sum += x[(off * p.used) + (size_t)s * dim + i];
                out[off + i] = ergo_bf(ergo_bf(sum) + v[off + i]);
            }
        }
    } else if (p.op == ERGO_PREP) {
        unsigned heads = p.heads + 2 * p.kv_heads, token = row / heads, h = row % heads;
        unsigned d = p.head_dim, pos = p.pos + token;
        size_t src = (size_t)row * d;
        bool key = h >= p.heads && h < p.heads + p.kv_heads;
        bool value = h >= p.heads + p.kv_heads;
        unsigned kh = h < p.heads ? 0 : (h - p.heads) % p.kv_heads;
        size_t cached = (((size_t)value * p.cap + (pos % p.cap)) * p.kv_heads + kh) * d;
        ERGO_PTR unsigned short *kv_u16 = (ERGO_PTR unsigned short *)aux;
        if (value) {
            for (unsigned i = lane; i < d; i += 32)
                kv_u16[cached + i] = ERGO_TO_BF16_U16(x[src + i]);
            return;
        }
        float sum = 0;
        for (unsigned i = lane; i < d; i += 32) {
            float a = ergo_bf(x[src + i]);
            sum += a * a;
        }
        float inv = ERGO_RSQRT(ERGO_REDUCE(sum) / d + p.eps);
        ERGO_PTR const float *scale = key ? v : w;
        ERGO_PTR float *dest_f = out + ((size_t)token * p.heads + h) * d;
        ERGO_PTR unsigned short *dest_k = kv_u16 + cached;
        for (unsigned i = lane; i < d / 2; i += 32) {
            float a = ergo_bf(ergo_bf(x[src + 2 * i]) * inv * scale[2 * i]);
            float b = ergo_bf(ergo_bf(x[src + 2 * i + 1]) * inv * scale[2 * i + 1]);
            float oa, ob;
            if (p.window) {
                ERGO_PTR const float *cs = (ERGO_PTR const float *)map + (size_t)token * d + 2 * i;
                float c = cs[0], s = cs[1];
                oa = ergo_bf(a * c - b * s);
                ob = ergo_bf(b * c + a * s);
            } else {
                oa = a;
                ob = b;
            }
            if (key) {
                dest_k[2 * i] = ERGO_TO_BF16_U16(oa);
                dest_k[2 * i + 1] = ERGO_TO_BF16_U16(ob);
            } else {
                dest_f[2 * i] = oa;
                dest_f[2 * i + 1] = ob;
            }
        }
    } else {
        unsigned token = row / p.heads, h = row % p.heads, d = p.head_dim, pos = p.pos + token;
        unsigned kh = h / (p.heads / p.kv_heads),
                 first = p.window && pos + 1 > p.window ? pos + 1 - p.window : 0;
        size_t qoff = (size_t)row * d, span = (size_t)p.cap * p.kv_heads * d;
        ERGO_PTR const unsigned short *kv_u16 = (ERGO_PTR const unsigned short *)aux;
        float acc[4] = {0, 0, 0, 0}, q[4] = {0, 0, 0, 0}, denom = 0, maximum = -1.e30f;
        for (unsigned i = lane; i < d; i += 32)
            q[i / 32] = x[qoff + i];
        for (unsigned j = first; j <= pos; j++) {
            size_t k = ((size_t)(j % p.cap) * p.kv_heads + kh) * d;
            float dot = 0;
            for (unsigned i = lane; i < d; i += 32)
                dot += q[i / 32] * ERGO_FROM_BF16_U16(kv_u16[k + i]);
            float score = ERGO_REDUCE(dot) * ERGO_RSQRT((float)d);
            float next = fmax(maximum, score), a = exp(maximum - next), b = exp(score - next);
            denom = denom * a + b;
            for (unsigned i = lane; i < d; i += 32)
                acc[i / 32] = acc[i / 32] * a + b * ERGO_FROM_BF16_U16(kv_u16[span + k + i]);
            maximum = next;
        }
        for (unsigned i = lane; i < d; i += 32)
            out[qoff + i] = ergo_bf(acc[i / 32] / denom);
    }
}

#ifdef __METAL_VERSION__
kernel void kernel_ergo_rows(constant ds4_ergo_args &p [[buffer(0)]], device float *out [[buffer(1)]],
                             device float *aux [[buffer(2)]], device const float *x [[buffer(3)]],
                             device const float *w [[buffer(4)]], device const float *v [[buffer(5)]],
                             device const int *map [[buffer(6)]], uint group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row = group * 4 + simd;
    if (row < p.rows)
        ergo_row(p, out, aux, x, w, v, map, row, lane);
}
#else
static __global__ void kernel_ergo_rows(ds4_ergo_args p, float *out, float *aux, const float *x,
                                        const float *w, const float *v, const int *map) {
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row < p.rows)
        ergo_row(p, out, aux, x, w, v, map, row, threadIdx.x % 32);
}
#endif
#undef ERGO_PTR
#undef ERGO_FN
#undef ERGO_REDUCE
#undef ERGO_BF
#undef ERGO_TO_BF16_U16
#undef ERGO_FROM_BF16_U16
#undef ERGO_RSQRT
#undef ERGO_ROW_PARAMS

#if defined(__METAL_VERSION__) && defined(DS4_METAL_HAS_TENSOR)
/* A 32-token tile consumes 64 resident weight rows at once. Keep both
 * operands in BF16 and the accumulator in F32, including large ReLU² values. */
kernel void kernel_ergo_bf16_mm(device float *out [[buffer(0)]], device bfloat *weights [[buffer(1)]],
                                device const float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    constexpr int M = 64, N = 32, K = 32;
    int width = p[1], rows = p[2], batch = p[4];
    int row = group.x * M, token = group.y * N, live = min(N, batch - token);
    threadgroup bfloat activation[N * K];
    auto a = tensor(activation, dextents<int32_t, 2>(K, N));
    auto w = tensor(weights + (size_t)row * width, dextents<int32_t, 2>(width, M));
    matmul2d<matmul2d_descriptor(N, M, K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>>
        mm;
    auto acc = mm.template get_destination_cooperative_tensor<decltype(a), decltype(w), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++)
        if (acc.is_valid_element(i))
            acc[i] = 0;
    for (int k = 0; k < width; k += K) {
        for (int at = tid; at < N * K; at += 128) {
            int t = at / K;
            activation[at] = t < live ? bfloat(x[(size_t)(token + t) * width + k + at % K]) : bfloat(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tile = w.slice(k, 0);
        mm.run(a, tile, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto dest =
        tensor(out + (size_t)token * rows + row, dextents<int32_t, 2>(M, live), array<int, 2>({1, rows}));
    acc.store(dest);
}

/* Decode 64 rows of packed weights once for up to 32 tokens. The input
 * tensor view bounds the last tile. Both operands and the sum are F32. */
kernel void kernel_ergo_quant_mm(device float *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                 device float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    constexpr int M = 64, N = 32, K = 32;
    int width = p[1], rows = p[2], batch = p[4], stride = p[3];
    int row = group.x * M, token = group.y * N, live = min(N, batch - token);
    threadgroup float tile[M * K];
    auto a = tensor(x + (size_t)token * width, dextents<int32_t, 2>(width, live));
    auto w = tensor(tile, dextents<int32_t, 2>(K, M));
    matmul2d<matmul2d_descriptor(N, M, K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>>
        mm;
    auto acc = mm.template get_destination_cooperative_tensor<decltype(a), decltype(w), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++)
        if (acc.is_valid_element(i))
            acc[i] = 0;
    for (int k = 0; k < width; k += K) {
        for (unsigned at = tid; at < M * K / 8; at += 128) {
            unsigned r = at / (K / 8), col = k + (at % (K / 8)) * 8, lane = (col / 8) % 32;
            device const uchar *packed = weights + (size_t)(row + r) * stride;
            unsigned block_size = p[0] == 16 ? 66 : 84;
            ergo_unpack_eight<1>(tile + at * 8, packed + (col / 256) * block_size, p[0], lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto current = a.slice(k, 0);
        mm.run(current, w, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto dest =
        tensor(out + (size_t)token * rows + row, dextents<int32_t, 2>(M, live), array<int, 2>({1, rows}));
    acc.store(dest);
}
#endif
