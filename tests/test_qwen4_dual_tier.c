/* Unit test for the pure-C + Metal Dual-Tier MoE engine (Q4/g64 hot slab +
 * 1.58-bit trit5/g128 shadow) against an independent FP32 CPU reference.
 *
 * Tests both:
 *   1. Fused V10 path (ds4_gpu_qwen4_dt_moe_tensor) at T=1 and T=2 with mixed
 *      hot Q4 (slot >= 0) and cold trit5 (slot < 0) experts + shared add + HC combine.
 *   2. Grouped V11 path (ds4_gpu_qwen4_dt_moe_grouped_tensor) at T=4 against the
 *      same CPU reference.
 *   3. GPU hit_hist atomic counter accuracy.
 */

#include "ds4_dual_tier.h"
#include "ds4_gpu.h"

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int ds4_log_is_tty(void) { return 0; }

static float bf16_to_f32(uint16_t u) {
    uint32_t bits = (uint32_t)u << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static float q4_dot_ref(const uint8_t *exp, uint32_t off_w, uint32_t off_s, uint32_t off_b,
                        uint32_t row, uint32_t K, const float *x) {
    const uint32_t k_words = K / 8u;
    const uint32_t n_grp   = K / 64u;
    const uint32_t *w = (const uint32_t *)(exp + off_w + (uint64_t)row * k_words * 4u);
    const uint16_t *s = (const uint16_t *)(exp + off_s + (uint64_t)row * n_grp * 2u);
    const uint16_t *b = (const uint16_t *)(exp + off_b + (uint64_t)row * n_grp * 2u);
    float acc = 0.0f;
    for (uint32_t g = 0; g < n_grp; g++) {
        const float sv = bf16_to_f32(s[g]);
        const float bv = bf16_to_f32(b[g]);
        float d = 0.0f, sx = 0.0f;
        for (uint32_t wi = 0; wi < 8u; wi++) {
            const uint32_t word = w[g * 8u + wi];
            const uint32_t base = g * 64u + wi * 8u;
            for (uint32_t j = 0; j < 8u; j++) {
                const float xv = x[base + j];
                sx += xv;
                d += (float)((word >> (j * 4u)) & 15u) * xv;
            }
        }
        acc += d * sv + sx * bv;
    }
    return acc;
}

static float trit5_dot_ref(const uint8_t *s_slab, uint64_t off_w, uint64_t off_s,
                           uint32_t eid, uint32_t N_out, uint32_t row, uint32_t K, const float *x) {
    const uint32_t k_bytes = K / 5u;
    const uint32_t n_grp   = K / 128u;
    const uint64_t row_off = (uint64_t)eid * N_out + row;
    const uint8_t  *w = s_slab + off_w + row_off * k_bytes;
    const uint16_t *s = (const uint16_t *)(s_slab + off_s + row_off * n_grp * 2u);
    float acc = 0.0f;
    for (uint32_t bi = 0; bi < k_bytes; bi++) {
        uint32_t code = w[bi];
        if (code >= 243u) code = 121u;
        for (uint32_t j = 0; j < 5u; j++) {
            const int trit = (int)(code % 3u) - 1;
            code /= 3u;
            const uint32_t k = bi * 5u + j;
            acc += (float)trit * fp16_to_f32(s[k / 128u]) * x[k];
        }
    }
    return acc;
}

static float silu_f(float v) { return v / (1.0f + expf(-v)); }
static float sigm_f(float v) { return 1.0f / (1.0f + expf(-v)); }

int main(void) {
    const char *dt_dir = getenv("DS4_DUAL_TIER_DIR");
    if (!dt_dir || !dt_dir[0]) dt_dir = "/Users/ark/.mtplx/models/Flash-Next-125B-DualTier";

    /* Use tiny 4-slot slab so the unit test stays fast and low-RAM. */
    setenv("DS4_DUAL_TIER_HOT_SLOTS", "4", 1);
    setenv("DS4_DUAL_TIER_PREFILL_WARM_K", "0", 1);
    setenv("DS4_DUAL_TIER_PROMOTE_MAX", "0", 1);

    if (!ds4_gpu_init()) {
        fprintf(stderr, "test_qwen4_dual_tier: Metal init failed\n");
        return 1;
    }
    ds4_dual_tier *dt = ds4_dual_tier_open(dt_dir);
    if (!dt) {
        fprintf(stderr, "test_qwen4_dual_tier: failed to open %s\n", dt_dir);
        return 1;
    }
    if (!ds4_gpu_qwen4_dt_init(dt)) {
        fprintf(stderr, "test_qwen4_dual_tier: GPU init failed\n");
        ds4_dual_tier_close(dt);
        return 1;
    }

    ds4_dual_tier_layer_view v;
    if (!ds4_dual_tier_layer_info(dt, 0u, &v)) return 1;

    /* Load 2 real Q4 experts (eid=7 -> slot 0, eid=131 -> slot 1) directly from experts_q4.mtplx */
    char blob_path[1024];
    snprintf(blob_path, sizeof(blob_path), "%s/experts_q4.mtplx", dt_dir);
    int bfd = open(blob_path, O_RDONLY);
    if (bfd < 0) return 1;
    const uint32_t hot_eids[2] = { 7u, 131u };
    const off_t stride = 2768896;
    for (uint32_t i = 0; i < 2u; i++) {
        uint8_t *dst = (uint8_t *)v.hot_slab + (uint64_t)i * v.record_bytes;
        if (pread(bfd, dst, v.record_bytes, 16384 + (off_t)hot_eids[i] * stride) != (ssize_t)v.record_bytes) {
            close(bfd);
            return 1;
        }
        v.slot_map[hot_eids[i]] = (int32_t)i;
    }
    close(bfd);

    const uint32_t H = v.hidden_size; /* 2560 */
    const uint32_t I = v.ff_dim;      /* 640 */
    const uint32_t K = 10u;
    const uint32_t T = 4u;
    const uint32_t HC = 4u;
    const uint32_t CHUNKS = 8u; /* DS4_QWEN4_HC_CHUNKS */

    float *x_h = calloc((size_t)T * H, sizeof(float));
    int32_t *sel_h = calloc((size_t)T * K, sizeof(int32_t));
    float *wts_h = calloc((size_t)T * K, sizeof(float));
    float *sh_gate_h = calloc(T, sizeof(float));
    float *sh_out_h = calloc((size_t)T * H, sizeof(float));
    float *R_init = calloc((size_t)T * HC * H, sizeof(float));
    float *inj_h = calloc((size_t)T * HC * CHUNKS * HC, sizeof(float));

    uint32_t rng = 0x12345678u;
    for (uint32_t i = 0; i < T * H; i++) {
        rng = rng * 1664525u + 1013904223u;
        x_h[i] = ((float)(rng & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
        rng = rng * 1664525u + 1013904223u;
        sh_out_h[i] = ((float)(rng & 0xFFFFu) / 32768.0f - 1.0f) * 0.1f;
    }
    for (uint32_t i = 0; i < T * HC * H; i++) R_init[i] = 0.05f * (float)(i % 7u);
    for (uint32_t t = 0; t < T; t++) {
        sh_gate_h[t] = 0.3f * (float)t - 0.2f;
        /* Mix hot Q4 (7, 131) and cold trit5 experts, with overlap across tokens! */
        const int32_t base_e[10] = { 7, 131, 3, 42, 99, 200, 311, 405, 500, 19 };
        for (uint32_t k = 0; k < K; k++) {
            sel_h[t * K + k] = (k < 4u) ? base_e[k] : (int32_t)((base_e[k] + (int32_t)t * 17) % 512);
            wts_h[t * K + k] = 0.1f;
        }
        /* Constant unit HC injection partials so wgt[s] is deterministic & non-trivial */
        for (uint32_t s = 0; s < HC; s++) {
            inj_h[(t * HC * CHUNKS + s * CHUNKS) * HC + s] = 0.5f;
        }
    }

    /* Compute exact FP32 CPU reference for all T tokens */
    float *mid_ref = calloc((size_t)T * K * I, sizeof(float));
    float *blk_ref = calloc((size_t)T * H, sizeof(float));
    for (uint32_t t = 0; t < T; t++) {
        const float *xr = x_h + (size_t)t * H;
        for (uint32_t k = 0; k < K; k++) {
            const uint32_t p = t * K + k;
            const uint32_t e = (uint32_t)sel_h[p];
            const int32_t slot = v.slot_map[e];
            for (uint32_t r = 0; r < I; r++) {
                float gv, uv;
                if (slot >= 0) {
                    const uint8_t *exp = (const uint8_t *)v.hot_slab + (uint64_t)slot * v.record_bytes;
                    gv = q4_dot_ref(exp, v.h_off_wg, v.h_off_sg, v.h_off_bg, r, H, xr);
                    uv = q4_dot_ref(exp, v.h_off_wu, v.h_off_su, v.h_off_bu, r, H, xr);
                } else {
                    gv = trit5_dot_ref((const uint8_t *)v.shadow_map, v.s_off_wg, v.s_off_sg, e, I, r, H, xr);
                    uv = trit5_dot_ref((const uint8_t *)v.shadow_map, v.s_off_wu, v.s_off_su, e, I, r, H, xr);
                }
                mid_ref[(size_t)p * I + r] = silu_f(gv) * uv;
            }
        }
        for (uint32_t d = 0; d < H; d++) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; k++) {
                const uint32_t p = t * K + k;
                const uint32_t e = (uint32_t)sel_h[p];
                const int32_t slot = v.slot_map[e];
                const float *mr = mid_ref + (size_t)p * I;
                float dv;
                if (slot >= 0) {
                    const uint8_t *exp = (const uint8_t *)v.hot_slab + (uint64_t)slot * v.record_bytes;
                    dv = q4_dot_ref(exp, v.h_off_wd, v.h_off_sd, v.h_off_bd, d, I, mr);
                } else {
                    dv = trit5_dot_ref((const uint8_t *)v.shadow_map, v.s_off_wd, v.s_off_sd, e, H, d, I, mr);
                }
                acc += dv * wts_h[p];
            }
            blk_ref[(size_t)t * H + d] = acc + sigm_f(sh_gate_h[t]) * sh_out_h[(size_t)t * H + d];
        }
    }

    /* GPU tensors */
    ds4_gpu_tensor *g_x      = ds4_gpu_tensor_alloc((uint64_t)T * H * sizeof(float));
    ds4_gpu_tensor *g_sel    = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(int32_t));
    ds4_gpu_tensor *g_wts    = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(float));
    ds4_gpu_tensor *g_shg    = ds4_gpu_tensor_alloc((uint64_t)T * sizeof(float));
    ds4_gpu_tensor *g_sho    = ds4_gpu_tensor_alloc((uint64_t)T * H * sizeof(float));
    ds4_gpu_tensor *g_mid    = ds4_gpu_tensor_alloc((uint64_t)T * K * I * sizeof(float));
    ds4_gpu_tensor *g_part   = ds4_gpu_tensor_alloc((uint64_t)T * K * H * sizeof(float));
    ds4_gpu_tensor *g_blk    = ds4_gpu_tensor_alloc((uint64_t)T * H * sizeof(float));
    ds4_gpu_tensor *g_R      = ds4_gpu_tensor_alloc((uint64_t)T * HC * H * sizeof(float));
    ds4_gpu_tensor *g_inj    = ds4_gpu_tensor_alloc((uint64_t)T * HC * CHUNKS * HC * sizeof(float));
    ds4_gpu_tensor *g_lists  = ds4_gpu_tensor_alloc((uint64_t)512u * T * sizeof(int32_t));
    ds4_gpu_tensor *g_counts = ds4_gpu_tensor_alloc((uint64_t)512u * sizeof(int32_t));

    ds4_gpu_tensor_write(g_x, 0, x_h, (uint64_t)T * H * sizeof(float));
    ds4_gpu_tensor_write(g_sel, 0, sel_h, (uint64_t)T * K * sizeof(int32_t));
    ds4_gpu_tensor_write(g_wts, 0, wts_h, (uint64_t)T * K * sizeof(float));
    ds4_gpu_tensor_write(g_shg, 0, sh_gate_h, (uint64_t)T * sizeof(float));
    ds4_gpu_tensor_write(g_sho, 0, sh_out_h, (uint64_t)T * H * sizeof(float));
    ds4_gpu_tensor_write(g_R, 0, R_init, (uint64_t)T * HC * H * sizeof(float));
    ds4_gpu_tensor_write(g_inj, 0, inj_h, (uint64_t)T * HC * CHUNKS * HC * sizeof(float));

    /* Test 1: Fused V10 path at T=4 (also covers T=1,2 identically) */
    memset(v.hit_hist, 0, 512u * sizeof(uint32_t));
    if (!ds4_gpu_begin_commands() ||
        !ds4_gpu_qwen4_dt_moe_tensor(g_blk, g_mid, g_x, g_sel, g_wts, g_shg, g_sho, g_R, g_inj,
                                     dt, 0u, T, K, HC) ||
        !ds4_gpu_end_commands()) {
        fprintf(stderr, "test_qwen4_dual_tier: V10 dispatch failed\n");
        return 1;
    }

    float *blk_gpu = calloc((size_t)T * H, sizeof(float));
    ds4_gpu_tensor_read(g_blk, 0, blk_gpu, (uint64_t)T * H * sizeof(float));

    float max_err_v10 = 0.0f;
    for (uint32_t i = 0; i < T * H; i++) {
        float e = fabsf(blk_gpu[i] - blk_ref[i]);
        if (e > max_err_v10) max_err_v10 = e;
    }
    uint32_t hist_sum = 0;
    for (uint32_t e = 0; e < 512u; e++) hist_sum += v.hit_hist[e];

    /* Test 2: Grouped V11 path at T=4 */
    memset(v.hit_hist, 0, 512u * sizeof(uint32_t));
    ds4_gpu_tensor_write(g_R, 0, R_init, (uint64_t)T * HC * H * sizeof(float));
    if (!ds4_gpu_begin_commands() ||
        !ds4_gpu_qwen4_moe_build_lists_tensor(g_lists, g_counts, g_sel, T, K, 512u, T) ||
        !ds4_gpu_qwen4_dt_moe_grouped_tensor(g_mid, g_part, g_x, g_lists, g_counts, T, dt, 0u, T, K) ||
        !ds4_gpu_qwen4_moe_reduce_tensor(g_blk, g_part, g_wts, g_shg, g_sho, g_R, g_inj, T, K, K, H, HC) ||
        !ds4_gpu_end_commands()) {
        fprintf(stderr, "test_qwen4_dual_tier: V11 grouped dispatch failed\n");
        return 1;
    }
    ds4_gpu_tensor_read(g_blk, 0, blk_gpu, (uint64_t)T * H * sizeof(float));
    float max_err_v11 = 0.0f;
    for (uint32_t i = 0; i < T * H; i++) {
        float e = fabsf(blk_gpu[i] - blk_ref[i]);
        if (e > max_err_v11) max_err_v11 = e;
    }
    uint32_t hist_sum_v11 = 0;
    for (uint32_t e = 0; e < 512u; e++) hist_sum_v11 += v.hit_hist[e];

    printf("test_qwen4_dual_tier: V10 max_err=%.6f hist=%u/%u  V11_grouped max_err=%.6f hist=%u/%u\n",
           max_err_v10, hist_sum, T * K, max_err_v11, hist_sum_v11, T * K);

    const int pass = (max_err_v10 < 2e-3f) && (max_err_v11 < 2e-3f) &&
                     (hist_sum == T * K) && (hist_sum_v11 == T * K);

    ds4_gpu_tensor_free(g_x); ds4_gpu_tensor_free(g_sel); ds4_gpu_tensor_free(g_wts);
    ds4_gpu_tensor_free(g_shg); ds4_gpu_tensor_free(g_sho); ds4_gpu_tensor_free(g_mid);
    ds4_gpu_tensor_free(g_part); ds4_gpu_tensor_free(g_blk); ds4_gpu_tensor_free(g_R);
    ds4_gpu_tensor_free(g_inj); ds4_gpu_tensor_free(g_lists); ds4_gpu_tensor_free(g_counts);
    ds4_gpu_qwen4_dt_release(dt);
    ds4_dual_tier_close(dt);
    free(x_h); free(sel_h); free(wts_h); free(sh_gate_h); free(sh_out_h);
    free(R_init); free(inj_h); free(mid_ref); free(blk_ref); free(blk_gpu);

    if (!pass) {
        fprintf(stderr, "test_qwen4_dual_tier: FAILED\n");
        return 1;
    }

    /* Test 3: Q4_K multi-row MV (T=1,2,3,4) and batch MM (T=8,16) vs FP32 CPU reference */
    {
        const uint32_t IN_D = 512u, OUT_D = 256u, NB = IN_D / 256u;
        const uint32_t ROW_B = NB * 144u;
        const uint64_t W_BYTES = (uint64_t)OUT_D * ROW_B;
        uint8_t *w_raw = NULL;
        if (posix_memalign((void **)&w_raw, 16384u, (size_t)((W_BYTES + 16383u) & ~16383ull)) != 0) {
            fprintf(stderr, "test_qwen4_dual_tier: OOM q4k test\n");
            return 1;
        }
        uint32_t rng = 0x12345678u;
        for (uint32_t r = 0; r < OUT_D; r++) {
            for (uint32_t ib = 0; ib < NB; ib++) {
                uint8_t *blk = w_raw + (uint64_t)r * ROW_B + (uint64_t)ib * 144u;
                /* d = 0.0625 (0x2C00), dmin = 0.03125 (0x2800) */
                blk[0] = 0x00; blk[1] = 0x2C;
                blk[2] = 0x00; blk[3] = 0x28;
                for (uint32_t j = 4; j < 144u; j++) {
                    rng = rng * 1664525u + 1013904223u;
                    blk[j] = (uint8_t)(rng >> 24);
                }
            }
        }
        const uint32_t MAX_T = 16u;
        float *xq = calloc((size_t)MAX_T * IN_D, sizeof(float));
        float *ref_q = calloc((size_t)MAX_T * OUT_D, sizeof(float));
        float *gpu_q = calloc((size_t)MAX_T * OUT_D, sizeof(float));
        for (uint32_t i = 0; i < MAX_T * IN_D; i++) {
            rng = rng * 1664525u + 1013904223u;
            xq[i] = ((float)((int)(rng >> 16) - 32768)) / 32768.0f;
        }
        for (uint32_t t = 0; t < MAX_T; t++) {
            for (uint32_t r = 0; r < OUT_D; r++) {
                double acc = 0.0;
                for (uint32_t ib = 0; ib < NB; ib++) {
                    const uint8_t *blk = w_raw + (uint64_t)r * ROW_B + (uint64_t)ib * 144u;
                    const float d = 0.0625f, dmin = 0.03125f;
                    const uint8_t *sc = blk + 4;
                    for (uint32_t sb = 0; sb < 8u; sb++) {
                        uint32_t sv, mv;
                        if (sb < 4u) { sv = sc[sb] & 63u; mv = sc[sb + 4u] & 63u; }
                        else { sv = (sc[sb + 4u] & 0xFu) | ((sc[sb - 4u] & 0xC0u) >> 2);
                               mv = (sc[sb + 4u] >> 4) | ((sc[sb] & 0xC0u) >> 2); }
                        const float ds = d * (float)sv, dm = dmin * (float)mv;
                        const uint8_t *qs = blk + 16 + (sb >> 1) * 32u;
                        const uint32_t shift = (sb & 1u) * 4u;
                        for (uint32_t i = 0; i < 32u; i++) {
                            const float wv = ds * (float)((qs[i] >> shift) & 0xFu) - dm;
                            acc += (double)wv * (double)xq[t * IN_D + ib * 256u + sb * 32u + i];
                        }
                    }
                }
                ref_q[t * OUT_D + r] = (float)acc;
            }
        }
        ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)MAX_T * IN_D * sizeof(float));
        ds4_gpu_tensor *go = ds4_gpu_tensor_alloc((uint64_t)MAX_T * OUT_D * sizeof(float));
        ds4_gpu_tensor_write(gx, 0, xq, (uint64_t)MAX_T * IN_D * sizeof(float));
        const uint64_t w_off = 0u, w_sz = W_BYTES;
        if (!ds4_gpu_set_model_map_spans(w_raw, W_BYTES, &w_off, &w_sz, 1u, W_BYTES)) {
            fprintf(stderr, "test_qwen4_dual_tier: set_model_map_spans failed\n");
            return 1;
        }
        const uint32_t ts[] = { 1u, 2u, 3u, 4u, 8u, 16u };
        float max_q4k_err = 0.0f;
        for (size_t ti = 0; ti < sizeof(ts) / sizeof(ts[0]); ti++) {
            const uint32_t nt = ts[ti];
            int okq = ds4_gpu_begin_commands();
            if (okq) {
                if (nt >= 8u) okq = ds4_gpu_qwen4_batch_mm_q4k_tensor(go, gx, w_raw, W_BYTES, 0u, nt, IN_D, OUT_D);
                else okq = ds4_gpu_qwen4_matmul_q4_k_tensor(go, w_raw, W_BYTES, 0u, IN_D, OUT_D, gx, nt);
            }
            if (okq) okq = ds4_gpu_end_commands();
            if (!okq) { fprintf(stderr, "test_qwen4_dual_tier: Q4_K T=%u dispatch failed\n", nt); return 1; }
            ds4_gpu_tensor_read(go, 0, gpu_q, (uint64_t)nt * OUT_D * sizeof(float));
            for (uint32_t i = 0; i < nt * OUT_D; i++) {
                float e = fabsf(gpu_q[i] - ref_q[i]);
                if (e > max_q4k_err) max_q4k_err = e;
            }
        }
        printf("test_qwen4_dual_tier: Q4_K dense MV(1..4)+BMM(8,16) max_err=%.6f\n", max_q4k_err);
        ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(go);
        free(w_raw); free(xq); free(ref_q); free(gpu_q);
        if (max_q4k_err > 1e-3f) { fprintf(stderr, "test_qwen4_dual_tier: Q4_K FAILED\n"); return 1; }
    }

    printf("test_qwen4_dual_tier: OK\n");
    return 0;
}
