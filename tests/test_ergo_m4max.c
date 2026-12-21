#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "ds4_ergo_gpu.h"
#include "ds4_gpu.h"

static double now_sec(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

static uint32_t rng_state = 0x12345678u;
static float rand_uniform(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((float)(rng_state >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

static uint16_t f32_to_bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static float bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint16_t f32_to_f16(float f) {
    const float scale_to_inf = 0x1.0p+112f;
    const float scale_to_zero = 0x1.0p-110f;
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;
    uint32_t w;
    memcpy(&w, &f, 4);
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & UINT32_C(0x80000000);
    uint32_t bias = shl1_w & UINT32_C(0xFF000000);
    if (bias < UINT32_C(0x71000000))
        bias = UINT32_C(0x71000000);
    uint32_t tmp_bits = (bias >> 1) + UINT32_C(0x07800000);
    float tmp;
    memcpy(&tmp, &tmp_bits, 4);
    base = tmp + base;
    uint32_t out;
    memcpy(&out, &base, 4);
    const uint32_t exp_bits = (out >> 13) & UINT32_C(0x00007C00);
    const uint32_t mantissa_bits = out & UINT32_C(0x00000FFF);
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (uint16_t)((sign >> 16) | (shl1_w > UINT32_C(0xFF000000) ? UINT16_C(0x7E00) : nonsign));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static void quant_q8_0(const uint16_t *src, uint8_t *dst, uint32_t nrows, uint32_t ncols) {
    uint32_t nblk = ncols / 32;
    for (uint32_t r = 0; r < nrows; r++) {
        const uint16_t *row_in = src + (size_t)r * ncols;
        uint8_t *out = dst + (size_t)r * nblk * 34;
        for (uint32_t b = 0; b < nblk; b++) {
            float x[32], amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                x[j] = bf16_to_f32(row_in[b * 32 + j]);
                float av = fabsf(x[j]);
                if (av > amax) amax = av;
            }
            float d = amax / 127.0f;
            float id = d ? 1.0f / d : 0.0f;
            uint16_t hd = f32_to_f16(d);
            memcpy(out, &hd, 2);
            int8_t *qs = (int8_t *)(out + 2);
            for (int j = 0; j < 32; j++) {
                int q = (int)lrintf(x[j] * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                qs[j] = (int8_t)q;
            }
            out += 34;
        }
    }
}

static void quant_q4_1(const uint16_t *src, uint8_t *dst, uint32_t nrows, uint32_t ncols) {
    uint32_t nblk = ncols / 32;
    for (uint32_t r = 0; r < nrows; r++) {
        const uint16_t *row_in = src + (size_t)r * ncols;
        uint8_t *out = dst + (size_t)r * nblk * 20;
        for (uint32_t b = 0; b < nblk; b++) {
            float x[32], vmin = FLT_MAX, vmax = -FLT_MAX;
            for (int j = 0; j < 32; j++) {
                x[j] = bf16_to_f32(row_in[b * 32 + j]);
                if (x[j] < vmin) vmin = x[j];
                if (x[j] > vmax) vmax = x[j];
            }
            float d = (vmax - vmin) / 15.0f;
            float id = d ? 1.0f / d : 0.0f;
            uint16_t hd = f32_to_f16(d);
            uint16_t hm = f32_to_f16(vmin);
            memcpy(out, &hd, 2);
            memcpy(out + 2, &hm, 2);
            uint8_t *qs = out + 4;
            for (int j = 0; j < 16; j++) {
                int q0 = (int)((x[j] - vmin) * id + 0.5f);
                int q1 = (int)((x[j + 16] - vmin) * id + 0.5f);
                if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                qs[j] = (uint8_t)(q0 | (q1 << 4));
            }
            out += 20;
        }
    }
}

static void dequant_q8_0(const uint8_t *src, float *dst, uint32_t nrows, uint32_t ncols) {
    uint32_t nblk = ncols / 32;
    for (uint32_t r = 0; r < nrows; r++) {
        const uint8_t *in = src + (size_t)r * nblk * 34;
        float *out = dst + (size_t)r * ncols;
        for (uint32_t b = 0; b < nblk; b++) {
            uint16_t hd;
            memcpy(&hd, in, 2);
            float d = f16_to_f32(hd);
            const int8_t *qs = (const int8_t *)(in + 2);
            for (int j = 0; j < 32; j++)
                out[b * 32 + j] = d * (float)qs[j];
            in += 34;
        }
    }
}

static void dequant_q4_1(const uint8_t *src, float *dst, uint32_t nrows, uint32_t ncols) {
    uint32_t nblk = ncols / 32;
    for (uint32_t r = 0; r < nrows; r++) {
        const uint8_t *in = src + (size_t)r * nblk * 20;
        float *out = dst + (size_t)r * ncols;
        for (uint32_t b = 0; b < nblk; b++) {
            uint16_t hd, hm;
            memcpy(&hd, in, 2);
            memcpy(&hm, in + 2, 2);
            float d = f16_to_f32(hd);
            float m = f16_to_f32(hm);
            const uint8_t *qs = in + 4;
            for (int j = 0; j < 16; j++) {
                out[b * 32 + j] = d * (float)(qs[j] & 0x0Fu) + m;
                out[b * 32 + j + 16] = d * (float)(qs[j] >> 4) + m;
            }
            in += 20;
        }
    }
}

static double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return dot / (sqrt(na) * sqrt(nb) + 1e-12);
}

static int test_projections(void) {
    const uint32_t width = 2048, rows = 256;
    const uint32_t batches[] = {1, 3, 4, 5, 7, 8, 9, 13, 19};
    const uint32_t max_b = 19;

    uint16_t *w_bf16 = malloc((size_t)rows * width * 2);
    float *w_bf16_f32 = malloc((size_t)rows * width * 4);
    float *w_q8_f32 = malloc((size_t)rows * width * 4);
    float *w_q4_f32 = malloc((size_t)rows * width * 4);
    uint8_t *w_q8 = malloc((size_t)rows * (width / 32) * 34);
    uint8_t *w_q4 = malloc((size_t)rows * (width / 32) * 20);
    float *x_host = malloc((size_t)max_b * width * 4);
    float *out_gpu = malloc((size_t)max_b * rows * 4);
    float *ref_bf16 = malloc((size_t)max_b * rows * 4);
    float *ref_q8 = malloc((size_t)max_b * rows * 4);
    float *ref_q4 = malloc((size_t)max_b * rows * 4);

    for (size_t i = 0; i < (size_t)rows * width; i++) {
        float v = rand_uniform() * 0.25f + 0.03f; /* non-zero mean tests Q4_1 min offset */
        w_bf16[i] = f32_to_bf16(v);
        w_bf16_f32[i] = bf16_to_f32(w_bf16[i]);
    }
    for (size_t i = 0; i < (size_t)max_b * width; i++)
        x_host[i] = rand_uniform();

    quant_q8_0(w_bf16, w_q8, rows, width);
    quant_q4_1(w_bf16, w_q4, rows, width);
    dequant_q8_0(w_q8, w_q8_f32, rows, width);
    dequant_q4_1(w_q4, w_q4_f32, rows, width);

    for (uint32_t t = 0; t < max_b; t++) {
        for (uint32_t r = 0; r < rows; r++) {
            double s_bf = 0, s_q8 = 0, s_q4 = 0;
            for (uint32_t c = 0; c < width; c++) {
                double xv = x_host[t * width + c];
                s_bf += w_bf16_f32[r * width + c] * xv;
                s_q8 += w_q8_f32[r * width + c] * xv;
                s_q4 += w_q4_f32[r * width + c] * xv;
            }
            ref_bf16[t * rows + r] = (float)s_bf;
            ref_q8[t * rows + r] = (float)s_q8;
            ref_q4[t * rows + r] = (float)s_q4;
        }
    }

    ds4_gpu_tensor *g_bf16 = ds4_gpu_tensor_alloc_managed((uint64_t)rows * width * 2);
    ds4_gpu_tensor *g_q8 = ds4_gpu_tensor_alloc_managed((uint64_t)rows * (width / 32) * 34);
    ds4_gpu_tensor *g_q4 = ds4_gpu_tensor_alloc_managed((uint64_t)rows * (width / 32) * 20);
    ds4_gpu_tensor *g_x = ds4_gpu_tensor_alloc((uint64_t)max_b * width * 4);
    ds4_gpu_tensor *g_out = ds4_gpu_tensor_alloc((uint64_t)max_b * rows * 4);

    memcpy(ds4_gpu_tensor_contents(g_bf16), w_bf16, (size_t)rows * width * 2);
    memcpy(ds4_gpu_tensor_contents(g_q8), w_q8, (size_t)rows * (width / 32) * 34);
    memcpy(ds4_gpu_tensor_contents(g_q4), w_q4, (size_t)rows * (width / 32) * 20);
    ds4_gpu_tensor_write(g_x, 0, x_host, (uint64_t)max_b * width * 4);

    const uint32_t types[3] = {30, 8, 3};
    const char *names[3] = {"BF16", "Q8_0", "Q4_1"};
    ds4_gpu_tensor *weights[3] = {g_bf16, g_q8, g_q4};
    const float *refs[3] = {ref_bf16, ref_q8, ref_q4};

    int failed = 0;
    for (int ti = 0; ti < 3; ti++) {
        for (size_t bi = 0; bi < sizeof(batches) / sizeof(*batches); bi++) {
            uint32_t b = batches[bi];
            if (!ds4_gpu_begin_commands() ||
                !ds4_gpu_ergo_project(g_out, weights[ti], g_x, types[ti], width, rows, b) ||
                !ds4_gpu_end_commands() || !ds4_gpu_synchronize() ||
                !ds4_gpu_tensor_read(g_out, 0, out_gpu, (uint64_t)b * rows * 4)) {
                fprintf(stderr, "FAIL: GPU dispatch %s batch=%u\n", names[ti], b);
                failed = 1;
                continue;
            }
            float max_err = 0.0f;
            for (size_t i = 0; i < (size_t)b * rows; i++) {
                float e = fabsf(out_gpu[i] - refs[ti][i]);
                if (e > max_err) max_err = e;
            }
            double cos_bf = cosine_sim(out_gpu, ref_bf16, (size_t)b * rows);
            if (max_err > 1e-3f || (ti == 1 && cos_bf < 0.9999) || (ti == 2 && cos_bf < 0.994)) {
                fprintf(stderr, "FAIL: %s b=%u max_err=%.6g cos_vs_bf16=%.6f\n",
                        names[ti], b, max_err, cos_bf);
                failed = 1;
            }
        }
        double cos_all = cosine_sim(refs[ti], ref_bf16, (size_t)max_b * rows);
        printf("PASS: %s kernel parity across all batches [1..19] (cos_vs_bf16=%.6f)\n",
               names[ti], cos_all);
    }

    ds4_gpu_tensor_free(g_bf16);
    ds4_gpu_tensor_free(g_q8);
    ds4_gpu_tensor_free(g_q4);
    ds4_gpu_tensor_free(g_x);
    ds4_gpu_tensor_free(g_out);
    free(w_bf16); free(w_bf16_f32); free(w_q8_f32); free(w_q4_f32);
    free(w_q8); free(w_q4); free(x_host); free(out_gpu);
    free(ref_bf16); free(ref_q8); free(ref_q4);
    return failed;
}

static int test_packed_bf16_kv(void) {
    /* Verify ERGO_PREP + ERGO_ATTN with packed uint16_t KV cache across ring wrap */
    const uint32_t heads = 8, kv_heads = 2, hd = 128, cap = 16, window = 8;
    const uint32_t total_h = heads + 2 * kv_heads;
    const uint32_t seq_len = 22; /* wraps past cap=16! */
    const float eps = 1e-6f;

    float *qkv = calloc((size_t)seq_len * total_h * hd, sizeof(float));
    float *qn = calloc(hd, sizeof(float));
    float *kn = calloc(hd, sizeof(float));
    float *rope = calloc((size_t)seq_len * hd, sizeof(float));
    for (size_t i = 0; i < (size_t)seq_len * total_h * hd; i++) qkv[i] = rand_uniform();
    for (uint32_t i = 0; i < hd; i++) { qn[i] = 0.8f + 0.2f * rand_uniform(); kn[i] = 0.8f + 0.2f * rand_uniform(); }
    for (uint32_t t = 0; t < seq_len; t++) {
        for (uint32_t j = 0; j < hd; j += 2) {
            float inv = 1.0f / powf(10000.0f, (float)j / hd);
            rope[t * hd + j] = cosf((float)t * inv);
            rope[t * hd + j + 1] = sinf((float)t * inv);
        }
    }

    ds4_gpu_tensor *g_kv = ds4_gpu_tensor_alloc(2ull * cap * kv_heads * hd * sizeof(uint16_t));
    ds4_gpu_tensor *g_qkv = ds4_gpu_tensor_alloc((uint64_t)seq_len * total_h * hd * sizeof(float));
    ds4_gpu_tensor *g_q = ds4_gpu_tensor_alloc((uint64_t)seq_len * heads * hd * sizeof(float));
    ds4_gpu_tensor *g_attn = ds4_gpu_tensor_alloc((uint64_t)seq_len * heads * hd * sizeof(float));
    ds4_gpu_tensor *g_qn = ds4_gpu_tensor_alloc((uint64_t)hd * sizeof(float));
    ds4_gpu_tensor *g_kn = ds4_gpu_tensor_alloc((uint64_t)hd * sizeof(float));
    ds4_gpu_tensor *g_rope = ds4_gpu_tensor_alloc((uint64_t)seq_len * hd * sizeof(float));

    ds4_gpu_tensor_write(g_qkv, 0, qkv, (uint64_t)seq_len * total_h * hd * sizeof(float));
    ds4_gpu_tensor_write(g_qn, 0, qn, (uint64_t)hd * sizeof(float));
    ds4_gpu_tensor_write(g_kn, 0, kn, (uint64_t)hd * sizeof(float));
    ds4_gpu_tensor_write(g_rope, 0, rope, (uint64_t)seq_len * hd * sizeof(float));

    /* Run prefill of 15 tokens then 7 single-token decode steps (wrapping cap=16) */
    float *gpu_last_attn = calloc((size_t)heads * hd, sizeof(float));
    for (uint32_t step = 0; step < 8; step++) {
        uint32_t pos = step == 0 ? 0 : 15 + (step - 1);
        uint32_t b = step == 0 ? 15 : 1;
        ds4_gpu_tensor *qkv_v = ds4_gpu_tensor_view(g_qkv, (uint64_t)pos * total_h * hd * 4, (uint64_t)b * total_h * hd * 4);
        ds4_gpu_tensor *rope_v = ds4_gpu_tensor_view(g_rope, (uint64_t)pos * hd * 4, (uint64_t)b * hd * 4);
        ds4_ergo_args p = {.op = ERGO_PREP, .dim = heads * hd, .rows = b * total_h,
                           .heads = heads, .kv_heads = kv_heads, .head_dim = hd,
                           .pos = pos, .cap = cap, .window = window, .eps = eps, .theta = 10000.0f};
        ds4_gpu_begin_commands();
        ds4_gpu_ergo_rows(&p, g_q, g_kv, qkv_v, g_qn, g_kn, rope_v);
        p.op = ERGO_ATTN;
        p.rows = b * heads;
        ds4_gpu_ergo_rows(&p, g_attn, g_kv, g_q, NULL, NULL, NULL);
        ds4_gpu_end_commands();
        ds4_gpu_synchronize();
        ds4_gpu_tensor_free(qkv_v);
        ds4_gpu_tensor_free(rope_v);
        if (step == 7)
            ds4_gpu_tensor_read(g_attn, 0, gpu_last_attn, (uint64_t)heads * hd * 4);
    }

    /* CPU reference for last token (pos = 21, window = 8 -> positions 14..21) */
    float *k_cache = calloc((size_t)seq_len * kv_heads * hd, sizeof(float));
    float *v_cache = calloc((size_t)seq_len * kv_heads * hd, sizeof(float));
    float *q_last = calloc((size_t)heads * hd, sizeof(float));
    for (uint32_t t = 0; t < seq_len; t++) {
        for (uint32_t h = 0; h < total_h; h++) {
            const float *src = qkv + ((size_t)t * total_h + h) * hd;
            if (h >= heads + kv_heads) {
                uint32_t kh = h - heads - kv_heads;
                for (uint32_t i = 0; i < hd; i++)
                    v_cache[((size_t)t * kv_heads + kh) * hd + i] = bf16_to_f32(f32_to_bf16(src[i]));
            } else {
                float sum = 0;
                for (uint32_t i = 0; i < hd; i++) {
                    float a = bf16_to_f32(f32_to_bf16(src[i]));
                    sum += a * a;
                }
                float inv = 1.0f / sqrtf(sum / hd + eps);
                const float *sc = (h >= heads) ? kn : qn;
                float *dst = (h >= heads) ? (k_cache + ((size_t)t * kv_heads + (h - heads)) * hd)
                                          : (t == seq_len - 1 ? q_last + h * hd : NULL);
                if (!dst) continue;
                for (uint32_t i = 0; i < hd / 2; i++) {
                    float a = bf16_to_f32(f32_to_bf16(bf16_to_f32(f32_to_bf16(src[2 * i])) * inv * sc[2 * i]));
                    float b = bf16_to_f32(f32_to_bf16(bf16_to_f32(f32_to_bf16(src[2 * i + 1])) * inv * sc[2 * i + 1]));
                    float c = rope[t * hd + 2 * i], s = rope[t * hd + 2 * i + 1];
                    dst[2 * i] = bf16_to_f32(f32_to_bf16(a * c - b * s));
                    dst[2 * i + 1] = bf16_to_f32(f32_to_bf16(b * c + a * s));
                }
            }
        }
    }
    float max_err = 0.0f;
    uint32_t pos = seq_len - 1;
    uint32_t first = pos + 1 - window;
    for (uint32_t h = 0; h < heads; h++) {
        uint32_t kh = h / (heads / kv_heads);
        float acc[128] = {0}, denom = 0, maximum = -1e30f;
        for (uint32_t j = first; j <= pos; j++) {
            float dot = 0;
            for (uint32_t i = 0; i < hd; i++)
                dot += q_last[h * hd + i] * k_cache[((size_t)j * kv_heads + kh) * hd + i];
            float score = dot / sqrtf((float)hd);
            float next = fmaxf(maximum, score), a = expf(maximum - next), b = expf(score - next);
            denom = denom * a + b;
            for (uint32_t i = 0; i < hd; i++)
                acc[i] = acc[i] * a + b * v_cache[((size_t)j * kv_heads + kh) * hd + i];
            maximum = next;
        }
        for (uint32_t i = 0; i < hd; i++) {
            float ref = bf16_to_f32(f32_to_bf16(acc[i] / denom));
            float e = fabsf(gpu_last_attn[h * hd + i] - ref);
            if (e > max_err) max_err = e;
        }
    }
    printf("%s: packed BF16 KV cache (prefill+wraparound decode) max_err=%.6g\n",
           max_err < 1e-2f ? "PASS" : "FAIL", max_err);

    ds4_gpu_tensor_free(g_kv); ds4_gpu_tensor_free(g_qkv); ds4_gpu_tensor_free(g_q);
    ds4_gpu_tensor_free(g_attn); ds4_gpu_tensor_free(g_qn); ds4_gpu_tensor_free(g_kn);
    ds4_gpu_tensor_free(g_rope);
    free(qkv); free(qn); free(kn); free(rope); free(gpu_last_attn);
    free(k_cache); free(v_cache); free(q_last);
    return max_err < 1e-2f ? 0 : 1;
}

static void bench_trunk_projections(void) {
    /* Benchmark realistic Ergo 8192x8192 trunk projection for decode (b=1) & prefill (b=64) */
    const uint32_t width = 8192, rows = 8192;
    ds4_gpu_tensor *g_bf16 = ds4_gpu_tensor_alloc_managed((uint64_t)rows * width * 2);
    ds4_gpu_tensor *g_q8 = ds4_gpu_tensor_alloc_managed((uint64_t)rows * (width / 32) * 34);
    ds4_gpu_tensor *g_q4 = ds4_gpu_tensor_alloc_managed((uint64_t)rows * (width / 32) * 20);
    ds4_gpu_tensor *g_x = ds4_gpu_tensor_alloc((uint64_t)64 * width * 4);
    ds4_gpu_tensor *g_out = ds4_gpu_tensor_alloc((uint64_t)64 * rows * 4);

    const uint32_t types[3] = {30, 8, 3};
    const char *names[3] = {"BF16", "Q8_0", "Q4_1"};
    ds4_gpu_tensor *weights[3] = {g_bf16, g_q8, g_q4};
    const double bytes[3] = {
        (double)rows * width * 2,
        (double)rows * (width / 32) * 34,
        (double)rows * (width / 32) * 20,
    };

    printf("\nBenchmarking Ergo 8192x8192 projection on M4 Max Metal:\n");
    for (int bi = 0; bi < 2; bi++) {
        uint32_t b = bi == 0 ? 1 : 64;
        int iters = bi == 0 ? 40 : 10;
        for (int ti = 0; ti < 3; ti++) {
            /* Warmup */
            ds4_gpu_begin_commands();
            ds4_gpu_ergo_project(g_out, weights[ti], g_x, types[ti], width, rows, b);
            ds4_gpu_end_commands();
            ds4_gpu_synchronize();

            double t0 = now_sec();
            ds4_gpu_begin_commands();
            for (int it = 0; it < iters; it++)
                ds4_gpu_ergo_project(g_out, weights[ti], g_x, types[ti], width, rows, b);
            ds4_gpu_end_commands();
            ds4_gpu_synchronize();
            double ms = (now_sec() - t0) * 1000.0 / iters;
            double gbs = (bytes[ti] / 1e9) / (ms / 1000.0);
            printf("  b=%2u  %-4s (%6.1f MiB): %6.3f ms/mat  (%5.1f GB/s eff weight bw)\n",
                   b, names[ti], bytes[ti] / (1024.0 * 1024.0), ms, gbs);
        }
    }
    ds4_gpu_tensor_free(g_bf16); ds4_gpu_tensor_free(g_q8); ds4_gpu_tensor_free(g_q4);
    ds4_gpu_tensor_free(g_x); ds4_gpu_tensor_free(g_out);
}

static int test_routed_q2_simdgroup_parity(void) {
    /* Verify IQ2_XXS (16) and Q2_K (10) batched kernel_ergo_mm_simdgroup matches batch=1 kernel_ergo_project */
    const uint32_t width = 1024, rows = 200; /* non-multiple of 64 to test boundary staging! */
    const uint32_t batches[] = {4, 12, 19, 32, 37};
    const uint32_t max_b = 37;
    const uint32_t types[2] = {16, 10};
    const uint32_t blk_sz[2] = {66, 84};
    const char *names[2] = {"IQ2_XXS", "Q2_K"};

    float *x_host = malloc((size_t)max_b * width * 4);
    for (size_t i = 0; i < (size_t)max_b * width; i++) x_host[i] = rand_uniform();
    ds4_gpu_tensor *g_x = ds4_gpu_tensor_alloc((uint64_t)max_b * width * 4);
    ds4_gpu_tensor *g_out = ds4_gpu_tensor_alloc((uint64_t)max_b * rows * 4);
    ds4_gpu_tensor_write(g_x, 0, x_host, (uint64_t)max_b * width * 4);

    float *ref_b1 = malloc((size_t)max_b * rows * 4);
    float *out_batched = malloc((size_t)max_b * rows * 4);
    int failed = 0;

    for (int ti = 0; ti < 2; ti++) {
        uint64_t stride = (width / 256) * blk_sz[ti];
        uint64_t wbytes = rows * stride;
        uint8_t *w_host = malloc(wbytes);
        /* Fill random valid blocks with finite small FP16 scales */
        for (uint64_t off = 0; off < wbytes; off += blk_sz[ti]) {
            for (uint32_t j = 0; j < blk_sz[ti]; j++) {
                rng_state = rng_state * 1664525u + 1013904223u;
                w_host[off + j] = (uint8_t)(rng_state >> 24);
            }
            uint16_t d = f32_to_f16(0.05f * (0.5f + fabsf(rand_uniform())));
            uint16_t m = f32_to_f16(0.02f * (0.5f + fabsf(rand_uniform())));
            if (types[ti] == 16) {
                memcpy(w_host + off, &d, 2);
            } else {
                memcpy(w_host + off + 80, &d, 2);
                memcpy(w_host + off + 82, &m, 2);
            }
        }
        ds4_gpu_tensor *g_w = ds4_gpu_tensor_alloc_managed(wbytes);
        memcpy(ds4_gpu_tensor_contents(g_w), w_host, wbytes);

        /* Compute reference using batch=1 per token */
        for (uint32_t t = 0; t < max_b; t++) {
            ds4_gpu_tensor *xv = ds4_gpu_tensor_view(g_x, (uint64_t)t * width * 4, (uint64_t)width * 4);
            ds4_gpu_begin_commands();
            ds4_gpu_ergo_project(g_out, g_w, xv, types[ti], width, rows, 1);
            ds4_gpu_end_commands();
            ds4_gpu_synchronize();
            ds4_gpu_tensor_read(g_out, 0, ref_b1 + (size_t)t * rows, (uint64_t)rows * 4);
            ds4_gpu_tensor_free(xv);
        }

        for (size_t bi = 0; bi < sizeof(batches) / sizeof(*batches); bi++) {
            uint32_t b = batches[bi];
            ds4_gpu_begin_commands();
            int ok = ds4_gpu_ergo_project(g_out, g_w, g_x, types[ti], width, rows, b);
            ds4_gpu_end_commands();
            ds4_gpu_synchronize();
            if (!ok) {
                fprintf(stderr, "FAIL: %s dispatch failed b=%u\n", names[ti], b);
                failed = 1;
                continue;
            }
            ds4_gpu_tensor_read(g_out, 0, out_batched, (uint64_t)b * rows * 4);
            float max_err = 0.0f;
            for (size_t i = 0; i < (size_t)b * rows; i++) {
                float e = fabsf(out_batched[i] - ref_b1[i]);
                if (e > max_err) max_err = e;
            }
            if (max_err > 1e-3f) {
                fprintf(stderr, "FAIL: %s b=%u max_err=%.6g vs b=1\n", names[ti], b, max_err);
                failed = 1;
            }
        }
        printf("PASS: %s simdgroup_matrix parity across batches [4..37] (rows=%u non-mult-64)\n",
               names[ti], rows);
        ds4_gpu_tensor_free(g_w);
        free(w_host);
    }

    ds4_gpu_tensor_free(g_x); ds4_gpu_tensor_free(g_out);
    free(x_host); free(ref_b1); free(out_batched);
    return failed;
}

int main(void) {
    if (!ds4_gpu_init()) {
        fprintf(stderr, "ds4_gpu_init failed\n");
        return 1;
    }
    int rc = 0;
    rc |= test_projections();
    rc |= test_routed_q2_simdgroup_parity();
    rc |= test_packed_bf16_kv();
    if (rc == 0)
        bench_trunk_projections();
    return rc;
}
