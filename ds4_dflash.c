#define _DARWIN_C_SOURCE 1
#define _POSIX_C_SOURCE 200809L

#include "ds4_dflash.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static uint64_t df_align_up(uint64_t n, uint64_t align) {
    return (n + align - 1u) & ~(align - 1u);
}

static uint64_t df_read_u64_le(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= ((uint64_t)p[i]) << (8 * i);
    return v;
}

static inline float df_bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } u;
    u.u = ((uint32_t)b) << 16;
    return u.f;
}

static inline uint16_t df_f32_to_f16(float f) {
    union { float f; uint32_t u; } v = { f };
    const uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((v.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = v.u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        return (uint16_t)(sign | ((mant + (1u << (shift - 1u))) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static bool df_parse_st_entry(const char *json, const char *key, uint64_t *off0, uint64_t *off1) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return false;
    const char *d = strstr(p, "\"data_offsets\"");
    if (!d) return false;
    const char *lb = strchr(d, '[');
    if (!lb) return false;
    char *e0 = NULL, *e1 = NULL;
    unsigned long long v0 = strtoull(lb + 1, &e0, 10);
    if (!e0 || e0 == lb + 1) return false;
    const char *cm = strchr(e0, ',');
    if (!cm) return false;
    unsigned long long v1 = strtoull(cm + 1, &e1, 10);
    if (!e1 || e1 == cm + 1 || v1 < v0) return false;
    *off0 = (uint64_t)v0;
    *off1 = (uint64_t)v1;
    return true;
}

typedef struct {
    const uint16_t *src_bf16;
    uint8_t        *dst_q8;
    uint32_t        rows;
    uint32_t        cols;
} df_q8_job;

static void df_quantize_bf16_rows_q8_0(const uint16_t *src, uint8_t *dst,
                                       uint32_t r0, uint32_t r1, uint32_t cols) {
    const uint32_t nb = cols / 32u;
    const uint64_t row_bytes = (uint64_t)nb * 34u;
    for (uint32_t r = r0; r < r1; r++) {
        const uint16_t *srow = src + (uint64_t)r * cols;
        uint8_t *drow = dst + (uint64_t)r * row_bytes;
        for (uint32_t b = 0; b < nb; b++) {
            const uint16_t *sb = srow + (uint64_t)b * 32u;
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                const float v = df_bf16_to_f32(sb[i]);
                vals[i] = v;
                const float a = fabsf(v);
                if (a > amax) amax = a;
            }
            const float d = amax / 127.0f;
            const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
            uint8_t *blk = drow + (uint64_t)b * 34u;
            const uint16_t dh = df_f32_to_f16(d);
            blk[0] = (uint8_t)(dh & 0xFFu);
            blk[1] = (uint8_t)(dh >> 8);
            int8_t *qs = (int8_t *)(blk + 2u);
            for (int i = 0; i < 32; i++) {
                int q = (int)lrintf(vals[i] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                qs[i] = (int8_t)q;
            }
        }
    }
}

static void df_quantize_bf16_rows_q4_0(const uint16_t *src, uint8_t *dst,
                                       uint32_t r0, uint32_t r1, uint32_t cols) {
    const uint32_t nb = cols / 32u;
    const uint64_t row_bytes = (uint64_t)nb * 18u;
    for (uint32_t r = r0; r < r1; r++) {
        const uint16_t *srow = src + (uint64_t)r * cols;
        uint8_t *drow = dst + (uint64_t)r * row_bytes;
        for (uint32_t b = 0; b < nb; b++) {
            const uint16_t *sb = srow + (uint64_t)b * 32u;
            float vals[32];
            float amax = 0.0f;
            float maxv = 0.0f;
            for (int i = 0; i < 32; i++) {
                const float v = df_bf16_to_f32(sb[i]);
                vals[i] = v;
                const float a = fabsf(v);
                if (a > amax) { amax = a; maxv = v; }
            }
            const float d = maxv / -8.0f;
            const float id = d != 0.0f ? (1.0f / d) : 0.0f;
            uint8_t *blk = drow + (uint64_t)b * 18u;
            const uint16_t dh = df_f32_to_f16(d);
            blk[0] = (uint8_t)(dh & 0xFFu);
            blk[1] = (uint8_t)(dh >> 8);
            uint8_t *qs = blk + 2u;
            for (int i = 0; i < 16; i++) {
                int q0 = (int)(vals[i] * id + 8.5f);
                int q1 = (int)(vals[i + 16] * id + 8.5f);
                if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                qs[i] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
}

typedef struct {
    const df_q8_job *jobs;
    uint32_t         n_jobs;
    uint32_t         tid;
    uint32_t         n_threads;
    bool             is_q4_0;
} df_pack_ctx;

static void *df_pack_worker(void *arg) {
    const df_pack_ctx *ctx = (const df_pack_ctx *)arg;
    for (uint32_t j = 0; j < ctx->n_jobs; j++) {
        const df_q8_job *job = &ctx->jobs[j];
        const uint32_t r0 = (uint32_t)(((uint64_t)ctx->tid * job->rows) / ctx->n_threads);
        const uint32_t r1 = (uint32_t)(((uint64_t)(ctx->tid + 1u) * job->rows) / ctx->n_threads);
        if (r1 > r0) {
            if (ctx->is_q4_0) df_quantize_bf16_rows_q4_0(job->src_bf16, job->dst_q8, r0, r1, job->cols);
            else              df_quantize_bf16_rows_q8_0(job->src_bf16, job->dst_q8, r0, r1, job->cols);
        }
    }
    return NULL;
}

static bool df_unpack_bf16_to_f32(const char *hdr, const uint8_t *data, uint64_t data_len,
                                  const char *key, uint64_t expect_elems,
                                  uint8_t *f32_base, uint64_t *cursor, uint64_t *out_off) {
    uint64_t o0 = 0, o1 = 0;
    if (!df_parse_st_entry(hdr, key, &o0, &o1)) {
        fprintf(stderr, "ds4 dflash: missing tensor %s\n", key);
        return false;
    }
    if (o1 > data_len || (o1 - o0) != expect_elems * 2u) {
        fprintf(stderr, "ds4 dflash: bad size for %s (got %llu, want %llu)\n",
                key, (unsigned long long)(o1 - o0), (unsigned long long)(expect_elems * 2u));
        return false;
    }
    const uint64_t off = df_align_up(*cursor, 64u);
    *out_off = off;
    const uint16_t *src = (const uint16_t *)(data + o0);
    float *dst = (float *)(f32_base + off);
    for (uint64_t i = 0; i < expect_elems; i++) dst[i] = df_bf16_to_f32(src[i]);
    *cursor = off + expect_elems * sizeof(float);
    return true;
}

static bool df_plan_q8(const char *hdr, const uint8_t *data, uint64_t data_len,
                       const char *key, uint32_t rows, uint32_t cols, uint64_t blk_bytes,
                       uint64_t *cursor, uint64_t *out_off,
                       df_q8_job *jobs, uint32_t *n_jobs, uint32_t max_jobs) {
    uint64_t o0 = 0, o1 = 0;
    if (!df_parse_st_entry(hdr, key, &o0, &o1)) {
        fprintf(stderr, "ds4 dflash: missing linear %s\n", key);
        return false;
    }
    const uint64_t expect_bytes = (uint64_t)rows * cols * 2u;
    if (o1 > data_len || (o1 - o0) != expect_bytes || (cols % 32u) != 0 || *n_jobs >= max_jobs) {
        fprintf(stderr, "ds4 dflash: bad linear %s (got %llu, want %llu)\n",
                key, (unsigned long long)(o1 - o0), (unsigned long long)expect_bytes);
        return false;
    }
    const uint64_t off = df_align_up(*cursor, 256u);
    *out_off = off;
    jobs[*n_jobs] = (df_q8_job){
        .src_bf16 = (const uint16_t *)(data + o0),
        .dst_q8   = (uint8_t *)(uintptr_t)off, /* rebased after allocation */
        .rows     = rows,
        .cols     = cols,
    };
    (*n_jobs)++;
    *cursor = off + (uint64_t)rows * (cols / 32u) * blk_bytes;
    return true;
}

ds4_dflash *ds4_dflash_open(const char *dir) {
    if (!dir || !dir[0]) return NULL;
    char path[1024];
    snprintf(path, sizeof(path), "%s/model.safetensors", dir);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 1024) {
        close(fd);
        return NULL;
    }
    const uint64_t fsize = (uint64_t)st.st_size;
    void *map = mmap(NULL, (size_t)fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        return NULL;
    }

    const uint64_t hlen = df_read_u64_le((const uint8_t *)map);
    if (hlen == 0 || hlen > (4u << 20) || 8u + hlen >= fsize) {
        munmap(map, (size_t)fsize);
        close(fd);
        return NULL;
    }
    char *hdr = (char *)malloc((size_t)hlen + 1u);
    if (!hdr) {
        munmap(map, (size_t)fsize);
        close(fd);
        return NULL;
    }
    memcpy(hdr, (const uint8_t *)map + 8u, (size_t)hlen);
    hdr[hlen] = '\0';

    ds4_dflash *df = (ds4_dflash *)calloc(1, sizeof(*df));
    if (!df) {
        free(hdr);
        munmap(map, (size_t)fsize);
        close(fd);
        return NULL;
    }
    df->st_fd   = fd;
    df->st_map  = map;
    df->st_size = fsize;
    df->mask_token_id = DS4_DFLASH_MASK_ID;
    df->rms_eps       = 1e-6f;
    df->rope_theta    = 10000000.0f;
    const uint32_t default_taps[DS4_DFLASH_N_TAPS] = { 19u, 23u, 27u, 31u, 35u };
    memcpy(df->tap_layers, default_taps, sizeof(default_taps));

    const uint8_t *data = (const uint8_t *)map + 8u + hlen;
    const uint64_t data_len = fsize - (8u + hlen);

    /* Zero-copy BF16 codebooks */
    uint64_t p0 = 0, p1 = 0, s0 = 0, s1 = 0;
    const uint64_t cb_bytes = (uint64_t)DS4_DFLASH_VOCAB * DS4_DFLASH_SEL_RANK * 2u;
    if (!df_parse_st_entry(hdr, "candidate_selector.predecessor_codebook", &p0, &p1) ||
        !df_parse_st_entry(hdr, "candidate_selector.successor_codebook", &s0, &s1) ||
        p1 > data_len || s1 > data_len || (p1 - p0) != cb_bytes || (s1 - s0) != cb_bytes) {
        fprintf(stderr, "ds4 dflash: invalid or missing selector codebooks in %s\n", path);
        free(hdr);
        ds4_dflash_close(df);
        return NULL;
    }
    df->pred_codebook = (const uint16_t *)(data + p0);
    df->succ_codebook = (const uint16_t *)(data + s0);

    /* Plan packed linears (Q8_0 default = 272 MiB, or Q4_0 = 144 MiB via DS4_QWEN4_DFLASH_Q4=1) */
    df->is_q4_0 = getenv("DS4_QWEN4_DFLASH_Q4") != NULL;
    const uint64_t blk_bytes = df->is_q4_0 ? 18u : 34u;
    df_q8_job jobs[64];
    uint32_t n_jobs = 0;
    uint64_t q8_cur = 0;
    bool ok =
        df_plan_q8(hdr, data, data_len, "fc.weight",
                   DS4_DFLASH_HIDDEN, DS4_DFLASH_N_TAPS * DS4_DFLASH_HIDDEN, blk_bytes,
                   &q8_cur, &df->fc_off, jobs, &n_jobs, 64) &&
        df_plan_q8(hdr, data, data_len, "candidate_selector.hidden_projection.weight",
                   DS4_DFLASH_SEL_RANK, DS4_DFLASH_HIDDEN, blk_bytes,
                   &q8_cur, &df->sel_proj_off, jobs, &n_jobs, 64);

    for (uint32_t l = 0; l < DS4_DFLASH_N_LAYERS && ok; l++) {
        char k[128];
        ds4_dflash_layer_offs *lo = &df->layers[l];
        snprintf(k, sizeof(k), "layers.%u.self_attn.q_proj.weight", l);
        ok = ok && df_plan_q8(hdr, data, data_len, k, DS4_DFLASH_HIDDEN, DS4_DFLASH_HIDDEN, blk_bytes, &q8_cur, &lo->q_proj_off, jobs, &n_jobs, 64);
        snprintf(k, sizeof(k), "layers.%u.self_attn.k_proj.weight", l);
        ok = ok && df_plan_q8(hdr, data, data_len, k, DS4_DFLASH_N_KV_HEADS * DS4_DFLASH_HEAD_DIM, DS4_DFLASH_HIDDEN, blk_bytes, &q8_cur, &lo->k_proj_off, jobs, &n_jobs, 64);
        snprintf(k, sizeof(k), "layers.%u.self_attn.v_proj.weight", l);
        ok = ok && df_plan_q8(hdr, data, data_len, k, DS4_DFLASH_N_KV_HEADS * DS4_DFLASH_HEAD_DIM, DS4_DFLASH_HIDDEN, blk_bytes, &q8_cur, &lo->v_proj_off, jobs, &n_jobs, 64);
        snprintf(k, sizeof(k), "layers.%u.self_attn.o_proj.weight", l);
        ok = ok && df_plan_q8(hdr, data, data_len, k, DS4_DFLASH_HIDDEN, DS4_DFLASH_HIDDEN, blk_bytes, &q8_cur, &lo->o_proj_off, jobs, &n_jobs, 64);
        snprintf(k, sizeof(k), "layers.%u.mlp.gate_proj.weight", l);
        ok = ok && df_plan_q8(hdr, data, data_len, k, DS4_DFLASH_FF, DS4_DFLASH_HIDDEN, blk_bytes, &q8_cur, &lo->gate_proj_off, jobs, &n_jobs, 64);
        snprintf(k, sizeof(k), "layers.%u.mlp.up_proj.weight", l);
        ok = ok && df_plan_q8(hdr, data, data_len, k, DS4_DFLASH_FF, DS4_DFLASH_HIDDEN, blk_bytes, &q8_cur, &lo->up_proj_off, jobs, &n_jobs, 64);
        snprintf(k, sizeof(k), "layers.%u.mlp.down_proj.weight", l);
        ok = ok && df_plan_q8(hdr, data, data_len, k, DS4_DFLASH_HIDDEN, DS4_DFLASH_FF, blk_bytes, &q8_cur, &lo->down_proj_off, jobs, &n_jobs, 64);
        snprintf(k, sizeof(k), "layers.%u.attention_conv.kernel_projection.weight", l);
        ok = ok && df_plan_q8(hdr, data, data_len, k, DS4_DFLASH_CONV_OUT, DS4_DFLASH_HIDDEN, blk_bytes, &q8_cur, &lo->attn_conv_dyn_off, jobs, &n_jobs, 64);
        snprintf(k, sizeof(k), "layers.%u.mlp_conv.kernel_projection.weight", l);
        ok = ok && df_plan_q8(hdr, data, data_len, k, DS4_DFLASH_CONV_OUT, DS4_DFLASH_HIDDEN, blk_bytes, &q8_cur, &lo->mlp_conv_dyn_off, jobs, &n_jobs, 64);
    }

    if (!ok) {
        free(hdr);
        ds4_dflash_close(df);
        return NULL;
    }

    long ps = sysconf(_SC_PAGESIZE);
    const uint64_t page_sz = (ps > 0) ? (uint64_t)ps : 16384u;
    df->q8_bytes = df_align_up(q8_cur, page_sz);
    /* F32 norms + base conv kernels: < 512 KiB total */
    df->f32_bytes = df_align_up(1024u * 1024u, page_sz);
    if (posix_memalign(&df->q8_buf, (size_t)page_sz, (size_t)df->q8_bytes) != 0 ||
        posix_memalign(&df->f32_buf, (size_t)page_sz, (size_t)df->f32_bytes) != 0) {
        free(hdr);
        ds4_dflash_close(df);
        return NULL;
    }
    memset(df->f32_buf, 0, (size_t)df->f32_bytes);

    /* Unpack F32 norms + conv base kernels */
    uint64_t f32_cur = 0;
    ok = df_unpack_bf16_to_f32(hdr, data, data_len, "hidden_norm.weight", DS4_DFLASH_HIDDEN,
                               (uint8_t *)df->f32_buf, &f32_cur, &df->hidden_norm_off) &&
         df_unpack_bf16_to_f32(hdr, data, data_len, "norm.weight", DS4_DFLASH_HIDDEN,
                               (uint8_t *)df->f32_buf, &f32_cur, &df->final_norm_off);
    for (uint32_t l = 0; l < DS4_DFLASH_N_LAYERS && ok; l++) {
        char k[128];
        ds4_dflash_layer_offs *lo = &df->layers[l];
        snprintf(k, sizeof(k), "layers.%u.input_layernorm.weight", l);
        ok = ok && df_unpack_bf16_to_f32(hdr, data, data_len, k, DS4_DFLASH_HIDDEN, (uint8_t *)df->f32_buf, &f32_cur, &lo->input_ln_off);
        snprintf(k, sizeof(k), "layers.%u.post_attention_layernorm.weight", l);
        ok = ok && df_unpack_bf16_to_f32(hdr, data, data_len, k, DS4_DFLASH_HIDDEN, (uint8_t *)df->f32_buf, &f32_cur, &lo->post_ln_off);
        snprintf(k, sizeof(k), "layers.%u.self_attn.q_norm.weight", l);
        ok = ok && df_unpack_bf16_to_f32(hdr, data, data_len, k, DS4_DFLASH_HEAD_DIM, (uint8_t *)df->f32_buf, &f32_cur, &lo->q_norm_off);
        snprintf(k, sizeof(k), "layers.%u.self_attn.k_norm.weight", l);
        ok = ok && df_unpack_bf16_to_f32(hdr, data, data_len, k, DS4_DFLASH_HEAD_DIM, (uint8_t *)df->f32_buf, &f32_cur, &lo->k_norm_off);
        snprintf(k, sizeof(k), "layers.%u.attention_conv.base_kernel", l);
        ok = ok && df_unpack_bf16_to_f32(hdr, data, data_len, k, 2u * DS4_DFLASH_CONV_K * DS4_DFLASH_HIDDEN, (uint8_t *)df->f32_buf, &f32_cur, &lo->attn_conv_base_off);
        snprintf(k, sizeof(k), "layers.%u.mlp_conv.base_kernel", l);
        ok = ok && df_unpack_bf16_to_f32(hdr, data, data_len, k, 2u * DS4_DFLASH_CONV_K * DS4_DFLASH_HIDDEN, (uint8_t *)df->f32_buf, &f32_cur, &lo->mlp_conv_base_off);
    }
    free(hdr);
    if (!ok) {
        ds4_dflash_close(df);
        return NULL;
    }

    /* Multi-threaded BF16 -> Q8_0 packing (~0.15s on M4 Max) */
    for (uint32_t j = 0; j < n_jobs; j++) {
        jobs[j].dst_q8 = (uint8_t *)df->q8_buf + (uintptr_t)jobs[j].dst_q8;
    }
    const uint32_t n_threads = 8u;
    pthread_t th[8];
    df_pack_ctx ctx[8];
    for (uint32_t t = 0; t < n_threads; t++) {
        ctx[t] = (df_pack_ctx){ jobs, n_jobs, t, n_threads, df->is_q4_0 };
        pthread_create(&th[t], NULL, df_pack_worker, &ctx[t]);
    }
    for (uint32_t t = 0; t < n_threads; t++) pthread_join(th[t], NULL);

    fprintf(stderr, "ds4: DFlash2 block drafter loaded (%uL, %s %.1f MiB + mmap codebooks, M=%u)\n",
            DS4_DFLASH_N_LAYERS, df->is_q4_0 ? "Q4_0" : "Q8_0",
            (double)df->q8_bytes / (1024.0 * 1024.0), DS4_DFLASH_BLOCK_ROWS);
    return df;
}

void ds4_dflash_close(ds4_dflash *df) {
    if (!df) return;
    free(df->q8_buf);
    free(df->f32_buf);
    if (df->st_map && df->st_map != MAP_FAILED) munmap(df->st_map, (size_t)df->st_size);
    if (df->st_fd >= 0) close(df->st_fd);
    free(df);
}

void ds4_dflash_select_greedy(const ds4_dflash *df, int anchor, uint32_t n_drafts,
                              const int32_t *cand_ids, const float *unary,
                              const float *sel_proj, int *drafts_out) {
    int sender = anchor;
    for (uint32_t j = 0; j < n_drafts; j++) {
        const int32_t *cids = cand_ids + j * DS4_DFLASH_SEL_TOPK;
        const float *u = unary + j * DS4_DFLASH_SEL_TOPK;
        const float *proj = sel_proj + j * DS4_DFLASH_SEL_RANK;

        float svec[DS4_DFLASH_SEL_RANK];
        const bool valid_sender = (sender >= 0 && sender < DS4_DFLASH_VOCAB);
        if (valid_sender) {
            const uint16_t *pcode = df->pred_codebook + (uint64_t)(uint32_t)sender * DS4_DFLASH_SEL_RANK;
            for (uint32_t r = 0; r < DS4_DFLASH_SEL_RANK; r++) {
                svec[r] = df_bf16_to_f32(pcode[r]) * proj[r];
            }
        }

        int best_id = cids[0];
        float best_score = -1e30f;
        for (uint32_t c = 0; c < DS4_DFLASH_SEL_TOPK; c++) {
            const int32_t cid = cids[c];
            float score = u[c];
            if (valid_sender && cid >= 0 && cid < DS4_DFLASH_VOCAB) {
                const uint16_t *scode = df->succ_codebook + (uint64_t)(uint32_t)cid * DS4_DFLASH_SEL_RANK;
                float dot = 0.0f;
                for (uint32_t r = 0; r < DS4_DFLASH_SEL_RANK; r++) {
                    dot += svec[r] * df_bf16_to_f32(scode[r]);
                }
                score += dot;
            }
            if (score > best_score) {
                best_score = score;
                best_id = (int)cid;
            }
        }
        drafts_out[j] = best_id;
        sender = best_id;
    }
}
