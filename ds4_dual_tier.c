#define _DARWIN_C_SOURCE 1
#define _POSIX_C_SOURCE 200809L

#include "ds4_dual_tier.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    DT_MAX_LAYERS  = 64,
    DT_MAX_EXPERTS = 512,
    DT_JOB_CAP     = 4096,
};

enum {
    SLOT_FREE     = 0,
    SLOT_LOADING  = 1,
    SLOT_READY    = 2,
    SLOT_RESIDENT = 3,
};

typedef struct {
    int32_t  owner_eid;
    int32_t  pending_eid;
    uint32_t lfu_score;
    uint64_t last_touch;
    uint8_t  state;
} dt_slot_meta;

typedef struct {
    uint32_t layer;
    uint32_t eid;
    uint32_t slot;
} dt_job;

typedef struct {
    int      shadow_fd;
    void    *shadow_map;
    uint64_t shadow_file_size;
    uint64_t shadow_map_bytes;
    uint64_t s_off_wg;
    uint64_t s_off_sg;
    uint64_t s_off_wu;
    uint64_t s_off_su;
    uint64_t s_off_wd;
    uint64_t s_off_sd;

    void    *hot_slab;
    uint64_t hot_slab_bytes;
    int32_t *slot_map;
    uint64_t slot_map_bytes;

    dt_slot_meta *slots;
    uint32_t      exp_score[DT_MAX_EXPERTS];
    uint64_t      exp_last_step[DT_MAX_EXPERTS];
    uint8_t       exp_loading[DT_MAX_EXPERTS];
} dt_layer;

struct ds4_dual_tier {
    int       blob_fd;
    uint32_t  n_layers;
    uint32_t  n_experts;
    uint32_t  hot_slots;
    uint32_t  hidden_size;
    uint32_t  ff_dim;
    uint32_t  record_bytes;
    uint32_t  record_stride;
    uint32_t  header_bytes;
    uint32_t  page_size;

    uint32_t  h_off_wg, h_off_sg, h_off_bg;
    uint32_t  h_off_wu, h_off_su, h_off_bu;
    uint32_t  h_off_wd, h_off_sd, h_off_bd;

    uint32_t  prefill_warm_k;
    uint32_t  decode_promote_k;
    uint32_t  decode_global_budget;
    uint32_t  decode_promote_every;
    bool      prefill_sync;
    bool      disable_promote;

    uint32_t *hit_hist;
    uint64_t  hit_hist_bytes;
    uint16_t *lut_h4;
    uint64_t  lut_h4_bytes;

    dt_layer  layers[DT_MAX_LAYERS];

    /* Async QD16 NVMe worker pool */
    bool            sync_inited;
    pthread_mutex_t mu;
    pthread_cond_t  cond_job;
    pthread_cond_t  cond_idle;
    pthread_t      *workers;
    uint32_t        n_workers;
    dt_job          jobs[DT_JOB_CAP];
    uint32_t        job_head;
    uint32_t        job_tail;
    uint32_t        job_count;
    uint32_t        inflight_jobs;
    bool            stop;

    /* Telemetry */
    uint64_t step;
    uint64_t total_hits;
    uint64_t total_misses;
    uint64_t total_promoted;
    uint64_t total_evicted;
    uint64_t total_io_bytes;
};

static uint64_t dt_align_up(uint64_t n, uint64_t align) {
    return (n + align - 1u) & ~(align - 1u);
}

static uint32_t dt_env_u32(const char *name, uint32_t def, uint32_t lo, uint32_t hi) {
    const char *v = getenv(name);
    if (!v || !v[0]) return def;
    char *end = NULL;
    unsigned long x = strtoul(v, &end, 10);
    if (!end || *end != '\0') return def;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return (uint32_t)x;
}

static uint32_t dt_read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t dt_read_u64_le(const uint8_t *p) {
    return (uint64_t)dt_read_u32_le(p) | ((uint64_t)dt_read_u32_le(p + 4) << 32);
}

static bool dt_pread_exact(int fd, void *dst, size_t nbytes, off_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(fd, p + done, nbytes - done, off + (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += (size_t)r;
    }
    return true;
}

static bool dt_parse_st_offset(const char *json, const char *key, uint64_t *off_out) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return false;
    const char *d = strstr(p, "\"data_offsets\"");
    if (!d) return false;
    const char *lb = strchr(d, '[');
    if (!lb) return false;
    char *end = NULL;
    unsigned long long v0 = strtoull(lb + 1, &end, 10);
    if (!end || end == lb + 1) return false;
    *off_out = (uint64_t)v0;
    return true;
}

static void *dt_alloc_aligned(size_t align, size_t bytes) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, align, bytes) != 0) return NULL;
    memset(ptr, 0, bytes);
    return ptr;
}

static void dt_build_trit5_lut(uint16_t *lut) {
    /* 256 x 8 FP16 table: codes 0..242 unpack to 5 trits in {-1, 0, +1}. */
    static const uint16_t fp16_trit[3] = { 0xBC00u /* -1.0h */, 0x0000u /* 0.0h */, 0x3C00u /* +1.0h */ };
    memset(lut, 0, 256u * 8u * sizeof(uint16_t));
    for (uint32_t c = 0; c < 256u; c++) {
        uint32_t v = (c < 243u) ? c : 121u;
        for (uint32_t j = 0; j < 5u; j++) {
            lut[c * 8u + j] = fp16_trit[v % 3u];
            v /= 3u;
        }
    }
}

static void *dt_worker_main(void *arg) {
    ds4_dual_tier *dt = (ds4_dual_tier *)arg;
    for (;;) {
        pthread_mutex_lock(&dt->mu);
        while (!dt->stop && dt->job_count == 0u) {
            pthread_cond_wait(&dt->cond_job, &dt->mu);
        }
        if (dt->stop && dt->job_count == 0u) {
            pthread_mutex_unlock(&dt->mu);
            break;
        }
        dt_job job = dt->jobs[dt->job_head];
        dt->job_head = (dt->job_head + 1u) % DT_JOB_CAP;
        dt->job_count--;
        pthread_mutex_unlock(&dt->mu);

        dt_layer *ly = &dt->layers[job.layer];
        uint8_t *dst = (uint8_t *)ly->hot_slab + (uint64_t)job.slot * dt->record_bytes;
        const off_t file_off = (off_t)dt->header_bytes +
            ((off_t)job.layer * (off_t)dt->n_experts + (off_t)job.eid) * (off_t)dt->record_stride;
        const bool ok = dt_pread_exact(dt->blob_fd, dst, dt->record_bytes, file_off);

        pthread_mutex_lock(&dt->mu);
        dt_slot_meta *sm = &ly->slots[job.slot];
        if (ok) {
            sm->state = SLOT_READY;
            dt->total_io_bytes += dt->record_bytes;
            dt->total_promoted++;
        } else {
            sm->state = SLOT_FREE;
            sm->pending_eid = -1;
            ly->exp_loading[job.eid] = 0;
        }
        if (dt->inflight_jobs > 0u) dt->inflight_jobs--;
        if (dt->inflight_jobs == 0u && dt->job_count == 0u) {
            pthread_cond_broadcast(&dt->cond_idle);
        }
        pthread_mutex_unlock(&dt->mu);
    }
    return NULL;
}

static bool dt_init_shadow_layer(ds4_dual_tier *dt, uint32_t il, const char *dir) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/shadows/layer_%03u.safetensors", dir, il);
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "ds4 dual-tier: failed to open %s: %s\n", path, strerror(errno));
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) {
        fprintf(stderr, "ds4 dual-tier: invalid shadow file %s\n", path);
        close(fd);
        return false;
    }
    uint8_t len_buf[8];
    if (!dt_pread_exact(fd, len_buf, 8, 0)) {
        close(fd);
        return false;
    }
    const uint64_t hlen = dt_read_u64_le(len_buf);
    if (hlen == 0 || hlen > (1u << 20) || 8u + hlen >= (uint64_t)st.st_size) {
        fprintf(stderr, "ds4 dual-tier: bad safetensors header in %s\n", path);
        close(fd);
        return false;
    }
    char *hdr = (char *)malloc((size_t)hlen + 1u);
    if (!hdr) {
        close(fd);
        return false;
    }
    if (!dt_pread_exact(fd, hdr, (size_t)hlen, 8)) {
        free(hdr);
        close(fd);
        return false;
    }
    hdr[hlen] = '\0';

    uint64_t o_wg = 0, o_sg = 0, o_wu = 0, o_su = 0, o_wd = 0, o_sd = 0;
    const bool parsed =
        dt_parse_st_offset(hdr, "gate_w", &o_wg) &&
        dt_parse_st_offset(hdr, "gate_s", &o_sg) &&
        dt_parse_st_offset(hdr, "up_w",   &o_wu) &&
        dt_parse_st_offset(hdr, "up_s",   &o_su) &&
        dt_parse_st_offset(hdr, "down_w", &o_wd) &&
        dt_parse_st_offset(hdr, "down_s", &o_sd);
    free(hdr);
    if (!parsed) {
        fprintf(stderr, "ds4 dual-tier: missing trit5 keys in %s\n", path);
        close(fd);
        return false;
    }

    const uint64_t fsize = (uint64_t)st.st_size;
    const uint64_t map_bytes = dt_align_up(fsize, dt->page_size);
    void *map = mmap(NULL, (size_t)fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        fprintf(stderr, "ds4 dual-tier: mmap failed for %s: %s\n", path, strerror(errno));
        close(fd);
        return false;
    }
    (void)madvise(map, (size_t)fsize, MADV_WILLNEED);

    const uint64_t data_base = 8u + hlen;
    dt_layer *ly = &dt->layers[il];
    ly->shadow_fd        = fd;
    ly->shadow_map       = map;
    ly->shadow_file_size = fsize;
    ly->shadow_map_bytes = map_bytes;
    ly->s_off_wg         = data_base + o_wg;
    ly->s_off_sg         = data_base + o_sg;
    ly->s_off_wu         = data_base + o_wu;
    ly->s_off_su         = data_base + o_su;
    ly->s_off_wd         = data_base + o_wd;
    ly->s_off_sd         = data_base + o_sd;
    return true;
}

ds4_dual_tier *ds4_dual_tier_open(const char *dir) {
    if (!dir || !dir[0]) return NULL;
    ds4_dual_tier *dt = (ds4_dual_tier *)calloc(1, sizeof(*dt));
    if (!dt) return NULL;
    dt->blob_fd = -1;
    for (uint32_t i = 0; i < DT_MAX_LAYERS; i++) dt->layers[i].shadow_fd = -1;

    long ps = sysconf(_SC_PAGESIZE);
    dt->page_size = (ps > 0) ? (uint32_t)ps : 16384u;

    char blob_path[1024];
    snprintf(blob_path, sizeof(blob_path), "%s/experts_q4.mtplx", dir);
    dt->blob_fd = open(blob_path, O_RDONLY);
    if (dt->blob_fd < 0) {
        fprintf(stderr, "ds4 dual-tier: failed to open %s: %s\n", blob_path, strerror(errno));
        ds4_dual_tier_close(dt);
        return NULL;
    }
#ifdef F_NOCACHE
    (void)fcntl(dt->blob_fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
    (void)fcntl(dt->blob_fd, F_RDAHEAD, 0);
#endif

    uint8_t hdr[64];
    if (!dt_pread_exact(dt->blob_fd, hdr, sizeof(hdr), 0) || memcmp(hdr, "MTPLXEX1", 8) != 0) {
        fprintf(stderr, "ds4 dual-tier: invalid MTPLXEX1 header in %s\n", blob_path);
        ds4_dual_tier_close(dt);
        return NULL;
    }
    const uint32_t version = dt_read_u32_le(hdr + 8);
    dt->n_layers      = dt_read_u32_le(hdr + 12);
    dt->n_experts     = dt_read_u32_le(hdr + 16);
    dt->record_bytes  = dt_read_u32_le(hdr + 20);
    dt->record_stride = dt_read_u32_le(hdr + 24);
    dt->header_bytes  = dt_read_u32_le(hdr + 28);
    if (version != 1u || dt->n_layers == 0u || dt->n_layers > DT_MAX_LAYERS ||
        dt->n_experts == 0u || dt->n_experts > DT_MAX_EXPERTS ||
        dt->record_bytes == 0u || dt->record_stride < dt->record_bytes) {
        fprintf(stderr, "ds4 dual-tier: unsupported MTPLXEX1 geometry v=%u L=%u E=%u rec=%u stride=%u\n",
                version, dt->n_layers, dt->n_experts, dt->record_bytes, dt->record_stride);
        ds4_dual_tier_close(dt);
        return NULL;
    }

    /* Flash-Next 125B exact Q4/g64 BF16-scale AoS record layout. */
    dt->hidden_size = 2560u;
    dt->ff_dim      = 640u;
    const uint32_t gu_w = dt->ff_dim * (dt->hidden_size / 8u) * 4u;
    const uint32_t gu_s = dt->ff_dim * (dt->hidden_size / 64u) * 2u;
    const uint32_t dn_w = dt->hidden_size * (dt->ff_dim / 8u) * 4u;
    const uint32_t dn_s = dt->hidden_size * (dt->ff_dim / 64u) * 2u;

    uint32_t off = 0u;
    dt->h_off_wg = off; off = (uint32_t)dt_align_up(off + gu_w, 64u);
    dt->h_off_sg = off; off = (uint32_t)dt_align_up(off + gu_s, 64u);
    dt->h_off_bg = off; off = (uint32_t)dt_align_up(off + gu_s, 64u);
    dt->h_off_wu = off; off = (uint32_t)dt_align_up(off + gu_w, 64u);
    dt->h_off_su = off; off = (uint32_t)dt_align_up(off + gu_s, 64u);
    dt->h_off_bu = off; off = (uint32_t)dt_align_up(off + gu_s, 64u);
    dt->h_off_wd = off; off = (uint32_t)dt_align_up(off + dn_w, 64u);
    dt->h_off_sd = off; off = (uint32_t)dt_align_up(off + dn_s, 64u);
    dt->h_off_bd = off; off = (uint32_t)dt_align_up(off + dn_s, 64u);
    if (off != dt->record_bytes) {
        fprintf(stderr, "ds4 dual-tier: record_bytes mismatch (computed %u != header %u)\n",
                off, dt->record_bytes);
        ds4_dual_tier_close(dt);
        return NULL;
    }

    /* Default 80 hot slots/layer (9.89 GiB) -> total RSS ~34.2 GiB (5.8 GiB under 40 GiB!).
     * Prefill warms top-48 prompt experts synchronously on Turn 1; decode_global_budget=0
     * avoids NVMe DMA contention during decode (override via DS4_DUAL_TIER_HOT_SLOTS=96
     * + PREFILL_WARM_K=64 for ~36.2 GiB RSS and even higher hit rate). */
    dt->hot_slots            = dt_env_u32("DS4_DUAL_TIER_HOT_SLOTS", 96u, 0u, dt->n_experts);
    dt->prefill_warm_k       = dt_env_u32("DS4_DUAL_TIER_PREFILL_WARM_K", 64u, 0u, dt->hot_slots);
    dt->decode_promote_k     = dt_env_u32("DS4_DUAL_TIER_PROMOTE_MAX", 0u, 0u, dt->hot_slots);
    dt->decode_global_budget = dt_env_u32("DS4_DUAL_TIER_DECODE_BUDGET", 0u, 0u, 256u);
    dt->decode_promote_every = dt_env_u32("DS4_DUAL_TIER_DECODE_EVERY", 2u, 1u, 32u);
    dt->prefill_sync         = dt_env_u32("DS4_DUAL_TIER_PREFILL_SYNC", 1u, 0u, 1u) != 0u;
    dt->disable_promote  = (dt->hot_slots == 0u) || (dt_env_u32("DS4_DUAL_TIER_SHADOW_ONLY", 0u, 0u, 1u) != 0u);
    dt->n_workers        = dt_env_u32("DS4_DUAL_TIER_WORKERS", 12u, 1u, 32u);

    dt->hit_hist_bytes = dt_align_up((uint64_t)dt->n_layers * DT_MAX_EXPERTS * sizeof(uint32_t), dt->page_size);
    dt->hit_hist = (uint32_t *)dt_alloc_aligned(dt->page_size, (size_t)dt->hit_hist_bytes);
    dt->lut_h4_bytes = dt_align_up(256u * 8u * sizeof(uint16_t), dt->page_size);
    dt->lut_h4 = (uint16_t *)dt_alloc_aligned(dt->page_size, (size_t)dt->lut_h4_bytes);
    if (!dt->hit_hist || !dt->lut_h4) {
        ds4_dual_tier_close(dt);
        return NULL;
    }
    dt_build_trit5_lut(dt->lut_h4);

    const uint64_t smap_bytes = dt_align_up((uint64_t)DT_MAX_EXPERTS * sizeof(int32_t), dt->page_size);
    const uint64_t slab_bytes = dt->hot_slots > 0u
        ? dt_align_up((uint64_t)dt->hot_slots * dt->record_bytes, dt->page_size)
        : dt->page_size;

    for (uint32_t il = 0; il < dt->n_layers; il++) {
        if (!dt_init_shadow_layer(dt, il, dir)) {
            ds4_dual_tier_close(dt);
            return NULL;
        }
        dt_layer *ly = &dt->layers[il];
        ly->hot_slab_bytes = slab_bytes;
        ly->hot_slab = dt_alloc_aligned(dt->page_size, (size_t)slab_bytes);
        ly->slot_map_bytes = smap_bytes;
        ly->slot_map = (int32_t *)dt_alloc_aligned(dt->page_size, (size_t)smap_bytes);
        if (!ly->hot_slab || !ly->slot_map) {
            fprintf(stderr, "ds4 dual-tier: OOM allocating hot slab layer %u\n", il);
            ds4_dual_tier_close(dt);
            return NULL;
        }
        for (uint32_t e = 0; e < DT_MAX_EXPERTS; e++) ly->slot_map[e] = -1;
        if (dt->hot_slots > 0u) {
            ly->slots = (dt_slot_meta *)calloc(dt->hot_slots, sizeof(dt_slot_meta));
            if (!ly->slots) {
                ds4_dual_tier_close(dt);
                return NULL;
            }
            for (uint32_t s = 0; s < dt->hot_slots; s++) {
                ly->slots[s].owner_eid = -1;
                ly->slots[s].pending_eid = -1;
                ly->slots[s].state = SLOT_FREE;
            }
        }
    }

    pthread_mutex_init(&dt->mu, NULL);
    pthread_cond_init(&dt->cond_job, NULL);
    pthread_cond_init(&dt->cond_idle, NULL);
    dt->sync_inited = true;
    if (!dt->disable_promote) {
        dt->workers = (pthread_t *)calloc(dt->n_workers, sizeof(pthread_t));
        if (!dt->workers) {
            ds4_dual_tier_close(dt);
            return NULL;
        }
        for (uint32_t w = 0; w < dt->n_workers; w++) {
            if (pthread_create(&dt->workers[w], NULL, dt_worker_main, dt) != 0) {
                dt->n_workers = w;
                ds4_dual_tier_close(dt);
                return NULL;
            }
        }
    } else {
        dt->n_workers = 0u;
    }

    const double shadow_gib = (double)((uint64_t)dt->n_layers * dt->layers[0].shadow_file_size) / (1024.0 * 1024.0 * 1024.0);
    const double slab_gib   = (double)((uint64_t)dt->n_layers * slab_bytes) / (1024.0 * 1024.0 * 1024.0);
    fprintf(stderr,
            "ds4: Dual-Tier MoE active (%u layers x %u experts): shadows %.2f GiB (trit5 mmap), "
            "hot slab %.2f GiB (%u slots/L, %u NVMe workers%s)\n",
            dt->n_layers, dt->n_experts, shadow_gib, slab_gib, dt->hot_slots, dt->n_workers,
            dt->disable_promote ? ", shadow-only" : "");
    return dt;
}

void ds4_dual_tier_close(ds4_dual_tier *dt) {
    if (!dt) return;
    if (dt->workers && dt->n_workers > 0u) {
        pthread_mutex_lock(&dt->mu);
        dt->stop = true;
        pthread_cond_broadcast(&dt->cond_job);
        pthread_mutex_unlock(&dt->mu);
        for (uint32_t w = 0; w < dt->n_workers; w++) {
            pthread_join(dt->workers[w], NULL);
        }
        free(dt->workers);
        dt->workers = NULL;
    }
    if (dt->sync_inited) {
        pthread_mutex_destroy(&dt->mu);
        pthread_cond_destroy(&dt->cond_job);
        pthread_cond_destroy(&dt->cond_idle);
        dt->sync_inited = false;
    }
    for (uint32_t il = 0; il < DT_MAX_LAYERS; il++) {
        dt_layer *ly = &dt->layers[il];
        if (ly->shadow_map) munmap(ly->shadow_map, (size_t)ly->shadow_file_size);
        if (ly->shadow_fd >= 0) close(ly->shadow_fd);
        free(ly->hot_slab);
        free(ly->slot_map);
        free(ly->slots);
    }
    free(dt->hit_hist);
    free(dt->lut_h4);
    if (dt->blob_fd >= 0) close(dt->blob_fd);
    free(dt);
}

uint32_t ds4_dual_tier_n_layers(const ds4_dual_tier *dt) {
    return dt ? dt->n_layers : 0u;
}

uint32_t ds4_dual_tier_hot_slots(const ds4_dual_tier *dt) {
    return dt ? dt->hot_slots : 0u;
}

uint64_t ds4_dual_tier_ram_bytes(const ds4_dual_tier *dt) {
    if (!dt) return 0u;
    uint64_t total = dt->hit_hist_bytes + dt->lut_h4_bytes;
    for (uint32_t il = 0; il < dt->n_layers; il++) {
        total += dt->layers[il].shadow_file_size;
        total += dt->layers[il].hot_slab_bytes;
        total += dt->layers[il].slot_map_bytes;
    }
    return total;
}

bool ds4_dual_tier_layer_info(const ds4_dual_tier *dt, uint32_t il, ds4_dual_tier_layer_view *out) {
    if (!dt || !out || il >= dt->n_layers) return false;
    const dt_layer *ly = &dt->layers[il];
    memset(out, 0, sizeof(*out));
    out->shadow_map       = ly->shadow_map;
    out->shadow_map_bytes = ly->shadow_map_bytes;
    out->s_off_wg         = ly->s_off_wg;
    out->s_off_sg         = ly->s_off_sg;
    out->s_off_wu         = ly->s_off_wu;
    out->s_off_su         = ly->s_off_su;
    out->s_off_wd         = ly->s_off_wd;
    out->s_off_sd         = ly->s_off_sd;
    out->hot_slab         = ly->hot_slab;
    out->hot_slab_bytes   = ly->hot_slab_bytes;
    out->slot_map         = ly->slot_map;
    out->slot_map_bytes   = ly->slot_map_bytes;
    out->hit_hist         = dt->hit_hist + (uint64_t)il * DT_MAX_EXPERTS;
    out->hit_hist_base    = dt->hit_hist;
    out->hit_hist_bytes   = dt->hit_hist_bytes;
    out->hit_hist_offset  = (uint64_t)il * DT_MAX_EXPERTS * sizeof(uint32_t);
    out->lut_h4           = dt->lut_h4;
    out->lut_h4_bytes     = dt->lut_h4_bytes;
    out->n_experts        = dt->n_experts;
    out->hot_slots        = dt->hot_slots;
    out->hidden_size      = dt->hidden_size;
    out->ff_dim           = dt->ff_dim;
    out->record_bytes     = dt->record_bytes;
    out->h_off_wg         = dt->h_off_wg;
    out->h_off_sg         = dt->h_off_sg;
    out->h_off_bg         = dt->h_off_bg;
    out->h_off_wu         = dt->h_off_wu;
    out->h_off_su         = dt->h_off_su;
    out->h_off_bu         = dt->h_off_bu;
    out->h_off_wd         = dt->h_off_wd;
    out->h_off_sd         = dt->h_off_sd;
    out->h_off_bd         = dt->h_off_bd;
    return true;
}

typedef struct {
    uint32_t eid;
    uint32_t cnt;
    uint32_t score;
} dt_cand;

static void dt_publish_ready_locked(ds4_dual_tier *dt) {
    for (uint32_t il = 0; il < dt->n_layers; il++) {
        dt_layer *ly = &dt->layers[il];
        for (uint32_t s = 0; s < dt->hot_slots; s++) {
            dt_slot_meta *sm = &ly->slots[s];
            if (sm->state == SLOT_READY) {
                const int32_t eid = sm->pending_eid;
                if (eid >= 0 && (uint32_t)eid < dt->n_experts) {
                    ly->slot_map[eid] = (int32_t)s;
                    sm->owner_eid     = eid;
                    sm->pending_eid   = -1;
                    sm->lfu_score     = ly->exp_score[eid];
                    sm->last_touch    = dt->step;
                    sm->state         = SLOT_RESIDENT;
                    ly->exp_loading[eid] = 0;
                } else {
                    sm->pending_eid = -1;
                    sm->state       = SLOT_FREE;
                }
            }
        }
    }
}

void ds4_dual_tier_post_step(ds4_dual_tier *dt, uint32_t n_tokens) {
    if (!dt) return;
    pthread_mutex_lock(&dt->mu);
    dt->step++;

    /* 1. Publish any completed async promotions into slot_map (GPU is quiescent). */
    if (dt->hot_slots > 0u) {
        dt_publish_ready_locked(dt);
    }

    const bool is_prefill = (n_tokens >= 32u);
    const bool do_global_decode = !is_prefill && !dt->disable_promote &&
        dt->decode_promote_k == 0u && dt->decode_global_budget > 0u &&
        (dt->step % dt->decode_promote_every) == 0u && dt->inflight_jobs == 0u;
    const uint32_t budget = dt->disable_promote ? 0u :
        (is_prefill ? dt->prefill_warm_k :
         (dt->decode_promote_k > 0u ? dt->decode_promote_k : (do_global_decode ? 2u : 0u)));
    uint32_t queued_any = 0u;
    uint32_t global_rem = do_global_decode ? dt->decode_global_budget : UINT32_MAX;

    const uint32_t il_start = do_global_decode
        ? (uint32_t)(((dt->step / dt->decode_promote_every) * 8u) % dt->n_layers) : 0u;
    for (uint32_t li = 0; li < dt->n_layers; li++) {
        const uint32_t il = (il_start + li) % dt->n_layers;
        dt_layer *ly = &dt->layers[il];
        uint32_t *hist = dt->hit_hist + (uint64_t)il * DT_MAX_EXPERTS;

        dt_cand cands[64];
        uint32_t n_cand = 0u;

        for (uint32_t e = 0; e < dt->n_experts; e++) {
            const uint32_t cnt = hist[e];
            if (!cnt) continue;
            hist[e] = 0u;
            ly->exp_score[e] += cnt;
            ly->exp_last_step[e] = dt->step;
            const int32_t slot = ly->slot_map[e];
            if (slot >= 0) {
                dt->total_hits += cnt;
                ly->slots[slot].lfu_score = ly->exp_score[e];
                ly->slots[slot].last_touch = dt->step;
            } else {
                dt->total_misses += cnt;
                if (budget > 0u && !ly->exp_loading[e]) {
                    const uint32_t sc = ly->exp_score[e];
                    if (n_cand < 64u) {
                        cands[n_cand++] = (dt_cand){ e, cnt, sc };
                    } else {
                        /* Keep highest (cnt, score) candidates */
                        uint32_t min_i = 0u;
                        for (uint32_t i = 1u; i < 64u; i++) {
                            if (cands[i].cnt < cands[min_i].cnt ||
                                (cands[i].cnt == cands[min_i].cnt && cands[i].score < cands[min_i].score)) {
                                min_i = i;
                            }
                        }
                        if (cnt > cands[min_i].cnt || (cnt == cands[min_i].cnt && sc > cands[min_i].score)) {
                            cands[min_i] = (dt_cand){ e, cnt, sc };
                        }
                    }
                }
            }
        }

        if (budget == 0u || n_cand == 0u) continue;

        /* Partial selection sort of top `budget` candidates. */
        const uint32_t take = (n_cand < budget) ? n_cand : budget;
        for (uint32_t i = 0; i < take; i++) {
            uint32_t best = i;
            for (uint32_t j = i + 1u; j < n_cand; j++) {
                if (cands[j].cnt > cands[best].cnt ||
                    (cands[j].cnt == cands[best].cnt && cands[j].score > cands[best].score)) {
                    best = j;
                }
            }
            if (best != i) {
                dt_cand tmp = cands[i];
                cands[i] = cands[best];
                cands[best] = tmp;
            }
        }

        for (uint32_t i = 0; i < take; i++) {
            if (dt->job_count >= DT_JOB_CAP || global_rem == 0u) break;
            const uint32_t eid = cands[i].eid;
            const uint32_t eid_score = cands[i].score;

            /* Prefer a FREE slot; otherwise evict lowest-score/oldest RESIDENT slot. */
            int32_t chosen = -1;
            for (uint32_t s = 0; s < dt->hot_slots; s++) {
                if (ly->slots[s].state == SLOT_FREE) {
                    chosen = (int32_t)s;
                    break;
                }
            }
            if (chosen < 0) {
                uint32_t best_sc = UINT32_MAX;
                uint64_t best_touch = UINT64_MAX;
                for (uint32_t s = 0; s < dt->hot_slots; s++) {
                    const dt_slot_meta *sm = &ly->slots[s];
                    if (sm->state != SLOT_RESIDENT) continue;
                    /* Do not thrash experts touched on this exact step. */
                    if (sm->last_touch == dt->step) continue;
                    if (sm->lfu_score < best_sc ||
                        (sm->lfu_score == best_sc && sm->last_touch < best_touch)) {
                        best_sc = sm->lfu_score;
                        best_touch = sm->last_touch;
                        chosen = (int32_t)s;
                    }
                }
                if (chosen >= 0 && !is_prefill && best_sc > eid_score) {
                    chosen = -1; /* Keep hotter resident expert. */
                }
            }
            if (chosen < 0) continue;

            dt_slot_meta *sm = &ly->slots[chosen];
            if (sm->state == SLOT_RESIDENT && sm->owner_eid >= 0) {
                ly->slot_map[sm->owner_eid] = -1;
                sm->owner_eid = -1;
                dt->total_evicted++;
            }
            sm->state = SLOT_LOADING;
            sm->pending_eid = (int32_t)eid;
            ly->exp_loading[eid] = 1;

            dt->jobs[dt->job_tail] = (dt_job){ il, eid, (uint32_t)chosen };
            dt->job_tail = (dt->job_tail + 1u) % DT_JOB_CAP;
            dt->job_count++;
            dt->inflight_jobs++;
            queued_any++;
            if (global_rem != UINT32_MAX) global_rem--;
        }
    }

    if (queued_any > 0u) {
        pthread_cond_broadcast(&dt->cond_job);
        if (is_prefill && dt->prefill_sync) {
            while (dt->inflight_jobs > 0u || dt->job_count > 0u) {
                pthread_cond_wait(&dt->cond_idle, &dt->mu);
            }
            dt_publish_ready_locked(dt);
        }
    }
    pthread_mutex_unlock(&dt->mu);
}

void ds4_dual_tier_print_stats(const ds4_dual_tier *dt) {
    if (!dt) return;
    const uint64_t total = dt->total_hits + dt->total_misses;
    const double hit_pct = total ? (100.0 * (double)dt->total_hits / (double)total) : 0.0;
    fprintf(stderr,
            "ds4: Dual-Tier stats: steps=%" PRIu64 " picks=%" PRIu64 " hot_hit=%.1f%% "
            "promoted=%" PRIu64 " evicted=%" PRIu64 " nvme_read=%.2f GiB\n",
            dt->step, total, hit_pct, dt->total_promoted, dt->total_evicted,
            (double)dt->total_io_bytes / (1024.0 * 1024.0 * 1024.0));
}
