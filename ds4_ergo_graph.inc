/* Native Ergo graph shared by Metal, CUDA and ROCm. Only the resident tensors
 * are copied to the accelerator. The two routed matrices come from explicit
 * pread calls into host-accessible GPU buffers owned by the expert cache. */
#include "ds4_ergo_gpu.h"
#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/param.h>
#endif
enum { ERGO_MAX_WORKERS = 16 };
enum ergo_trunk_quant {
    ERGO_TQ_BF16 = 0,
    ERGO_TQ_Q8 = 1,
    ERGO_TQ_MIXED = 2,
    ERGO_TQ_Q4 = 3,
    ERGO_TQ_Q4_ALL = 4,
};
enum ergo_weight {
    E_AN,
    E_QKV,
    E_QN,
    E_KN,
    E_O,
    E_AP,
    E_AR,
    E_FN,
    E_FP,
    E_FR,
    E_UP,
    E_DOWN,
    E_ROUTER,
    E_BIAS,
    E_EXPN,
    E_SHARED,
    E_UPX,
    E_DOWNX,
    E_WEIGHT_COUNT
};
typedef struct {
    ds4_gpu_tensor *w[E_WEIGHT_COUNT];
    uint8_t wt[E_WEIGHT_COUNT];
    const ds4_tensor *up, *down;
    const float *bias;
} ergo_layer;
typedef struct ergo_model {
    pthread_mutex_t budget_lock;
    ergo_layer *layers;
    ds4_gpu_tensor *output, *norm;
    const ds4_tensor *embedding;
    uint32_t shared;
    uint8_t output_type;
    int trunk_quant_mode;
    bool dense_resident;
    uint64_t budget, resident, up_bytes, down_bytes;
} ergo_model;
typedef struct {
    ds4_gpu_tensor *up, *down;
    void *up_ptr, *down_ptr;
    uint64_t age;
    float freq;
    int key;
} ergo_slot;
/* A single I/O job reads one contiguous tensor span (up or down). Splitting
 * up and down into separate jobs doubles NVMe queue depth (up to QD16) during
 * decode when only 4-8 experts miss per layer. */
typedef struct {
    uint64_t off, bytes;
    void *ptr;
    uint32_t index;
    uint8_t parts_needed; /* 2 for split up+down expert, 1 for single-part job */
} ergo_job;
typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t work, finished;
    pthread_t workers[ERGO_MAX_WORKERS];
    int nworkers, started, fd, direct_fd;
    bool use_direct, direct_decode, direct_failed;
    uint64_t direct_bytes;
    bool stop, error;
    ergo_job *jobs;
    uint8_t *parts_done;
    uint32_t *done, head, end, total_items, completed;
    uint64_t up_bytes, down_bytes;
    ergo_slot *slots;
} ergo_io;
typedef struct ergo_session {
    ergo_model *m;
    ds4_gpu_tensor **kv;
    ds4_gpu_tensor *rope, *state, *norm, *qkv, *q, *attn, *branch, *mid, *shared, *expert_x, *expert_y;
    ds4_gpu_tensor *routes, *map, *scores, *prob, *head;
    ergo_io io;
    ergo_slot banks[2]; /* Last 2*n cache entries are views when allocated. */
    uint32_t batch, nslots, ctx;
    bool failed;
    uint64_t reserved;
    int *directory, *map_host;
    float *scores_host, *prob_host, *emb_host;
    uint64_t epoch, read_bytes, hits, misses, staged_reads, staged_used;
    bool use_lfu;
    float lfu_alpha, lfu_decay;
    int max_cold_misses;
    float cold_weight_min;
    uint64_t dropped_cold_experts, decode_steps, prefill_steps;
    double dropped_weight_sum, total_weight_sum;
    double io_wait_sec, gpu_compute_sec;
} ergo_session;

static uint64_t ergo_phys_footprint_bytes(void) {
#ifdef __APPLE__
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS)
        return (uint64_t)info.phys_footprint;
#endif
    return 0;
}

static int ergo_open_nocache_fd(int base_fd) {
    if (base_fd < 0)
        return -1;
#ifdef __APPLE__
    const char *disable = getenv("DS4_ERGO_NO_DIRECT");
    if (disable && disable[0] && disable[0] != '0')
        return -1;
    char path[MAXPATHLEN];
    if (fcntl(base_fd, F_GETPATH, path) != 0)
        return -1;
    int dfd = open(path, O_RDONLY | O_CLOEXEC);
    if (dfd < 0)
        return -1;
    if (fcntl(dfd, F_NOCACHE, 1) != 0) {
        close(dfd);
        return -1;
    }
    (void)fcntl(dfd, F_RDAHEAD, 0);
    return dfd;
#elif defined(__linux__) && defined(O_DIRECT)
    char file[64];
    snprintf(file, sizeof(file), "/proc/self/fd/%d", base_fd);
    return open(file, O_RDONLY | O_DIRECT | O_CLOEXEC);
#else
    return -1;
#endif
}

static uint16_t ergo_f32_to_f16(float f) {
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

static inline float ergo_bf16_u16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static void ergo_quant_bf16_rows_q8_0(const uint16_t *src, uint8_t *dst, uint32_t nrows, uint32_t ncols) {
    const uint32_t nblk_row = ncols / 32;
    for (uint32_t r = 0; r < nrows; r++) {
        const uint16_t *row_in = src + (size_t)r * ncols;
        uint8_t *out = dst + (size_t)r * nblk_row * 34;
        for (uint32_t b = 0; b < nblk_row; b++) {
            float x[32];
            float amax = 0.0f;
            const uint16_t *in = row_in + (size_t)b * 32;
            for (int j = 0; j < 32; j++) {
                float v = ergo_bf16_u16_to_f32(in[j]);
                x[j] = v;
                float av = fabsf(v);
                if (av > amax)
                    amax = av;
            }
            const float d = amax / 127.0f;
            const float id = d ? 1.0f / d : 0.0f;
            const uint16_t hd = ergo_f32_to_f16(d);
            memcpy(out, &hd, 2);
            int8_t *qs = (int8_t *)(out + 2);
            for (int j = 0; j < 32; j++) {
                float v = x[j] * id;
                int q = (int)lrintf(v);
                if (q > 127)
                    q = 127;
                else if (q < -127)
                    q = -127;
                qs[j] = (int8_t)q;
            }
            out += 34;
        }
    }
}

static void ergo_quant_bf16_rows_q4_1(const uint16_t *src, uint8_t *dst, uint32_t nrows, uint32_t ncols) {
    const uint32_t nblk_row = ncols / 32;
    for (uint32_t r = 0; r < nrows; r++) {
        const uint16_t *row_in = src + (size_t)r * ncols;
        uint8_t *out = dst + (size_t)r * nblk_row * 20;
        for (uint32_t b = 0; b < nblk_row; b++) {
            float x[32];
            float vmin = FLT_MAX;
            float vmax = -FLT_MAX;
            const uint16_t *in = row_in + (size_t)b * 32;
            for (int j = 0; j < 32; j++) {
                float v = ergo_bf16_u16_to_f32(in[j]);
                x[j] = v;
                if (v < vmin)
                    vmin = v;
                if (v > vmax)
                    vmax = v;
            }
            const float d = (vmax - vmin) / 15.0f;
            const float id = d ? 1.0f / d : 0.0f;
            const uint16_t hd = ergo_f32_to_f16(d);
            const uint16_t hm = ergo_f32_to_f16(vmin);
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

typedef struct {
    const uint16_t *src;
    uint8_t *dst;
    uint32_t ncols, row0, nrows;
    uint8_t target_type;
} ergo_qtask;

static void *ergo_qtask_run(void *arg) {
    ergo_qtask *qt = arg;
    const uint64_t row_bytes = (uint64_t)(qt->ncols / 32) * (qt->target_type == 8 ? 34 : 20);
    if (qt->target_type == 8)
        ergo_quant_bf16_rows_q8_0(qt->src + (size_t)qt->row0 * qt->ncols,
                                  qt->dst + (size_t)qt->row0 * row_bytes, qt->nrows, qt->ncols);
    else
        ergo_quant_bf16_rows_q4_1(qt->src + (size_t)qt->row0 * qt->ncols,
                                  qt->dst + (size_t)qt->row0 * row_bytes, qt->nrows, qt->ncols);
    return NULL;
}

static uint64_t ergo_quant_tensor_bytes(const ds4_tensor *t, uint8_t target_type) {
    if (!t || target_type == t->type)
        return t ? t->bytes : 0;
    if (t->type == 30 && t->ndim == 2 && (target_type == 8 || target_type == 3)) {
        uint64_t ncols = t->dim[0], nrows = t->dim[1];
        uint64_t blk_bytes = target_type == 8 ? 34 : 20;
        return nrows * (ncols / 32) * blk_bytes;
    }
    return t->bytes;
}

static uint8_t ergo_target_weight_type(int mode, int weight_idx, bool is_output) {
    if (mode == ERGO_TQ_BF16)
        return 30;
    if (is_output)
        return mode == ERGO_TQ_Q4_ALL ? 3 : 8;
    switch (weight_idx) {
    case E_ROUTER:
        return 30; /* Keep router BF16 (0.25 GiB) for exact routing. */
    case E_QKV:
    case E_O:
        return (mode == ERGO_TQ_Q4 || mode == ERGO_TQ_Q4_ALL) ? 3 : 8;
    case E_UP:
    case E_DOWN:
        return mode == ERGO_TQ_Q8 ? 8 : 3;
    default:
        return 30;
    }
}

static const char *ergo_trunk_quant_name(int mode) {
    switch (mode) {
    case ERGO_TQ_Q8: return "q8";
    case ERGO_TQ_MIXED: return "mixed";
    case ERGO_TQ_Q4: return "q4";
    case ERGO_TQ_Q4_ALL: return "q4_all";
    default: return "bf16";
    }
}

static int ergo_parse_trunk_quant_env(bool *explicit_mode) {
    *explicit_mode = false;
    const char *env = getenv("DS4_ERGO_TRUNK_QUANT");
    if (!env || !env[0] || strcmp(env, "auto") == 0)
        return -1;
    *explicit_mode = true;
    if (strcmp(env, "bf16") == 0 || strcmp(env, "0") == 0)
        return ERGO_TQ_BF16;
    if (strcmp(env, "q8") == 0 || strcmp(env, "q8_0") == 0)
        return ERGO_TQ_Q8;
    if (strcmp(env, "mixed") == 0)
        return ERGO_TQ_MIXED;
    if (strcmp(env, "q4") == 0 || strcmp(env, "q4_1") == 0)
        return ERGO_TQ_Q4;
    if (strcmp(env, "q4_all") == 0)
        return ERGO_TQ_Q4_ALL;
    fprintf(stderr, "ds4: unknown DS4_ERGO_TRUNK_QUANT=%s (want auto|bf16|q8|mixed|q4|q4_all); using auto\n",
            env);
    *explicit_mode = false;
    return -1;
}

static bool ergo_read(int fd, uint64_t off, uint64_t bytes, void *target) {
    char *p = target;
    while (bytes) {
        size_t chunk = (size_t)(bytes < (16u << 20) ? bytes : (16u << 20));
        ssize_t got = pread(fd, p, chunk, (off_t)off);
        if (got < 0 && errno == EINTR)
            continue;
        if (got <= 0)
            return false;
        p += got;
        off += (uint64_t)got;
        bytes -= (uint64_t)got;
    }
    return true;
}

/* Keep macOS file reads in ordinary pageable memory. Each SSD worker
 * reuses one bounded buffer, then publishes the completed Metal allocation.
 * The resident weights are copied once before inference starts. */
/* A complete routed projection fits in one buffered read on the production model. */
enum { ERGO_FILE_BUFFER = 16 * 1024 * 1024 };
static bool ergo_read_weights(int fd, uint64_t off, uint64_t bytes, void *target, void *staging) {
#ifdef __APPLE__
    size_t cap = bytes < ERGO_FILE_BUFFER ? (size_t)bytes : ERGO_FILE_BUFFER;
    void *buffer = staging ? staging : malloc(cap);
    if (!buffer)
        return false;
    unsigned char *dst = target;
    bool ok = true;
    while (bytes) {
        size_t n = bytes < cap ? (size_t)bytes : cap;
        if (!ergo_read(fd, off, n, buffer)) {
            ok = false;
            break;
        }
        memcpy(dst, buffer, n);
        dst += n;
        off += n;
        bytes -= n;
    }
    if (!staging)
        free(buffer);
    return ok;
#else
    (void)staging;
    return ergo_read(fd, off, bytes, target);
#endif
}

/* An aligned pread can fill the GPU-visible expert slot directly. On macOS,
 * F_NOCACHE + F_RDAHEAD=0 avoids unified page-cache bloat and reads straight
 * into shared Metal buffers without a staging memcpy. */
static bool ergo_read_expert(int fd, int *direct, uint64_t off, uint64_t bytes, void *target,
                             uint64_t *from_direct, void *staging) {
    if (*direct >= 0) {
#ifdef __APPLE__
        if (ergo_read(*direct, off, bytes, target)) {
            *from_direct += bytes;
            return true;
        }
        /* Fallback through staging buffer while still bypassing page cache. */
        if (ergo_read_weights(*direct, off, bytes, target, staging)) {
            *from_direct += bytes;
            return true;
        }
        *direct = -1;
#else
        if (!((off | bytes | (uintptr_t)target) & 4095)) {
            if (ergo_read(*direct, off, bytes, target)) {
                *from_direct += bytes;
                return true;
            }
            *direct = -1;
        }
#endif
    }
    return ergo_read_weights(fd, off, bytes, target, staging);
}

static void *ergo_reader(void *arg) {
    ergo_io *io = arg;
    void *staging = NULL;
#ifdef __APPLE__
    if (io->direct_fd < 0)
        staging = malloc(ERGO_FILE_BUFFER);
#endif
    for (;;) {
        pthread_mutex_lock(&io->lock);
        while (io->head == io->end && !io->stop)
            pthread_cond_wait(&io->work, &io->lock);
        if (io->stop) {
            pthread_mutex_unlock(&io->lock);
            free(staging);
            return NULL;
        }
        ergo_job job = io->jobs[io->head++];
        uint64_t from_direct = 0;
        int preferred = io->use_direct && !io->direct_failed ? io->direct_fd : -1;
        int direct = preferred;
        pthread_mutex_unlock(&io->lock);
        bool ok = ergo_read_expert(io->fd, &direct, job.off, job.bytes, job.ptr, &from_direct, staging);
        pthread_mutex_lock(&io->lock);
        io->direct_bytes += from_direct;
        if (preferred >= 0 && direct < 0)
            io->direct_failed = true;
        io->error |= !ok;
        io->parts_done[job.index]++;
        if (io->parts_done[job.index] >= job.parts_needed) {
            io->done[io->completed++] = job.index;
            pthread_cond_broadcast(&io->finished);
        }
        pthread_mutex_unlock(&io->lock);
    }
}

/* A new batch is published only after every previous read has completed.
 * A worker owns its destination until it reports the completion under lock. */
static void ergo_start_reads(ergo_io *io, unsigned njobs, unsigned nitems) {
    pthread_mutex_lock(&io->lock);
    io->head = io->completed = 0;
    io->end = njobs;
    io->total_items = nitems;
    io->error = false;
    for (unsigned i = 0; i < njobs; i++)
        io->parts_done[io->jobs[i].index] = 0;
    pthread_cond_broadcast(&io->work);
    pthread_mutex_unlock(&io->lock);
}

static bool ergo_wait_reads(ergo_io *io, unsigned count, unsigned *index) {
    pthread_mutex_lock(&io->lock);
    while (io->completed < count)
        pthread_cond_wait(&io->finished, &io->lock);
    if (index)
        *index = io->done[count - 1];
    bool ok = !io->error;
    pthread_mutex_unlock(&io->lock);
    return ok;
}

static ds4_gpu_tensor *ergo_load_tensor_quant(int read_fd, const ds4_tensor *t, uint8_t target_type,
                                              void *strip_buf, size_t strip_cap) {
    if (target_type == t->type || t->type != 30 || t->ndim != 2 || (target_type != 8 && target_type != 3)) {
        ds4_gpu_tensor *buf = ds4_gpu_tensor_alloc_managed(t->bytes);
        void *ptr = buf ? ds4_gpu_tensor_contents(buf) : NULL;
        if (ptr && ergo_read(read_fd, t->abs_offset, t->bytes, ptr))
            return buf;
        if (ptr && ergo_read_weights(read_fd, t->abs_offset, t->bytes, ptr, NULL))
            return buf;
        ds4_gpu_tensor_free(buf);
        return NULL;
    }
    const uint32_t ncols = (uint32_t)t->dim[0];
    const uint32_t nrows = (uint32_t)t->dim[1];
    if (ncols % 32 != 0)
        return NULL;
    const uint64_t src_row_bytes = (uint64_t)ncols * 2;
    const uint64_t dst_row_bytes = (uint64_t)(ncols / 32) * (target_type == 8 ? 34 : 20);
    const uint64_t dst_total = (uint64_t)nrows * dst_row_bytes;
    ds4_gpu_tensor *buf = ds4_gpu_tensor_alloc_managed(dst_total);
    uint8_t *dst_base = buf ? (uint8_t *)ds4_gpu_tensor_contents(buf) : NULL;
    if (!dst_base) {
        ds4_gpu_tensor_free(buf);
        return NULL;
    }
    uint32_t strip_rows = (uint32_t)(strip_cap / src_row_bytes);
    if (!strip_rows)
        strip_rows = 1;
    uint32_t row = 0;
    while (row < nrows) {
        uint32_t batch_rows = nrows - row;
        if (batch_rows > strip_rows)
            batch_rows = strip_rows;
        uint64_t off = t->abs_offset + (uint64_t)row * src_row_bytes;
        uint64_t bytes = (uint64_t)batch_rows * src_row_bytes;
        if (!ergo_read(read_fd, off, bytes, strip_buf)) {
            ds4_gpu_tensor_free(buf);
            return NULL;
        }
        uint8_t *dst_strip = dst_base + (size_t)row * dst_row_bytes;
        unsigned nthreads = batch_rows >= 256 ? 8 : 1;
        if (nthreads == 1) {
            if (target_type == 8)
                ergo_quant_bf16_rows_q8_0((const uint16_t *)strip_buf, dst_strip, batch_rows, ncols);
            else
                ergo_quant_bf16_rows_q4_1((const uint16_t *)strip_buf, dst_strip, batch_rows, ncols);
        } else {
            pthread_t th[8];
            ergo_qtask qt[8];
            unsigned launched = 0;
            for (unsigned ti = 0; ti < nthreads; ti++) {
                uint32_t r0 = batch_rows * ti / nthreads;
                uint32_t r1 = batch_rows * (ti + 1) / nthreads;
                qt[ti] = (ergo_qtask){.src = (const uint16_t *)strip_buf,
                                      .dst = dst_strip,
                                      .ncols = ncols,
                                      .row0 = r0,
                                      .nrows = r1 - r0,
                                      .target_type = target_type};
                if (ti + 1 < nthreads && pthread_create(&th[ti], NULL, ergo_qtask_run, &qt[ti]) == 0) {
                    launched++;
                } else {
                    ergo_qtask_run(&qt[ti]);
                }
            }
            for (unsigned ti = 0; ti < launched; ti++)
                pthread_join(th[ti], NULL);
        }
        row += batch_rows;
    }
    return buf;
}

static const ds4_tensor *ergo_weight_desc(const ds4_model *m, const char *name, uint32_t qt, uint32_t x,
                                          uint32_t y, uint32_t z) {
    const ds4_tensor *t = model_find_tensor(m, name);
    if (!t || t->type != qt ||
        t->ndim != (z   ? 3u
                    : y ? 2u
                        : 1u) ||
        t->dim[0] != x || (y && t->dim[1] != y) || (z && t->dim[2] != z)) {
        fprintf(stderr, "ds4: wrong or missing Ergo tensor %s\n", name);
        return NULL;
    }
    return t;
}

static void ergo_model_free(ergo_model *m) {
    if (!m)
        return;
#ifdef __APPLE__
    if (m->dense_resident)
        ds4_gpu_weight_residency(NULL, 0);
#endif
    if (m->layers)
        for (uint32_t l = 0; l < DS4_N_LAYER; l++)
            for (int i = 0; i < E_WEIGHT_COUNT; i++)
                ds4_gpu_tensor_free(m->layers[l].w[i]);
    ds4_gpu_tensor_free(m->norm);
    ds4_gpu_tensor_free(m->output);
    pthread_mutex_destroy(&m->budget_lock);
    free(m->layers);
    free(m);
}

static bool ergo_gpu_open(ds4_engine *e, const ds4_gpu_config *cfg) {
    if (cfg) {
        if (cfg->n_gpus != 1 || cfg->device_indices[0] < 0 || cfg->vram_bytes[0] <= cfg->safety_margin_bytes)
            return false;
        e->gpu_cfg = *cfg;
    }
#ifdef __APPLE__
    if (e->backend != DS4_BACKEND_METAL || (cfg && cfg->device_indices[0] != 0) || !ds4_gpu_init())
        return false;
#else
    if (e->backend != DS4_BACKEND_CUDA || !(cfg ? ds4_gpu_init_multi(cfg) : ds4_gpu_init()))
        return false;
#endif
    ds4_gpu_set_quality(e->quality);
    ds4_gpu_set_glm_model(false);
    ds4_gpu_set_ssd_streaming(e->ssd_streaming);
    return true;
}

static uint64_t ergo_memory_budget(const ds4_engine *e) {
    uint64_t recommended = ds4_gpu_recommended_working_set_size();
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
    /* The general CUDA recommendation sums all visible devices. Ergo uses
     * one GPU. Take its free VRAM before allocating any resident weights.
     * On a Spark the OS page cache is reclaimable unified memory. */
    if (!ds4_gpu_device_is_spark()) {
        recommended = ds4_gpu_tier_free_vram(0);
        if (!recommended)
            return 0;
    }
#endif
    uint64_t host = glm_graph_host_memory_bytes();
#ifdef __linux__
    if (!host) {
        long pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGESIZE);
        if (pages > 0 && size > 0)
            host = (uint64_t)pages * size;
    }
#endif
    if (!host)
        host = recommended;
    if (!recommended)
        recommended = host;
    uint64_t budget = qwen4_streaming_memory_budget(host, recommended);
    uint64_t used = e->simulated_memory.bytes + (UINT64_C(2) << 30);
    budget = budget > used ? budget - used : 0;
    const char *env_gib = getenv("DS4_ERGO_BUDGET_GIB");
    if (env_gib && env_gib[0]) {
        double gib = strtod(env_gib, NULL);
        if (gib > 1.0 && gib < 4096.0) {
            uint64_t cap = (uint64_t)(gib * (double)(UINT64_C(1) << 30));
            if (cap < budget)
                budget = cap;
        }
    }
    const char *env_gb = getenv("DS4_ERGO_MAX_FOOTPRINT_GB");
    if (env_gb && env_gb[0]) {
        double gb = strtod(env_gb, NULL);
        if (gb > 4.0 && gb < 4096.0) {
            uint64_t raw = (uint64_t)(gb * 1e9);
            uint64_t margin = UINT64_C(2) << 30; /* Keep Metal driver + runtime inside cap */
            uint64_t cap = raw > margin ? raw - margin : 0;
            if (cap < budget)
                budget = cap;
        }
    }
    if (e->gpu_cfg.n_gpus == 1) {
        uint64_t limit = e->gpu_cfg.vram_bytes[0] - e->gpu_cfg.safety_margin_bytes;
        if (limit < budget)
            budget = limit;
    }
    return budget;
}

static bool ergo_model_load(ds4_engine *e, bool inspect) {
    const ds4_model *model = &e->model;
    ergo_model *m = calloc(1, sizeof(*m));
    if (!m)
        return false;
    if (pthread_mutex_init(&m->budget_lock, NULL)) {
        free(m);
        return false;
    }
    e->ergo = m;
    m->layers = calloc(DS4_N_LAYER, sizeof(*m->layers));
    if (!m->layers)
        return false;
    uint32_t d = DS4_N_EMBD, hd = DS4_N_HEAD_DIM, n = DS4_N_EXPERT, inter = DS4_N_FF_EXP;
    uint32_t qkv = (DS4_N_HEAD + 2 * DS4_N_HEAD_KV) * hd;
    m->shared = g_ds4_shape.n_ff_shared;
    m->embedding = ergo_weight_desc(model, "token_embd.weight", 0, d, DS4_N_VOCAB, 0);
    const ds4_tensor *head = ergo_weight_desc(model, "output.weight", 30, d, DS4_N_VOCAB, 0);
    const ds4_tensor *norm = ergo_weight_desc(model, "output_norm.weight", 0, d, 0, 0);
    if (!m->embedding || !head || !norm)
        return false;

    bool explicit_tq = false;
    int tq_mode = ergo_parse_trunk_quant_env(&explicit_tq);
    if (!inspect) {
        uint64_t bf16_minimum = 0;
        for (uint64_t i = 0; i < model->n_tensors; i++) {
            const ds4_tensor *t = &model->tensors[i];
            if (t != m->embedding && (t->type == 0 || t->type == 30))
                bf16_minimum += t->bytes;
        }
        m->budget = ergo_memory_budget(e);
        if (!explicit_tq) {
            if (e->ssd_streaming && m->budget > 0 && bf16_minimum > (m->budget * 55u) / 100u)
                tq_mode = m->budget <= (UINT64_C(46) << 30) ? ERGO_TQ_Q4 : ERGO_TQ_MIXED;
            else
                tq_mode = ERGO_TQ_BF16;
        }
    } else if (!explicit_tq) {
        tq_mode = ERGO_TQ_BF16;
    }
    m->trunk_quant_mode = tq_mode;
    m->output_type = ergo_target_weight_type(tq_mode, -1, true);

    double load_t0 = now_sec();
    int load_fd = -1;
    void *strip_buf = NULL;
    const size_t strip_cap = 128u << 20;
    if (!inspect) {
        load_fd = ergo_open_nocache_fd(model->fd);
        if (load_fd < 0)
            load_fd = model->fd;
        if (tq_mode != ERGO_TQ_BF16) {
            strip_buf = malloc(strip_cap);
            if (!strip_buf) {
                if (load_fd != model->fd)
                    close(load_fd);
                return false;
            }
        }
    }
    m->resident = ergo_quant_tensor_bytes(head, m->output_type) + norm->bytes;
    if (!inspect) {
        m->output = ergo_load_tensor_quant(load_fd, head, m->output_type, strip_buf, strip_cap);
        m->norm = ergo_load_tensor_quant(load_fd, norm, 0, strip_buf, strip_cap);
        if (!m->output || !m->norm) {
            free(strip_buf);
            if (load_fd != model->fd)
                close(load_fd);
            return false;
        }
    }
    for (uint32_t l = 0; l < DS4_N_LAYER; l++) {
        ergo_layer *layer = m->layers + l;
        bool moe = l >= g_ds4_shape.n_leading_dense;
        uint32_t ff = moe ? m->shared : g_ds4_shape.n_ff_dense;
        struct {
            const char *name;
            uint32_t qt, x, y, z;
        } spec[E_WEIGHT_COUNT] = {
            [E_AN] = {"attn_norm", 0, d, 0, 0},
            [E_QKV] = {"attn_qkv", 30, d, qkv, 0},
            [E_QN] = {"attn_q_norm", 0, hd, 0, 0},
            [E_KN] = {"attn_k_norm", 0, hd, 0, 0},
            [E_O] = {"attn_output", 30, d, d, 0},
            [E_AP] = {"post_attn_norm", 0, d, 0, 0},
            [E_AR] = {"attn_residual", 0, d, 0, 0},
            [E_FN] = {"ffn_norm", 0, d, 0, 0},
            [E_FP] = {"post_ffn_norm", 0, d, 0, 0},
            [E_FR] = {"ffn_residual", 0, d, 0, 0},
            [E_UP] = {moe ? "ffn_up_shexp" : "ffn_up", 30, d, ff, 0},
            [E_DOWN] = {moe ? "ffn_down_shexp" : "ffn_down", 30, ff, d, 0},
            [E_ROUTER] = {"ffn_gate_inp", 30, d, n, 0},
            [E_BIAS] = {"exp_probs_b", 0, n, 0, 0},
            [E_EXPN] = {"ffn_exp_norm", 0, d, n, 0},
            [E_SHARED] = {"ffn_shexp_norm", 0, d, 0, 0},
            [E_UPX] = {"ffn_up_exps", 16, d, inter, n},
            [E_DOWNX] = {"ffn_down_exps", 10, inter, d, n},
        };
        for (int i = 0; i < (moe ? E_WEIGHT_COUNT : E_ROUTER); i++) {
            char name[96];
            snprintf(name, sizeof(name), "blk.%u.%s.weight", l, spec[i].name);
            const ds4_tensor *t = ergo_weight_desc(model, name, spec[i].qt, spec[i].x, spec[i].y, spec[i].z);
            if (!t) {
                free(strip_buf);
                if (!inspect && load_fd != model->fd)
                    close(load_fd);
                return false;
            }
            if (i == E_UPX) {
                layer->up = t;
                m->up_bytes = t->bytes / n;
                continue;
            }
            if (i == E_DOWNX) {
                layer->down = t;
                m->down_bytes = t->bytes / n;
                continue;
            }
            uint8_t target_qt = spec[i].qt == 30 ? ergo_target_weight_type(tq_mode, i, false) : (uint8_t)spec[i].qt;
            layer->wt[i] = target_qt;
            m->resident += ergo_quant_tensor_bytes(t, target_qt);
            if (i == E_BIAS) {
                layer->bias = tensor_data(model, t);
                continue;
            }
            if (!inspect && !(layer->w[i] = ergo_load_tensor_quant(load_fd, t, target_qt, strip_buf, strip_cap))) {
                free(strip_buf);
                if (load_fd != model->fd)
                    close(load_fd);
                return false;
            }
        }
    }
    free(strip_buf);
    if (!inspect && load_fd != model->fd)
        close(load_fd);
    if (!inspect) {
        if (m->resident > m->budget) {
            fprintf(stderr, "ds4: Ergo needs %.2f GiB for resident weights (trunk=%s) > budget %.2f GiB\n",
                    ds4_bytes_to_gib(m->resident), ergo_trunk_quant_name(tq_mode), ds4_bytes_to_gib(m->budget));
            return false;
        }
        fprintf(stderr, "ds4: Ergo trunk loaded (%s): %.2f GiB resident / %.2f GiB budget in %.2fs\n",
                ergo_trunk_quant_name(tq_mode), ds4_bytes_to_gib(m->resident), ds4_bytes_to_gib(m->budget),
                now_sec() - load_t0);
    }
#ifdef __APPLE__
    if (!inspect && e->ssd_streaming && e->model.size > m->budget) {
        /* These weights are needed on every token. Keeping them resident also
         * bounds the GPU working set while the SSD readers turn over pages. */
        ds4_gpu_tensor **resident = calloc(2 + DS4_N_LAYER * E_WEIGHT_COUNT, sizeof(*resident));
        if (!resident)
            return false;
        uint32_t nresident = 0;
        resident[nresident++] = m->norm;
        resident[nresident++] = m->output;
        for (uint32_t l = 0; l < DS4_N_LAYER; l++)
            for (int w = 0; w < E_WEIGHT_COUNT; w++)
                if (m->layers[l].w[w])
                    resident[nresident++] = m->layers[l].w[w];
        m->dense_resident = ds4_gpu_streaming_weight_residency(resident, nresident);
        free(resident);
        if (!m->dense_resident)
            return false;
    }
#endif
    return true;
}

static uint32_t ergo_kv_capacity(const ergo_session *s, uint32_t layer) {
    uint64_t limit = (uint64_t)g_ds4_shape.n_swa + s->batch;
    return (layer + 1) % g_ds4_shape.n_full_attn_interval && limit < s->ctx ? (uint32_t)limit : s->ctx;
}

static void ergo_session_free(ergo_session *s) {
    if (!s)
        return;
    if (getenv("DS4_ERGO_SSD_STATS")) {
        uint64_t total_lookups = s->hits + s->misses;
        double hit_pct = total_lookups ? 100.0 * (double)s->hits / (double)total_lookups : 0.0;
        double eff_gibs = s->io_wait_sec > 0.0 ? ds4_bytes_to_gib(s->read_bytes) / s->io_wait_sec : 0.0;
        uint64_t fp = ergo_phys_footprint_bytes();
        fprintf(stderr,
                "ds4: Ergo expert I/O %.2f GiB, %" PRIu64 " cache hits (%.1f%%), %" PRIu64
                " misses, %" PRIu64 "/%" PRIu64 " staged pairs used\n",
                ds4_bytes_to_gib(s->read_bytes), s->hits, hit_pct, s->misses, s->staged_used,
                s->staged_reads);
        fprintf(stderr,
                "ds4: Ergo timing io_wait=%.3fs (eff %.2f GiB/s) gpu=%.3fs decode_steps=%" PRIu64
                " prefill_steps=%" PRIu64 " phys_footprint=%.2f GiB (%.2f GB)\n",
                s->io_wait_sec, eff_gibs, s->gpu_compute_sec, s->decode_steps, s->prefill_steps,
                ds4_bytes_to_gib(fp), (double)fp / 1e9);
        if (s->dropped_cold_experts) {
            double drop_w_pct = s->total_weight_sum > 0.0
                                    ? 100.0 * s->dropped_weight_sum / s->total_weight_sum
                                    : 0.0;
            fprintf(stderr, "ds4: Ergo cold-tail dropped %" PRIu64 " experts (%.2f%% router mass)\n",
                    s->dropped_cold_experts, drop_w_pct);
        }
    }
    ergo_io *io = &s->io;
    pthread_mutex_lock(&io->lock);
    io->stop = true;
    pthread_cond_broadcast(&io->work);
    pthread_mutex_unlock(&io->lock);
    for (int i = 0; i < io->started; i++)
        pthread_join(io->workers[i], NULL);
    if (io->direct_fd >= 0) {
        if (getenv("DS4_ERGO_SSD_STATS"))
            fprintf(stderr, "ds4: Ergo direct SSD reads %.2f GiB%s\n", ds4_bytes_to_gib(io->direct_bytes),
                    io->direct_failed ? " (buffered fallback)" : "");
        close(io->direct_fd);
    }
    pthread_cond_destroy(&io->finished);
    pthread_cond_destroy(&io->work);
    pthread_mutex_destroy(&io->lock);
    for (uint32_t j = 0; io->slots && j < s->nslots; j++) {
        ds4_gpu_tensor_free(io->slots[j].up);
        ds4_gpu_tensor_free(io->slots[j].down);
    }
    for (uint32_t l = 0; s->kv && l < DS4_N_LAYER; l++)
        ds4_gpu_tensor_free(s->kv[l]);
    ds4_gpu_tensor *buffers[] = {s->rope,   s->state,  s->norm,   s->qkv,      s->q,        s->attn,
                                 s->branch, s->mid,    s->shared, s->expert_x, s->expert_y, s->routes,
                                 s->map,    s->scores, s->prob,   s->head};
    for (size_t j = 0; j < sizeof(buffers) / sizeof(*buffers); j++)
        ds4_gpu_tensor_free(buffers[j]);
    free(s->directory);
    for (unsigned j = 0; j < 2; j++) {
        ds4_gpu_tensor_free(s->banks[j].up);
        ds4_gpu_tensor_free(s->banks[j].down);
    }
    free(io->slots);
    free(io->done);
    free(io->parts_done);
    free(io->jobs);
    free(s->kv);
    free(s->map_host);
    free(s->prob_host);
    free(s->scores_host);
    free(s->emb_host);
    free(s);
}

static ds4_gpu_tensor *ergo_alloc(uint64_t elements) {
    return ds4_gpu_tensor_alloc(elements * sizeof(float));
}

static bool ergo_preload(ergo_session *s, const ds4_engine *e);

static bool ergo_session_create(ds4_session *session, ds4_engine *e, uint32_t ctx) {
    if (!ds4_gpu_ergo_bind_device(e->gpu_cfg.device_indices[0]))
        return false;
    ergo_session *s = calloc(1, sizeof(*s));
    if (!s)
        return false;
    session->ergo = s;
    s->m = e->ergo;
    s->ctx = ctx;
    ergo_io *io = &s->io;
    pthread_mutex_init(&io->lock, NULL);
    pthread_cond_init(&io->work, NULL);
    pthread_cond_init(&io->finished, NULL);
    io->up_bytes = s->m->up_bytes;
    io->down_bytes = s->m->down_bytes;
    io->fd = e->model.fd;
    io->direct_fd = -1;
#ifdef __APPLE__
    io->nworkers = 16;
#else
    io->nworkers = 4;
#endif
    {
        const char *env_th = getenv("DS4_ERGO_IO_THREADS");
        if (env_th && env_th[0]) {
            int nth = atoi(env_th);
            if (nth >= 1 && nth <= ERGO_MAX_WORKERS)
                io->nworkers = nth;
        }
    }
    if (e->ssd_streaming && e->model.size > s->m->budget) {
#ifdef __APPLE__
        io->direct_fd = ergo_open_nocache_fd(io->fd);
        io->direct_decode = io->direct_fd >= 0;
        io->use_direct = io->direct_decode;
#elif defined(__linux__) && defined(O_DIRECT)
        if (!((io->up_bytes | io->down_bytes) & 4095)) {
            io->direct_fd = ergo_open_nocache_fd(io->fd);
#ifndef DS4_ROCM_BUILD
            io->direct_decode = ds4_gpu_device_is_spark() != 0;
            io->use_direct = io->direct_decode;
#endif
        }
#endif
    }
    s->use_lfu = true;
    s->lfu_alpha = 0.02f;
    s->lfu_decay = 0.995f;
    s->max_cold_misses = -1; /* -1 = exact routing (disabled) */
    s->cold_weight_min = 0.0f;
    {
        const char *ev = getenv("DS4_ERGO_EVICT");
        if (ev && strcmp(ev, "lru") == 0)
            s->use_lfu = false;
        const char *al = getenv("DS4_ERGO_LFU_ALPHA");
        if (al && al[0])
            s->lfu_alpha = (float)strtod(al, NULL);
        const char *dc = getenv("DS4_ERGO_LFU_DECAY");
        if (dc && dc[0])
            s->lfu_decay = (float)strtod(dc, NULL);
        const char *mc = getenv("DS4_ERGO_MAX_COLD_MISSES");
        if (mc && mc[0])
            s->max_cold_misses = atoi(mc);
        const char *cw = getenv("DS4_ERGO_COLD_WEIGHT_MIN");
        if (cw && cw[0])
            s->cold_weight_min = (float)strtod(cw, NULL);
    }
    ds4_context_memory memory = ergo_context_memory(ctx, e->prefill_chunk);
    uint64_t d = DS4_N_EMBD, k = DS4_N_EXPERT_USED, n = DS4_N_EXPERT;
    uint64_t kvd = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    uint64_t maxmid = g_ds4_shape.n_ff_dense;
    if (maxmid < s->m->shared)
        maxmid = s->m->shared;
    if (maxmid < DS4_N_FF_EXP)
        maxmid = DS4_N_FF_EXP;
    uint64_t logical_slots = (DS4_N_LAYER - g_ds4_shape.n_leading_dense) * n;
    uint64_t per = s->m->up_bytes + s->m->down_bytes;
    uint64_t budget = s->m->budget;
    pthread_mutex_lock(&s->m->budget_lock);
    uint64_t current = budget > s->m->resident ? budget - s->m->resident : 0;
    uint64_t share =
        e->placement_session_count_hint > 1 ? current / e->placement_session_count_hint : current;
    current = current > e->ergo_session_bytes ? current - e->ergo_session_bytes : 0;
    if (share < current)
        current = share;
    /* The default chunk is a throughput target. Fit its temporary buffers
     * after reserving the permanent KV history and at least one expert pair. */
    uint64_t minimum_cache = e->ssd_streaming ? per : logical_slots * per;
    if (!e->prefill_chunk && current >= minimum_cache) {
        while (memory.prefill_cap > 1 && memory.total_bytes > current - minimum_cache)
            memory = ergo_context_memory(ctx, memory.prefill_cap / 2);
    }
    uint64_t available = current > memory.total_bytes ? (current - memory.total_bytes) / per : 0;
    uint64_t wanted = logical_slots;
    if (e->ssd_streaming) {
        wanted = available;
        if (e->ssd_streaming_cache_bytes) {
            wanted = e->ssd_streaming_cache_bytes / per;
            if (!wanted) {
                pthread_mutex_unlock(&s->m->budget_lock);
                fprintf(stderr, "ds4: the Ergo SSD cache needs at least one expert pair (%" PRIu64 " bytes)\n",
                        per);
                return false;
            }
        } else if (e->ssd_streaming_cache_experts) {
            wanted = e->ssd_streaming_cache_experts;
        } else if (e->backend == DS4_BACKEND_METAL && e->model.size > budget &&
                   !(io->direct_fd >= 0 && io->direct_decode)) {
            /* Buffered expert reads also populate the macOS file cache. When
             * F_NOCACHE direct I/O is unavailable, reserve headroom for the
             * unified buffer cache. With F_NOCACHE active, use full budget. */
            wanted = (available + 4) / 5;
        }
        if (wanted > logical_slots)
            wanted = logical_slots;
        if (wanted > available)
            wanted = available;
    }
    if (!wanted || wanted > available) {
        pthread_mutex_unlock(&s->m->budget_lock);
        fprintf(stderr, "ds4: Ergo context and expert cache exceed the GPU budget; use --ssd-streaming or "
                        "reduce --ctx\n");
        return false;
    }
    s->reserved = wanted * per + memory.total_bytes;
    e->ergo_session_bytes += s->reserved;
    pthread_mutex_unlock(&s->m->budget_lock);
    s->batch = memory.prefill_cap;
    uint64_t b = s->batch;
    s->nslots = (uint32_t)wanted;
    io->jobs = calloc(2 * n, sizeof(*io->jobs));
    io->done = calloc(n, sizeof(*io->done));
    io->parts_done = calloc(n, sizeof(*io->parts_done));
    io->slots = calloc(wanted, sizeof(*io->slots));
    s->directory = malloc(DS4_N_LAYER * n * sizeof(*s->directory));
    s->kv = calloc(DS4_N_LAYER, sizeof(*s->kv));
    if (!io->jobs || !io->done || !io->parts_done || !io->slots || !s->directory || !s->kv)
        return false;
    memset(s->directory, -1, DS4_N_LAYER * n * sizeof(*s->directory));
    for (uint32_t j = 0; j < wanted; j++)
        io->slots[j].key = -1;
    for (uint32_t l = 0; l < DS4_N_LAYER; l++) {
        if (!(s->kv[l] = ds4_gpu_tensor_alloc(2 * kvd * ergo_kv_capacity(s, l) * sizeof(uint16_t))))
            return false;
    }
    s->rope = ergo_alloc(b * DS4_N_HEAD_DIM);
    s->state = ergo_alloc(b * d);
    s->norm = ergo_alloc(b * d);
    s->qkv = ergo_alloc(b * (d + 2 * kvd));
    s->q = ergo_alloc(b * d);
    s->attn = ergo_alloc(b * d);
    s->branch = ergo_alloc(b * d);
    s->mid = ergo_alloc(b * maxmid);
    s->shared = ergo_alloc(b * d);
    s->expert_x = ergo_alloc(b * d);
    s->expert_y = ergo_alloc(b * d);
    s->routes = ergo_alloc(b * k * d);
    s->map = ergo_alloc(2 * b * k);
    s->prob = ergo_alloc(b * k);
    s->scores = ergo_alloc(b * n);
    s->head = ergo_alloc(DS4_N_VOCAB);
    s->map_host = calloc(2 * b * k, sizeof(int));
    s->scores_host = calloc(b * n, sizeof(float));
    s->prob_host = calloc(b * k, sizeof(float));
    s->emb_host = calloc(b * d, sizeof(float));
    if (!s->rope || !s->state || !s->norm || !s->qkv || !s->q || !s->attn || !s->branch || !s->mid ||
        !s->shared || !s->expert_x || !s->expert_y || !s->routes || !s->map || !s->prob || !s->scores ||
        !s->head || !s->map_host || !s->scores_host || !s->prob_host || !s->emb_host)
        return false;
    for (int t = 0; t < io->nworkers; t++) {
        if (pthread_create(io->workers + t, NULL, ergo_reader, io) != 0)
            return false;
        io->started++;
    }
    fprintf(stderr,
            "ds4: Ergo SSD capacity %u expert pairs (%.2f GiB), KV %.2f GiB (BF16), prefill chunk %u, "
            "io=%d%s, evict=%s\n",
            s->nslots, (double)(wanted * per) / (1ull << 30), (double)memory.raw_bytes / (1ull << 30),
            s->batch, io->nworkers, io->direct_fd >= 0 ? " (F_NOCACHE)" : " (buffered)",
            s->use_lfu ? "lfu" : "lru");
    return ergo_preload(s, e);
}

static float ergo_bf_host(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &bits, 4);
    return x;
}

static bool ergo_router(ergo_session *s, const ergo_layer *l, uint32_t b, uint32_t *offsets) {
    const uint32_t n = DS4_N_EXPERT, k = DS4_N_EXPERT_USED;
    int *ids = xmalloc((size_t)b * k * sizeof(*ids));
    memset(offsets, 0, (n + 1) * sizeof(*offsets));
    for (unsigned row = 0; row < b; row++) {
        float *score = s->scores_host + (size_t)row * n;
        int *selected = ids + row * k;
        for (unsigned j = 0; j < k; j++)
            selected[j] = -1;
        for (unsigned i = 0; i < n; i++) {
            score[i] = 1.f / (1.f + expf(-score[i]));
            float v = score[i] + l->bias[i];
            unsigned j = 0;
            while (j < k && selected[j] >= 0 && v <= score[selected[j]] + l->bias[selected[j]])
                j++;
            if (j < k) {
                memmove(selected + j + 1, selected + j, (k - 1 - j) * sizeof(*selected));
                selected[j] = (int)i;
            }
        }
        float sum = 0;
        for (unsigned j = 0; j < k; j++) {
            sum += score[selected[j]];
            offsets[selected[j] + 1]++;
        }
        if (!(sum > 0) || !isfinite(sum)) {
            free(ids);
            return false;
        }
        for (unsigned j = 0; j < k; j++)
            s->prob_host[row * k + j] =
                ergo_bf_host(score[selected[j]] / (sum + 1e-20f) * g_ds4_shape.expert_weight_scale);
    }
    for (unsigned i = 0; i < n; i++)
        offsets[i + 1] += offsets[i];
    uint32_t *cursor = xmalloc(n * sizeof(*cursor));
    memcpy(cursor, offsets, n * sizeof(*cursor));
    for (unsigned r = 0; r < b * k; r++) {
        unsigned idx = cursor[ids[r]]++;
        s->map_host[2 * idx] = (int)(r / k);
        s->map_host[2 * idx + 1] = (int)r;
    }
    free(ids);
    free(cursor);
    return ds4_gpu_tensor_write(s->map, 0, s->map_host, (uint64_t)b * k * 8) &&
           ds4_gpu_tensor_write(s->prob, 0, s->prob_host, (uint64_t)b * k * 4);
}

static bool ergo_rows(ergo_session *s, uint32_t op, uint32_t rows, uint32_t dim, ds4_gpu_tensor *out,
                      ds4_gpu_tensor *aux, const ds4_gpu_tensor *x, const ds4_gpu_tensor *w,
                      const ds4_gpu_tensor *v, const ds4_gpu_tensor *map, unsigned expert, unsigned used) {
    (void)s;
    const ds4_ergo_args p = {
        .op = op, .dim = dim, .rows = rows, .used = used, .expert = expert, .eps = g_ds4_shape.rms_eps};
    return ds4_gpu_ergo_rows(&p, out, aux, x, w, v, map) != 0;
}

static bool ergo_shared(ergo_session *s, ergo_layer *l, unsigned b, unsigned width, bool moe) {
    unsigned d = DS4_N_EMBD;
    if (!ds4_gpu_ergo_project(s->mid, l->w[E_UP], s->norm, l->wt[E_UP], d, width, b) ||
        !ergo_rows(s, ERGO_RELU2, b, width, s->mid, NULL, s->mid, NULL, NULL, NULL, 0, 0) ||
        !ds4_gpu_ergo_project(s->branch, l->w[E_DOWN], s->mid, l->wt[E_DOWN], width, d, b))
        return false;
    return !moe ||
           ergo_rows(s, ERGO_NORM, b, d, s->shared, NULL, s->branch, l->w[E_SHARED], NULL, NULL, 0, 1);
}

static bool ergo_reserve(ergo_session *s, ergo_layer *l, unsigned layer, const uint32_t *experts,
                         unsigned count, int *slots, bool *hit) {
    ergo_io *io = &s->io;
    unsigned n = DS4_N_EXPERT;
    ++s->epoch;
    /* Pin the complete hit set before choosing any victim. Otherwise an
     * early miss can evict a hit needed later in this very batch. */
    for (unsigned j = 0; j < count; j++) {
        slots[j] = s->directory[layer * n + experts[j]];
        hit[j] = slots[j] >= 0;
        if (hit[j]) {
            ergo_slot *slot = &io->slots[slots[j]];
            slot->age = s->epoch;
            slot->freq = slot->freq * s->lfu_decay + 1.0f;
            s->hits++;
        }
    }
    unsigned missing = 0;
    for (unsigned j = 0; j < count; j++)
        if (!hit[j]) {
            unsigned best = 0;
            if (!s->use_lfu) {
                for (unsigned k = 1; k < s->nslots; k++)
                    if (io->slots[k].age < io->slots[best].age)
                        best = k;
            } else {
                bool found = false;
                float best_score = FLT_MAX;
                for (unsigned k = 0; k < s->nslots; k++) {
                    ergo_slot *cand = &io->slots[k];
                    if (cand->age == s->epoch)
                        continue;
                    if (cand->key < 0) {
                        best = k;
                        found = true;
                        break;
                    }
                    uint64_t age = s->epoch > cand->age ? s->epoch - cand->age : 0;
                    float score = cand->freq / (1.0f + s->lfu_alpha * (float)age);
                    if (!found || score < best_score) {
                        best = k;
                        best_score = score;
                        found = true;
                    }
                }
                if (!found)
                    return false;
            }
            ergo_slot *slot = io->slots + best;
            if (slot->age == s->epoch)
                return false;
            if (!slot->up) {
                slot->up = ds4_gpu_tensor_alloc_managed(io->up_bytes);
                slot->down = ds4_gpu_tensor_alloc_managed(io->down_bytes);
                slot->up_ptr = slot->up ? ds4_gpu_tensor_contents(slot->up) : NULL;
                slot->down_ptr = slot->down ? ds4_gpu_tensor_contents(slot->down) : NULL;
                if (!slot->up_ptr || !slot->down_ptr)
                    return false;
            }
            if (slot->key >= 0)
                s->directory[slot->key] = -1;
            slot->key = (int)(layer * n + experts[j]);
            slot->age = s->epoch;
            slot->freq = 1.0f;
            io->jobs[2 * missing] =
                (ergo_job){.off = l->up->abs_offset + (uint64_t)experts[j] * io->up_bytes,
                           .bytes = io->up_bytes,
                           .ptr = slot->up_ptr,
                           .index = j,
                           .parts_needed = 2};
            io->jobs[2 * missing + 1] =
                (ergo_job){.off = l->down->abs_offset + (uint64_t)experts[j] * io->down_bytes,
                           .bytes = io->down_bytes,
                           .ptr = slot->down_ptr,
                           .index = j,
                           .parts_needed = 2};
            missing++;
            slots[j] = (int)best;
            s->directory[slot->key] = (int)best;
            s->misses++;
            s->read_bytes += io->up_bytes + io->down_bytes;
        }
    ergo_start_reads(io, 2 * missing, missing);
    return true;
}

/* Select by measured routing frequency, then read the selected pairs in disk
 * order. Older files without calibration counts keep demand-filling. */
static bool ergo_preload(ergo_session *s, const ds4_engine *e) {
    uint32_t limit = e->ssd_streaming_preload_experts;
    if (!e->ssd_streaming || e->ssd_streaming_cold || !limit)
        return true;
    ds4_array_ref order = {0};
    if (!model_get_array(&e->model, "ergo.expert_preload_order", &order))
        return true;
    if (order.type != GGUF_VALUE_UINT32)
        return false;
    if (limit > s->nslots)
        limit = s->nslots;
    const unsigned n = DS4_N_EXPERT, layers = DS4_N_LAYER;
    bool *selected = calloc((size_t)layers * n, sizeof(*selected));
    if (!selected)
        return false;
    ds4_cursor c = cursor_at(&e->model, order.data_pos);
    uint32_t loaded = 0;
    bool ok = true;
    for (uint64_t i = 0; i < order.len && loaded < limit; i++) {
        uint32_t key;
        if (!cursor_u32(&c, &key)) {
            ok = false;
            break;
        }
        if (key == UINT32_MAX)
            break;
        if (key / n >= layers || key / n < g_ds4_shape.n_leading_dense || selected[key]) {
            ok = false;
            break;
        }
        selected[key] = true;
        loaded++;
    }
    for (unsigned l = g_ds4_shape.n_leading_dense; ok && l < layers; l++) {
        uint32_t experts[1024], count = 0;
        int slots[1024];
        bool hit[1024];
        for (unsigned j = 0; j < n; j++)
            if (selected[l * n + j])
                experts[count++] = j;
        if (!count)
            continue;
        ok = ergo_reserve(s, s->m->layers + l, l, experts, count, slots, hit);
        if (ok)
            ok = ergo_wait_reads(&s->io, s->io.total_items, NULL);
    }
    free(selected);
    if (ok)
        fprintf(stderr, "ds4: preloaded %u calibrated Ergo expert pairs\n", loaded);
    return ok;
}

static bool ergo_expert(ergo_session *s, ergo_layer *l, unsigned expert, unsigned slot, unsigned first,
                        unsigned rows) {
    unsigned d = DS4_N_EMBD, inter = DS4_N_FF_EXP;
    ds4_gpu_tensor *map = ds4_gpu_tensor_view(s->map, (uint64_t)first * 8, (uint64_t)rows * 8);
    ergo_slot *weights = s->io.slots + slot;
    bool ok = map && ergo_rows(s, ERGO_GATHER, rows, d, s->expert_x, NULL, s->norm, NULL, NULL, map, 0, 0) &&
              ds4_gpu_ergo_project(s->mid, weights->up, s->expert_x, 16, d, inter, rows) &&
              ergo_rows(s, ERGO_RELU2, rows, inter, s->mid, NULL, s->mid, NULL, NULL, NULL, 0, 0) &&
              ds4_gpu_ergo_project(s->expert_y, weights->down, s->mid, 10, inter, d, rows) &&
              ergo_rows(s, ERGO_ROUTE, rows, d, s->routes, NULL, s->expert_y, l->w[E_EXPN], s->prob, map,
                        expert, 0);
    ds4_gpu_tensor_free(map);
    return ok;
}

static bool ergo_submit(void) {
#ifdef __APPLE__
    return ds4_gpu_flush_commands();
#else
    return true; /* CUDA and HIP launch asynchronously. */
#endif
}

static bool ergo_fence(void) { return ds4_gpu_end_commands() && ds4_gpu_synchronize(); }

/* Replace the last two layers' worth of independent allocations with views
 * into two contiguous pairs of buffers. These slots remain normal LRU cache
 * entries during decode. Both modes use the same configured memory budget. */
static bool ergo_banks(ergo_session *s) {
    if (s->banks[0].up)
        return true;
    unsigned n = DS4_N_EXPERT, first = s->nslots - 2 * n;
    ergo_io *io = &s->io;
    for (unsigned i = first; i < s->nslots; i++) {
        ergo_slot *slot = &io->slots[i];
        if (slot->key >= 0)
            s->directory[slot->key] = -1;
        ds4_gpu_tensor_free(slot->up);
        ds4_gpu_tensor_free(slot->down);
        *slot = (ergo_slot){.key = -1};
    }
    for (unsigned j = 0; j < 2; j++) {
        ergo_slot *bank = &s->banks[j];
        bank->up = ds4_gpu_tensor_alloc_managed(n * io->up_bytes);
        bank->down = ds4_gpu_tensor_alloc_managed(n * io->down_bytes);
        bank->up_ptr = bank->up ? ds4_gpu_tensor_contents(bank->up) : NULL;
        bank->down_ptr = bank->down ? ds4_gpu_tensor_contents(bank->down) : NULL;
        if (!bank->up_ptr || !bank->down_ptr)
            goto fail;
        for (unsigned i = 0; i < n; i++) {
            ergo_slot *slot = &io->slots[first + j * n + i];
            slot->up = ds4_gpu_tensor_view(bank->up, i * io->up_bytes, io->up_bytes);
            slot->down = ds4_gpu_tensor_view(bank->down, i * io->down_bytes, io->down_bytes);
            if (!slot->up || !slot->down)
                goto fail;
            slot->up_ptr = (char *)bank->up_ptr + i * io->up_bytes;
            slot->down_ptr = (char *)bank->down_ptr + i * io->down_bytes;
        }
    }
    return true;
fail:
    for (unsigned i = first; i < s->nslots; i++) {
        ds4_gpu_tensor_free(io->slots[i].up);
        ds4_gpu_tensor_free(io->slots[i].down);
        io->slots[i] = (ergo_slot){.key = -1};
    }
    for (unsigned j = 0; j < 2; j++) {
        ds4_gpu_tensor_free(s->banks[j].up);
        ds4_gpu_tensor_free(s->banks[j].down);
        s->banks[j] = (ergo_slot){0};
    }
    return false;
}

static void ergo_stage_layer(ergo_session *s, unsigned layer) {
    ergo_io *io = &s->io;
    unsigned n = DS4_N_EXPERT, first = s->nslots - 2 * n + (layer % 2) * n;
    ergo_layer *l = &s->m->layers[layer];
    /* Each reader owns a contiguous stripe. The active GPU bank never changes
     * until its final fence, and later decode can find the staged experts. */
    unsigned jobs = n < (unsigned)io->nworkers ? n : (unsigned)io->nworkers;
    ++s->epoch;
    for (unsigned i = 0; i < n; i++) {
        ergo_slot *slot = &io->slots[first + i];
        if (slot->key >= 0)
            s->directory[slot->key] = -1;
        slot->key = -1;
    }
    for (unsigned i = 0; i < n; i++) {
        unsigned key = layer * n + i;
        ergo_slot *slot = &io->slots[first + i];
        /* The GPU reads this bank by position. Keep a preloaded hot expert's
         * independent LRU entry for subsequent generation. */
        if (s->directory[key] < 0) {
            slot->key = (int)key;
            slot->age = s->epoch;
            s->directory[key] = (int)(first + i);
        } else {
            slot->age = 0;
        }
    }
    for (unsigned j = 0; j < jobs; j++) {
        unsigned start = n * j / jobs, end = n * (j + 1) / jobs;
        ergo_slot *slot = &io->slots[first + start];
        uint64_t npairs = end - start;
        io->jobs[2 * j] = (ergo_job){.off = l->up->abs_offset + start * io->up_bytes,
                                     .bytes = npairs * io->up_bytes,
                                     .ptr = slot->up_ptr,
                                     .index = j,
                                     .parts_needed = 2};
        io->jobs[2 * j + 1] = (ergo_job){.off = l->down->abs_offset + start * io->down_bytes,
                                         .bytes = npairs * io->down_bytes,
                                         .ptr = slot->down_ptr,
                                         .index = j,
                                         .parts_needed = 2};
    }
    s->read_bytes += n * (io->up_bytes + io->down_bytes);
    s->staged_reads += n;
    ergo_start_reads(io, 2 * jobs, jobs);
}

/* Scatter each result to the original token and top-k slot. This preserves
 * reduction order when cached experts run ahead of outstanding disk reads. */
static bool ergo_moe(ergo_session *s, unsigned layer, unsigned b, bool staged) {
    unsigned n = DS4_N_EXPERT, d = DS4_N_EMBD;
    ergo_layer *l = s->m->layers + layer;
    uint32_t offsets[1025], experts[1024], ne = 0;
    int slots[1024];
    bool hit[1024];
    if (!ds4_gpu_tensor_read(s->scores, 0, s->scores_host, (uint64_t)b * n * 4) ||
        !ergo_router(s, l, b, offsets))
        return false;
    for (unsigned i = 0; i < n; i++)
        if (offsets[i + 1] != offsets[i])
            experts[ne++] = i;
    unsigned used_routes = DS4_N_EXPERT_USED;
    if (!staged && b == 1 && (s->max_cold_misses >= 0 || s->cold_weight_min > 0.0f)) {
        /* Optional S-mode cold-miss tail capping: keep all hot hits (0ms I/O)
         * and up to max_cold_misses highest-weight cold misses, compacting
         * surviving routes into 0..kept-1 and renormalizing router weights. */
        uint32_t cold_idx[64], ncold = 0;
        bool keep[64] = {0};
        double w_total = 0.0, w_kept = 0.0;
        for (unsigned j = 0; j < ne; j++) {
            unsigned e = experts[j];
            unsigned route = (unsigned)s->map_host[2 * offsets[e] + 1];
            float pw = s->prob_host[route];
            w_total += pw;
            if (s->directory[layer * n + e] >= 0) {
                keep[j] = true;
                w_kept += pw;
            } else {
                cold_idx[ncold++] = j;
            }
        }
        /* Sort cold misses by router weight descending (ncold <= 8). */
        for (unsigned a = 0; a < ncold; a++) {
            for (unsigned c = a + 1; c < ncold; c++) {
                float pa = s->prob_host[s->map_host[2 * offsets[experts[cold_idx[a]]] + 1]];
                float pc = s->prob_host[s->map_host[2 * offsets[experts[cold_idx[c]]] + 1]];
                if (pc > pa) {
                    uint32_t tmp = cold_idx[a];
                    cold_idx[a] = cold_idx[c];
                    cold_idx[c] = tmp;
                }
            }
        }
        unsigned kept_cold = 0;
        for (unsigned a = 0; a < ncold; a++) {
            unsigned j = cold_idx[a];
            unsigned e = experts[j];
            float pw = s->prob_host[s->map_host[2 * offsets[e] + 1]];
            bool under_cap = s->max_cold_misses < 0 || (int)kept_cold < s->max_cold_misses;
            bool above_min = pw >= s->cold_weight_min;
            if (under_cap && above_min) {
                keep[j] = true;
                kept_cold++;
                w_kept += pw;
            } else {
                s->dropped_cold_experts++;
                s->dropped_weight_sum += pw;
            }
        }
        s->total_weight_sum += w_total;
        if (w_kept < w_total) {
            unsigned new_ne = 0;
            float renorm = w_kept > 0.0 ? (float)(w_total / w_kept) : 1.0f;
            float new_prob[64];
            int new_map[128];
            for (unsigned j = 0; j < ne; j++) {
                if (!keep[j])
                    continue;
                unsigned e = experts[j];
                unsigned old_route = (unsigned)s->map_host[2 * offsets[e] + 1];
                float pw = s->prob_host[old_route] * renorm;
                new_map[2 * new_ne] = 0;
                new_map[2 * new_ne + 1] = (int)new_ne;
                new_prob[new_ne] = ergo_bf_host(pw);
                experts[new_ne] = e;
                new_ne++;
            }
            for (unsigned j = 0; j < new_ne; j++) {
                s->map_host[2 * j] = new_map[2 * j];
                s->map_host[2 * j + 1] = new_map[2 * j + 1];
                s->prob_host[j] = new_prob[j];
                offsets[experts[j]] = j;
                offsets[experts[j] + 1] = j + 1;
            }
            ne = new_ne;
            used_routes = new_ne;
            if (new_ne > 0 &&
                (!ds4_gpu_tensor_write(s->map, 0, s->map_host, (uint64_t)new_ne * 8) ||
                 !ds4_gpu_tensor_write(s->prob, 0, s->prob_host, (uint64_t)new_ne * 4)))
                return false;
        }
    }
    if (staged) {
        s->staged_used += ne;
        /* The router fence has completed all GPU work from the previous
         * layer, so its bank can now receive the following layer. */
        double t_io0 = now_sec();
        bool wait_ok = ergo_wait_reads(&s->io, s->io.total_items, NULL);
        s->io_wait_sec += now_sec() - t_io0;
        if (!wait_ok)
            return false;
        if (layer + 1 < DS4_N_LAYER)
            ergo_stage_layer(s, layer + 1);
        if (!ds4_gpu_begin_commands() || !ergo_shared(s, l, b, s->m->shared, true))
            return false;
        for (unsigned j = 0; j < ne; j++) {
            unsigned e = experts[j], slot = s->nslots - 2 * n + (layer % 2) * n + e;
            if (!ergo_expert(s, l, e, slot, offsets[e], offsets[e + 1] - offsets[e]))
                return false;
        }
    }
    if (!staged && ne == 0) {
        if (!ds4_gpu_begin_commands() || !ergo_shared(s, l, b, s->m->shared, true))
            return false;
    }
    for (unsigned base = 0; !staged && base < ne;) {
        unsigned count = ne - base;
        if (count > s->nslots)
            count = s->nslots;
        if (!ergo_reserve(s, l, layer, experts + base, count, slots, hit) || !ds4_gpu_begin_commands())
            return false;
        if (base == 0 && !ergo_shared(s, l, b, s->m->shared, true))
            return false;
        for (unsigned j = 0; j < count; j++)
            if (hit[j]) {
                unsigned e = experts[base + j];
                if (!ergo_expert(s, l, e, (unsigned)slots[j], offsets[e], offsets[e + 1] - offsets[e]))
                    return false;
            }
        if (!ergo_submit())
            return false;
        ergo_io *io = &s->io;
        for (unsigned done = 0; done < io->total_items; done++) {
            unsigned j;
            double t_io0 = now_sec();
            bool ok = ergo_wait_reads(io, done + 1, &j);
            s->io_wait_sec += now_sec() - t_io0;
            unsigned e = experts[base + j];
            if (!ok || !ergo_expert(s, l, e, (unsigned)slots[j], offsets[e], offsets[e + 1] - offsets[e]))
                return false;
            if (done + 1 < io->total_items && (done == 0 || (done & 3u) == 3u) && !ergo_submit())
                return false;
        }
        base += count;
        if (base < ne && !ergo_fence())
            return false;
    }
    return ergo_rows(s, ERGO_SUM, b, d, s->branch, NULL, s->routes, NULL, s->shared, NULL, 0,
                     used_routes);
}

#ifndef __APPLE__
static void ergo_hint_next(const ergo_session *s, unsigned layer, unsigned b) {
    if (layer >= DS4_N_LAYER || layer < g_ds4_shape.n_leading_dense ||
        b * DS4_N_EXPERT_USED < 3 * DS4_N_EXPERT)
        return;
    const ergo_layer *l = s->m->layers + layer;
    const ds4_tensor *tensors[] = {l->up, l->down};
    for (unsigned j = 0; j < 2; j++) {
        const ds4_tensor *t = tensors[j];
        (void)posix_fadvise(s->io.fd, (off_t)t->abs_offset, (off_t)t->bytes, POSIX_FADV_WILLNEED);
    }
}
#endif

static bool ergo_forward(ds4_session *session, const int *ids, unsigned b, unsigned pos, unsigned total_tokens,
                         bool logits, bool *interrupted) {
    ergo_session *s = session->ergo;
    if (!ds4_gpu_ergo_bind_device(session->engine->gpu_cfg.device_indices[0]))
        return false;
    if (s->io.direct_fd >= 0) {
        pthread_mutex_lock(&s->io.lock);
        s->io.use_direct = s->io.direct_decode || b * DS4_N_EXPERT_USED >= 3 * DS4_N_EXPERT;
        pthread_mutex_unlock(&s->io.lock);
    }
    unsigned d = DS4_N_EMBD, heads = DS4_N_HEAD, kv = DS4_N_HEAD_KV, hd = DS4_N_HEAD_DIM;
    for (unsigned i = 0; i < b; i++) {
        if ((unsigned)ids[i] >= DS4_N_VOCAB)
            return false;
        if (!ergo_read(s->io.fd, s->m->embedding->abs_offset + (uint64_t)(unsigned)ids[i] * d * 4,
                       (uint64_t)d * 4, s->emb_host + (size_t)i * d)) {
            pthread_mutex_lock(&s->io.lock);
            s->io.error = true;
            pthread_mutex_unlock(&s->io.lock);
            return false;
        }
    }
    if (!ds4_gpu_tensor_write(s->state, 0, s->emb_host, (uint64_t)b * d * 4))
        return false;
    for (unsigned j = 0; j < hd; j += 2) {
        float inv = 1.f / powf(g_ds4_shape.rope_freq_base, (float)j / hd);
        for (unsigned t = 0; t < b; t++) {
            double phase = (double)(pos + t) * inv;
            s->emb_host[t * hd + j] = (float)cos(phase);
            s->emb_host[t * hd + j + 1] = (float)sin(phase);
        }
    }
    if (!ds4_gpu_tensor_write(s->rope, 0, s->emb_host, (uint64_t)b * hd * 4) || !ds4_gpu_begin_commands())
        return false;
    uint32_t n = DS4_N_EXPERT;
    /* Apple SSDs benefit from sequentially reading entire expert matrices
     * at high route density. CUDA and ROCm keep reading the exact miss set. */
    bool staged = session->engine->backend == DS4_BACKEND_METAL && session->engine->ssd_streaming &&
                  b * DS4_N_EXPERT_USED >= 8 * n && s->nslots >= 2 * n + DS4_N_EXPERT_USED &&
                  s->nslots < (DS4_N_LAYER - g_ds4_shape.n_leading_dense) * n && ergo_banks(s);
    if (staged)
        ergo_stage_layer(s, g_ds4_shape.n_leading_dense);
    uint32_t power = session->engine->power_percent;
    unsigned displayed = pos;
    double fwd_t0 = now_sec();
    double io_before = s->io_wait_sec;
    if (b == 1)
        s->decode_steps++;
    else
        s->prefill_steps++;
    for (unsigned il = 0; il < DS4_N_LAYER; il++) {
        if (ds4_session_cancelled(session)) {
            *interrupted = true;
            return false;
        }
        double started = power < 100 ? now_sec() : 0;
        ergo_layer *l = s->m->layers + il;
        unsigned total = heads + 2 * kv;
        ds4_ergo_args p = {.op = ERGO_PREP,
                           .dim = d,
                           .rows = b * total,
                           .heads = heads,
                           .kv_heads = kv,
                           .head_dim = hd,
                           .pos = pos,
                           .cap = ergo_kv_capacity(s, il),
                           .window = (il + 1) % g_ds4_shape.n_full_attn_interval ? g_ds4_shape.n_swa : 0,
                           .eps = g_ds4_shape.rms_eps,
                           .theta = g_ds4_shape.rope_freq_base};
#ifndef __APPLE__
        ergo_hint_next(s, il + 1, b);
#endif
        if (!ergo_rows(s, ERGO_NORM, b, d, s->norm, NULL, s->state, l->w[E_AN], NULL, NULL, 0, 0) ||
            !ds4_gpu_ergo_project(s->qkv, l->w[E_QKV], s->norm, l->wt[E_QKV], d, total * hd, b) ||
            !ds4_gpu_ergo_rows(&p, s->q, s->kv[il], s->qkv, l->w[E_QN], l->w[E_KN], s->rope))
            return false;
        p.op = ERGO_ATTN;
        p.rows = b * heads;
        if (!ds4_gpu_ergo_rows(&p, s->attn, s->kv[il], s->q, NULL, NULL, NULL) ||
            !ds4_gpu_ergo_project(s->branch, l->w[E_O], s->attn, l->wt[E_O], d, d, b) ||
            !ergo_rows(s, ERGO_MIX, b, d, s->state, s->state, s->branch, l->w[E_AP], l->w[E_AR], NULL, 0,
                       0) ||
            !ergo_rows(s, ERGO_NORM, b, d, s->norm, NULL, s->state, l->w[E_FN], NULL, NULL, 0, 0))
            return false;
        if (il < g_ds4_shape.n_leading_dense) {
            if (!ergo_shared(s, l, b, g_ds4_shape.n_ff_dense, false))
                return false;
        } else {
            if (!ds4_gpu_ergo_project(s->scores, l->w[E_ROUTER], s->norm, l->wt[E_ROUTER], d, DS4_N_EXPERT, b) ||
                !ergo_fence() || !ergo_moe(s, il, b, staged))
                return false;
        }
        if (!ergo_rows(s, ERGO_MIX, b, d, s->state, s->state, s->branch, l->w[E_FP], l->w[E_FR], NULL, 0, 0))
            return false;
        if (power < 100) {
            if (!ergo_fence())
                return false;
            graph_power_sleep(now_sec() - started, power);
            if (!ds4_gpu_begin_commands())
                return false;
        }
        if (b > 1 && session->display_progress && il + 1 < DS4_N_LAYER) {
            unsigned current = pos + (uint64_t)b * (il + 1) / DS4_N_LAYER;
            if (current > displayed) {
                session->display_progress(session->display_progress_ud, "prefill_display", current, total_tokens);
                displayed = current;
            }
        }
    }
    if (logits) {
        ds4_gpu_tensor *last = ds4_gpu_tensor_view(s->state, (uint64_t)(b - 1) * d * 4, (uint64_t)d * 4);
        bool ok = last && ergo_rows(s, ERGO_NORM, 1, d, s->norm, NULL, last, s->m->norm, NULL, NULL, 0, 0) &&
                  ds4_gpu_ergo_project(s->head, s->m->output, s->norm, s->m->output_type, d, DS4_N_VOCAB, 1);
        ds4_gpu_tensor_free(last);
        if (!ok)
            return false;
    }
    bool ok = ergo_fence() &&
              (!logits || ds4_gpu_tensor_read(s->head, 0, session->logits, (uint64_t)DS4_N_VOCAB * 4));
    double fwd_elapsed = now_sec() - fwd_t0;
    double io_delta = s->io_wait_sec - io_before;
    if (fwd_elapsed > io_delta)
        s->gpu_compute_sec += fwd_elapsed - io_delta;
    return ok;
}

static int ergo_extend(ds4_session *s, const int *ids, unsigned count, char *err, size_t errlen) {
    ergo_session *g = s->ergo;
    if (!count || count > (uint32_t)(s->ctx_size - s->checkpoint.len) || g->failed) {
        snprintf(err, errlen, "Ergo session is unavailable or prompt exceeds context");
        return 1;
    }
    for (unsigned j = 0; j < count; j++)
        if ((unsigned)ids[j] >= DS4_N_VOCAB) {
            snprintf(err, errlen, "invalid Ergo token ID");
            return 1;
        }
    unsigned at = 0, target = (unsigned)s->checkpoint.len + count;
    if (count > 1 && s->display_progress)
        s->display_progress(s->display_progress_ud, "prefill_display", s->checkpoint.len, target);
    while (at < count) {
        if (ds4_session_cancelled(s)) {
            snprintf(err, errlen, "Ergo request cancelled");
            return DS4_SESSION_SYNC_INTERRUPTED;
        }
        unsigned b = count - at;
        if (b > g->batch)
            b = g->batch;
        /* A progress callback may save the checkpoint at a chunk boundary.
         * Produce its logits before publishing the durable token position. */
        bool logits = at + b == count || s->progress;
        bool interrupted = false;
        if (!ergo_forward(s, ids + at, b, (unsigned)s->checkpoint.len, target, logits, &interrupted)) {
            bool gpu_ok = ds4_gpu_synchronize();
            bool reads_ok = ergo_wait_reads(&g->io, g->io.total_items, NULL);
            s->checkpoint_valid = false;
            if (interrupted && gpu_ok && reads_ok) {
                snprintf(err, errlen, "Ergo request cancelled");
                return DS4_SESSION_SYNC_INTERRUPTED;
            }
            if (gpu_ok && !reads_ok) {
                /* A failed read can leave a published cache key pointing to
                 * partial weights. All workers and GPU commands have drained.
                 * Drop cached keys and replay the retained tokens on retry. */
                for (uint32_t j = 0; j < g->nslots; j++) {
                    ergo_slot *slot = &g->io.slots[j];
                    if (slot->key >= 0)
                        g->directory[slot->key] = -1;
                    slot->key = -1;
                    slot->age = 0;
                }
                pthread_mutex_lock(&g->io.lock);
                g->io.error = false;
                pthread_mutex_unlock(&g->io.lock);
            } else {
                g->failed = true;
            }
            snprintf(err, errlen, reads_ok ? "Ergo GPU execution failed" : "Ergo SSD read failed");
            return 1;
        }
        for (unsigned j = 0; j < b; j++)
            token_vec_push(&s->checkpoint, ids[at + j]);
        s->checkpoint_valid = logits;
        at += b;
        if (count > 1)
            ds4_session_report_progress(s, "prefill_chunk", s->checkpoint.len, target);
    }
    return 0;
}

/* A caller can rewind farther than the local-attention ring still holds.
 * Replay the retained transcript before accepting the next decoded token. */
static int ergo_append(ds4_session *s, const int *ids, unsigned count, char *err, size_t errlen) {
    if (!s->checkpoint_valid && s->checkpoint.len && !s->ergo->failed) {
        ds4_tokens previous = s->checkpoint;
        s->checkpoint = (ds4_tokens){0};
        int rc = ergo_extend(s, previous.v, (unsigned)previous.len, err, errlen);
        if (rc) {
            ds4_tokens_free(&s->checkpoint);
            s->checkpoint = previous;
            s->checkpoint_valid = false;
            return rc;
        }
        ds4_tokens_free(&previous);
    }
    return ergo_extend(s, ids, count, err, errlen);
}

static int ergo_sync(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen) {
    if (!prompt || prompt->len < 1 || prompt->len > s->ctx_size) {
        snprintf(err, errlen, "Ergo prompt exceeds context or is empty");
        return 1;
    }
    /* A sliding KV ring permits append. An edited or rewound prompt must
     * replay from zero because its old window may already be overwritten. */
    if (!s->checkpoint_valid || s->checkpoint.len > prompt->len ||
        (s->checkpoint.len && memcmp(s->checkpoint.v, prompt->v, s->checkpoint.len * sizeof(int)))) {
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
    }
    int start = s->checkpoint.len;
    if (start == prompt->len)
        return 0;
    return ergo_append(s, prompt->v + start, (unsigned)(prompt->len - start), err, errlen);
}

/* Serialize live KV rows in chronological order. This also permits restoring
 * into a different context size or prefill chunk, whose ring has a different
 * physical wrap point. Expert weights are pure file-backed cache entries. */
static uint32_t ergo_live_rows(uint32_t layer, uint32_t pos) {
    if ((layer + 1) % g_ds4_shape.n_full_attn_interval && pos > g_ds4_shape.n_swa)
        return g_ds4_shape.n_swa;
    return pos;
}

static uint64_t ergo_payload_size(uint32_t pos, size_t kv_word) {
    uint64_t rows = 0;
    for (uint32_t l = 0; l < DS4_N_LAYER; l++)
        rows += ergo_live_rows(l, pos);
    uint64_t words = DS4_SESSION_PAYLOAD_U32_FIELDS + (uint64_t)pos + DS4_N_VOCAB;
    return words * sizeof(uint32_t) + 64 + 2 * rows * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * kv_word;
}

static uint64_t ergo_payload_bytes(ds4_session *s, uint32_t pos) {
    return s->ergo && pos ? ergo_payload_size(pos, sizeof(uint16_t)) : 0;
}

/* The GPU stores packed BF16 keys and values (uint16_t). When restoring a
 * legacy F32 checkpoint (packed == false), shrink F32 words down to BF16. */
static int ergo_packed_span(FILE *fp, ds4_gpu_tensor *kv, uint64_t offset, uint64_t bytes, uint8_t *buf,
                            bool packed, uint64_t *remaining, char *err, size_t errlen) {
    while (bytes) {
        size_t n = bytes < (DS4_SESSION_IO_CHUNK / 2) ? (size_t)bytes : (DS4_SESSION_IO_CHUNK / 2);
        if (remaining) {
            if (packed) {
                if (payload_read_bytes(fp, buf, n, remaining, err, errlen))
                    return 1;
            } else {
                if (payload_read_bytes(fp, buf, n * 2, remaining, err, errlen))
                    return 1;
                for (size_t j = 0; j < n / sizeof(uint16_t); j++) {
                    uint32_t word;
                    memcpy(&word, buf + j * sizeof(word), sizeof(word));
                    uint16_t hi = (uint16_t)(word >> 16);
                    memcpy(buf + j * sizeof(hi), &hi, sizeof(hi));
                }
            }
            if (!ds4_gpu_tensor_write(kv, offset, buf, n)) {
                payload_set_err(err, errlen, "cannot restore Ergo KV cache");
                return 1;
            }
        } else {
            if (!ds4_gpu_tensor_read(kv, offset, buf, n)) {
                payload_set_err(err, errlen, "cannot read Ergo KV cache");
                return 1;
            }
            if (payload_write_bytes(fp, buf, n, err, errlen))
                return 1;
        }
        offset += n;
        bytes -= n;
    }
    return 0;
}

static int ergo_transfer_kv(ds4_session *s, FILE *fp, uint32_t pos, bool packed, uint64_t *remaining,
                            char *err, size_t errlen) {
    if (!ds4_gpu_ergo_bind_device(s->engine->gpu_cfg.device_indices[0])) {
        snprintf(err, errlen, "cannot select Ergo GPU for KV transfer");
        return 1;
    }
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    uint64_t stride = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM * sizeof(uint16_t);
    int rc = 0;
    for (uint32_t l = 0; l < DS4_N_LAYER && !rc; l++) {
        uint32_t cap = ergo_kv_capacity(s->ergo, l);
        for (unsigned plane = 0; plane < 2 && !rc; plane++) {
            for (uint32_t first = pos - ergo_live_rows(l, pos); first < pos && !rc;) {
                uint32_t row = first % cap, n = cap - row;
                if (n > pos - first)
                    n = pos - first;
                uint64_t offset = ((uint64_t)plane * cap + row) * stride;
                ds4_gpu_tensor *kv = s->ergo->kv[l];
                rc = ergo_packed_span(fp, kv, offset, n * stride, buf, packed, remaining, err, errlen);
                first += n;
            }
        }
    }
    free(buf);
    return rc;
}

#define ERGO_PAYLOAD_TAG 0x45524731u
static int ergo_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    const uint32_t pos = (uint32_t)s->checkpoint.len;
    const uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS] = {DS4_SESSION_PAYLOAD_MAGIC,
                                                        DS4_SESSION_PAYLOAD_VERSION,
                                                        s->ergo->ctx,
                                                        DS4_N_LAYER,
                                                        DS4_N_HEAD_KV,
                                                        DS4_N_HEAD_DIM,
                                                        g_ds4_shape.n_swa,
                                                        pos,
                                                        DS4_N_EMBD,
                                                        g_ds4_shape.n_full_attn_interval,
                                                        1, /* BF16 KV on disk */
                                                        DS4_N_VOCAB,
                                                        ERGO_PAYLOAD_TAG};
    ds4_str id = {0};
    if (!pos || !model_get_string(&s->engine->model, "ergo.calibration.sha256", &id) || id.len != 64) {
        payload_set_err(err, errlen, "Ergo checkpoint has no valid model identity or token history");
        return 1;
    }
    for (unsigned j = 0; j < DS4_SESSION_PAYLOAD_U32_FIELDS; j++)
        if (payload_write_u32(fp, h[j], err, errlen))
            return 1;
    for (uint32_t j = 0; j < pos; j++)
        if (payload_write_u32(fp, s->checkpoint.v[j], err, errlen))
            return 1;
    if (payload_write_bytes(fp, id.ptr, 64, err, errlen) ||
        payload_write_bytes(fp, s->logits, (uint64_t)DS4_N_VOCAB * sizeof(float), err, errlen))
        return 1;
    return ergo_transfer_kv(s, fp, pos, true, NULL, err, errlen);
}

static int ergo_load_payload(ds4_session *s, FILE *fp, const uint32_t *h, uint64_t remaining, char *err,
                             size_t errlen) {
    const uint32_t pos = h[7];
    if (s->ergo->failed || h[12] != ERGO_PAYLOAD_TAG || !pos || pos > h[2] || pos > s->ergo->ctx ||
        h[3] != DS4_N_LAYER || h[4] != DS4_N_HEAD_KV || h[5] != DS4_N_HEAD_DIM || h[6] != g_ds4_shape.n_swa ||
        h[8] != DS4_N_EMBD || h[9] != g_ds4_shape.n_full_attn_interval || h[10] > 1 ||
        h[11] != DS4_N_VOCAB || remaining != ergo_payload_size(pos, h[10] ? sizeof(uint16_t) : sizeof(float)) -
                                                 sizeof(uint32_t) * DS4_SESSION_PAYLOAD_U32_FIELDS) {
        payload_set_err(err, errlen, "incompatible Ergo checkpoint");
        return 1;
    }
    ds4_tokens tokens = {0};
    int rc = 1;
    for (uint32_t j = 0; j < pos; j++) {
        uint32_t id;
        if (payload_read_u32(fp, &id, &remaining, err, errlen))
            goto done;
        if (id >= DS4_N_VOCAB) {
            payload_set_err(err, errlen, "invalid Ergo checkpoint token");
            goto done;
        }
        ds4_tokens_push(&tokens, (int)id);
    }
    ds4_str id = {0};
    char saved[64];
    if (payload_read_bytes(fp, saved, sizeof(saved), &remaining, err, errlen))
        goto done;
    if (!model_get_string(&s->engine->model, "ergo.calibration.sha256", &id) || id.len != 64 ||
        memcmp(id.ptr, saved, sizeof(saved))) {
        payload_set_err(err, errlen, "Ergo checkpoint model identity mismatch");
        goto done;
    }
    s->checkpoint_valid = false;
    if (payload_read_bytes(fp, s->logits, (uint64_t)DS4_N_VOCAB * sizeof(float), &remaining, err, errlen) ||
        ergo_transfer_kv(s, fp, pos, h[10] == 1, &remaining, err, errlen))
        goto done;
    ds4_tokens_free(&s->checkpoint);
    s->checkpoint = tokens;
    tokens = (ds4_tokens){0};
    s->checkpoint_valid = true;
    rc = 0;
done:
    ds4_tokens_free(&tokens);
    return rc;
}
