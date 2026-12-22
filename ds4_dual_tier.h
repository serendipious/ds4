/* Pure-C Dual-Tier MoE engine for Qwen3.8-Flash-Next (125B) in DS4:
 *   - Cold tier: 1.58-bit trit5 shadows (24.26 GiB, zero-copy mmap'd safetensors)
 *   - Hot tier:  4-bit/g64 AoS expert slab in unified RAM + QD16 F_NOCACHE NVMe
 *                async promotion (zero GPU sync during decode)
 */

#ifndef DS4_DUAL_TIER_H
#define DS4_DUAL_TIER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct ds4_dual_tier ds4_dual_tier;

typedef struct {
    const void *shadow_map;
    uint64_t    shadow_map_bytes;
    uint64_t    s_off_wg;
    uint64_t    s_off_sg;
    uint64_t    s_off_wu;
    uint64_t    s_off_su;
    uint64_t    s_off_wd;
    uint64_t    s_off_sd;

    void       *hot_slab;
    uint64_t    hot_slab_bytes;
    int32_t    *slot_map;
    uint64_t    slot_map_bytes;

    uint32_t   *hit_hist;         /* per-layer slice [512] inside shared buffer */
    void       *hit_hist_base;    /* base pointer of full [n_layers * 512] buffer */
    uint64_t    hit_hist_bytes;   /* total allocation bytes of hit_hist_base */
    uint64_t    hit_hist_offset;  /* byte offset of this layer inside hit_hist_base */

    const void *lut_h4;
    uint64_t    lut_h4_bytes;

    uint32_t    n_experts;
    uint32_t    hot_slots;
    uint32_t    hidden_size;
    uint32_t    ff_dim;
    uint32_t    record_bytes;
    uint32_t    h_off_wg;
    uint32_t    h_off_sg;
    uint32_t    h_off_bg;
    uint32_t    h_off_wu;
    uint32_t    h_off_su;
    uint32_t    h_off_bu;
    uint32_t    h_off_wd;
    uint32_t    h_off_sd;
    uint32_t    h_off_bd;
} ds4_dual_tier_layer_view;

/* Open Dual-Tier store at `dir` (expects experts_q4.mtplx + shadows/layer_000..NNN.safetensors).
 * Returns NULL on error (diagnostic printed to stderr). */
ds4_dual_tier *ds4_dual_tier_open(const char *dir);

/* Stop NVMe worker pool, unmap shadows, free unified slabs, and release handle. */
void ds4_dual_tier_close(ds4_dual_tier *dt);

uint32_t ds4_dual_tier_n_layers(const ds4_dual_tier *dt);
uint32_t ds4_dual_tier_hot_slots(const ds4_dual_tier *dt);
uint64_t ds4_dual_tier_ram_bytes(const ds4_dual_tier *dt);

/* Fetch unified buffer pointers and byte offsets for layer `il`. */
bool ds4_dual_tier_layer_info(const ds4_dual_tier *dt, uint32_t il, ds4_dual_tier_layer_view *out);

/* Called at a quiescent GPU boundary (right after ds4_gpu_end_commands()).
 * Publishes completed background NVMe promotions into slot_map, updates hit/miss
 * telemetry from hit_hist, and queues top cold misses to the QD16 worker pool. */
void ds4_dual_tier_post_step(ds4_dual_tier *dt, uint32_t n_tokens);

/* Print hit rate and promotion summary to stderr. */
void ds4_dual_tier_print_stats(const ds4_dual_tier *dt);

#endif /* DS4_DUAL_TIER_H */
