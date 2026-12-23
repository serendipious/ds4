/* Pure-C DFlash2 block drafter for Qwen4-35B-A3B in DS4:
 *   - Zero internet download: loads local block_drafter/model.safetensors
 *   - Packs 5-layer Qwen3-style backbone linears + fc into one Q8_0 buffer
 *     at load time (~265 MiB) for full-speed Metal Q8_0 rows4_tok4 matmul
 *   - Keeps predecessor/successor pairwise codebooks zero-copy mmap'd in BF16
 *     for <15 us CPU bigram candidate rescoring
 *   - 100% lossless: target verifies every drafted token via full lm_head
 */

#ifndef DS4_DFLASH_H
#define DS4_DFLASH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    DS4_DFLASH_N_LAYERS    = 5,
    DS4_DFLASH_N_TAPS      = 5,
    DS4_DFLASH_HIDDEN      = 2048,
    DS4_DFLASH_FF          = 6144,
    DS4_DFLASH_N_HEADS     = 16,
    DS4_DFLASH_N_KV_HEADS  = 2,
    DS4_DFLASH_HEAD_DIM    = 128,
    DS4_DFLASH_WINDOW      = 2048,
    DS4_DFLASH_CONV_K      = 2,
    DS4_DFLASH_CONV_GROUP  = 16,
    DS4_DFLASH_CONV_OUT    = 512,   /* 2 * conv_k * (hidden / conv_group) */
    DS4_DFLASH_SEL_RANK    = 256,
    DS4_DFLASH_SEL_TOPK    = 16,
    DS4_DFLASH_MASK_ID     = 248077,
    DS4_DFLASH_VOCAB       = 248320,
    DS4_DFLASH_BLOCK_ROWS  = 4,     /* default anchor + 3 drafts */
    DS4_DFLASH_MAX_BLOCK   = 8,     /* full trained block size (anchor + 7 drafts) */
    DS4_DFLASH_MAX_DRAFTS  = 7,
};

typedef struct {
    uint64_t q_proj_off;
    uint64_t k_proj_off;
    uint64_t v_proj_off;
    uint64_t o_proj_off;
    uint64_t gate_proj_off;
    uint64_t up_proj_off;
    uint64_t down_proj_off;
    uint64_t attn_conv_dyn_off;
    uint64_t mlp_conv_dyn_off;

    /* F32 vectors inside f32_buf (byte offsets) */
    uint64_t input_ln_off;
    uint64_t post_ln_off;
    uint64_t q_norm_off;
    uint64_t k_norm_off;
    uint64_t attn_conv_base_off;
    uint64_t mlp_conv_base_off;
} ds4_dflash_layer_offs;

typedef struct ds4_dflash {
    int       st_fd;
    void     *st_map;
    uint64_t  st_size;

    /* Zero-copy BF16 codebooks in st_map ([248320, 256] uint16_t each) */
    const uint16_t *pred_codebook;
    const uint16_t *succ_codebook;

    /* Packed Q4_0 (default, ~144 MiB) or Q8_0 (~272 MiB) linear weights */
    void     *q8_buf;
    uint64_t  q8_bytes;
    bool      is_q4_0;

    /* Unpacked F32 norms + conv base kernels (page-aligned unified memory) */
    void     *f32_buf;
    uint64_t  f32_bytes;

    uint64_t  fc_off;
    uint64_t  sel_proj_off;
    uint64_t  hidden_norm_off;
    uint64_t  final_norm_off;

    uint32_t  tap_layers[DS4_DFLASH_N_TAPS];
    uint32_t  mask_token_id;
    float     rms_eps;
    float     rope_theta;

    ds4_dflash_layer_offs layers[DS4_DFLASH_N_LAYERS];
} ds4_dflash;

/* Open DFlash2 drafter from `dir` (expects model.safetensors). Returns NULL on error. */
ds4_dflash *ds4_dflash_open(const char *dir);

/* Release all buffers and unmap safetensors. */
void ds4_dflash_close(ds4_dflash *df);

/* Pairwise bigram greedy chain selection on CPU (<15 us):
 *   anchor: committed anchor token id
 *   n_drafts: number of proposal rows (typically 3)
 *   cand_ids: [n_drafts * 16] top-16 candidate vocab ids from GPU
 *   unary:    [n_drafts * 16] corresponding unary logits from GPU
 *   sel_proj: [n_drafts * 256] row_projection(x[1..n_drafts]) from GPU
 *   drafts_out: [n_drafts] selected token ids
 */
void ds4_dflash_select_greedy(const ds4_dflash *df, int anchor, uint32_t n_drafts,
                              const int32_t *cand_ids, const float *unary,
                              const float *sel_proj, int *drafts_out);

#endif /* DS4_DFLASH_H */
