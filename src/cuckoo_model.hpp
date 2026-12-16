/*
 * cuckoo_model.hpp — Full Qwen3.5-4B Hybrid Transformer / DeltaNet CPU Engine (`SPH4CPU` v4)
 * ===========================================================================================
 * Architecture Overview (`32` layers, `D = 2560`, `F = 9216`):
 *   - 24 Gated DeltaNet linear-attention layers (`3` out of every `4` layers):
 *       Constant-size `O(1)` memory per layer (`32` value heads x `[128, 128]` strict FP32
 *       recurrent matrix `dn_S` + `3 x 8192` causal 4-tap `conv1d` ring `dn_conv`).
 *   - 8 Grouped-Query Full-Attention layers (`L3, L7, ..., L31` — every 4th layer):
 *       `16` query heads / `4` KV heads (`GQA = 4`), `head_dim = 256` with partial RoPE on
 *       dims `[0..63]` (stored in IEEE FP16) and `Q8_0` block quantization on `[64..255]`,
 *       plus sigmoid output gating (`wq` produces `[Q | gate]`).
 *   - Pre-fused RMSNorm weights (`ln_absorbed = true`) and tied `embed_tokens` + `final_proj`.
 *   - Prefix state snapshot (`save_prefix_snapshot` / `restore_prefix_snapshot`) so a pinned
 *     system prompt is evaluated once and restored in ~milliseconds on subsequent turns.
 *   - Optional 1-layer Multi-Token Prediction (`MTP`) speculative draft head (`K = 1..3`)
 *     with exact FP32 DeltaNet replay rollback (`rollback_spec_to`) on rejected drafts.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "cuckoo_format.hpp"
#include "cuckoo_simd.hpp"

namespace cuckoo {

struct LayerWeights {
    bool is_full = false;
    // FullAttn
    TensorView wq, wk, wv, wo;
    const float *q_norm = nullptr;
    const float *k_norm = nullptr;
    // GatedDeltaNet
    TensorView wqkv, wz, wa, wb, wout;
    const float *conv_w = nullptr;     // [8192, 4] f32
    std::vector<float> conv_w_soa;     // [4, 8192] planar SoA f32 for SIMD 4-tap conv1d
    const float *neg_exp_A = nullptr;  // [32] f32
    const float *dt_bias = nullptr;    // [32] f32
    const float *la_norm = nullptr;    // [128] f32
    // MLP
    TensorView w_gate, w_up, w_down;
};

struct MtpWeights {
    bool present = false;
    TensorView fc;              // [D, 2*D]
    LayerWeights layer;         // single FullAttn + MLP transformer block
    TensorView norm_proj;       // [D, D] f16 (final projection to tied lm_head)
};

// Head-Major Hybrid KV cache for one FullAttn layer (`CAT(0) 1-Pole Q8` + trimmed NoPE-192):
//   - Head-major layout (`[kv_head][pos][...]`) gives 100% contiguous per-head reads, linear hardware
//     prefetching, and zero false sharing across threads.
//   - RoPE sub-block `[0..63]` stored in IEEE FP16 (`k_rot_f16`); NoPE tail `[64..hd)` stored tightly in
//     Q8_0 (`k_q`, zero dead `[0..63]` padding -> 25% smaller than padded layout); full `V` in Q8_0.
//   - CAT(0) Hyperbolic 1-Pole (`m_H`, Poincaré-ball Einstein midpoint with `r_max = 0.96`) quantized
//     to Q8_0 (`204 bytes / block / head` = `11.3x` smaller than FP32 3-pole -> L2-cache resident up to 128K!)
//     and scored across all 4 GQA query heads simultaneously via hardware INT8 `kv_dot_q8_192_4heads`!
struct KVLayerQ8 {
    static constexpr int32_t BLK_SIZE = 64;
    int32_t n_kv = 4;
    int32_t hd = 256;
    int32_t nope_off = 64;
    int32_t nope_dim = 192;
    int32_t nope_blks = 3;
    int32_t v_blks = 4;
    int32_t cap = 0;
    int32_t head_stride = 0; // padded stride >= cap to eliminate power-of-2 L1/L2 cache-set aliasing across KV heads!
    int32_t len = 0;
    int32_t max_blks = 0;
    int32_t pole_stride = 0;
    int32_t blk_ready = 0;
    std::vector<uint16_t> k_rot_f16; // [n_kv][head_stride][64]
    std::vector<int8_t>   k_q;       // [n_kv][head_stride][nope_dim]
    std::vector<float>    k_s;       // [n_kv][head_stride][nope_blks]
    std::vector<int8_t>   v_q;       // [n_kv][head_stride][hd]
    std::vector<float>    v_s;       // [n_kv][head_stride][v_blks]
    std::vector<int8_t>   cat0_q;    // [n_kv][pole_stride][nope_dim] (CAT(0) 1-Pole m_H in Q8_0!)
    std::vector<float>    cat0_s;    // [n_kv][pole_stride][nope_blks]

    void allocate(int32_t n_kv_heads, int32_t head_dim, int32_t max_ctx) {
        n_kv = n_kv_heads; hd = head_dim; cap = max_ctx; len = 0;
        nope_off    = (hd > 64) ? 64 : 0;
        nope_dim    = hd - nope_off;
        nope_blks   = nope_dim / 64;
        v_blks      = hd / 64;
        head_stride = cap + ((cap & 63) == 0 ? 17 : 0);
        max_blks    = (cap + BLK_SIZE - 1) / BLK_SIZE;
        pole_stride = max_blks + ((max_blks & 15) == 0 ? 5 : 0);
        blk_ready   = 0;
        const size_t slots   = size_t(n_kv) * size_t(head_stride);
        const size_t p_slots = size_t(n_kv) * size_t(pole_stride);
        k_rot_f16.assign(slots * 64, 0);
        k_q.assign(slots * size_t(nope_dim), 0);
        k_s.assign(slots * size_t(nope_blks), 0.0f);
        v_q.assign(slots * size_t(hd), 0);
        v_s.assign(slots * size_t(v_blks), 0.0f);
        cat0_q.assign(p_slots * size_t(nope_dim), 0);
        cat0_s.assign(p_slots * size_t(nope_blks), 0.0f);
    }

    void truncate(int32_t new_len) {
        int32_t cl = std::max<int32_t>(0, std::min<int32_t>(new_len, cap));
        len = cl;
        blk_ready = cl / BLK_SIZE;
    }

    inline const int8_t *cat0_q_ptr(int32_t kv_head, int32_t blk) const {
        return cat0_q.data() + (size_t(kv_head) * size_t(pole_stride) + size_t(blk)) * size_t(nope_dim);
    }

    inline const float *cat0_s_ptr(int32_t kv_head, int32_t blk) const {
        return cat0_s.data() + (size_t(kv_head) * size_t(pole_stride) + size_t(blk)) * size_t(nope_blks);
    }

    // Unpack quantized CAT(0) 1-Pole `m_H` to float32 (for unit tests & diagnostics)
    void unpack_cat0_pole(int32_t blk, int32_t kv_head, float *out_nope) const {
        const int8_t *pq = cat0_q_ptr(kv_head, blk);
        const float  *ps = cat0_s_ptr(kv_head, blk);
        for (int b = 0; b < nope_blks; ++b) {
            const float sc = ps[b];
            for (int i = 0; i < 64; ++i) out_nope[b * 64 + i] = float(pq[b * 64 + i]) * sc;
        }
    }

    // Thread-safe per-(blk, kv_head) CAT(0) Hyperbolic 1-Pole (`m_H`) builder (L1-resident, 0 heap alloc!)
    void finalize_block_cat0_head(int32_t blk, int32_t h) {
        if (blk < 0 || blk >= max_blks || h < 0 || h >= n_kv) return;
        const int32_t p0 = blk * BLK_SIZE;
        constexpr float INV_BLK = 1.0f / float(BLK_SIZE);

        alignas(64) float kt_stack[BLK_SIZE * 192];
        std::vector<float> kt_heap;
        float *kt_buf = kt_stack;
        if (nope_dim > 192) {
            kt_heap.resize(size_t(BLK_SIZE) * size_t(nope_dim));
            kt_buf = kt_heap.data();
        }
        alignas(64) float c_b_stack[256];
        alignas(64) float m_h_stack[256];
        std::vector<float> c_b_heap, m_h_heap;
        float *c_b = (nope_dim <= 256) ? c_b_stack : (c_b_heap.resize(size_t(nope_dim)), c_b_heap.data());
        float *m_h = (nope_dim <= 256) ? m_h_stack : (m_h_heap.resize(size_t(nope_dim)), m_h_heap.data());
        std::memset(c_b, 0, sizeof(float) * size_t(nope_dim));
        std::memset(m_h, 0, sizeof(float) * size_t(nope_dim));

        const size_t head_base = size_t(h) * size_t(head_stride);
        for (int t = 0; t < BLK_SIZE; ++t) {
            const size_t slot = head_base + size_t(p0 + t);
            float *kt = kt_buf + size_t(t) * size_t(nope_dim);
            const int8_t *kq = k_q.data() + slot * size_t(nope_dim);
            const float  *ks = k_s.data() + slot * size_t(nope_blks);
            for (int b = 0; b < nope_blks; ++b) {
                const float sc = ks[b];
                const int8_t *src = kq + b * 64;
                float *dst = kt + b * 64;
                for (int i = 0; i < 64; ++i) dst[i] = float(src[i]) * sc;
            }
            simd_vec_add_inplace(c_b, kt, nope_dim);
        }
        for (int d = 0; d < nope_dim; ++d) c_b[d] *= INV_BLK;

        // Poincaré-ball Einstein midpoint Lorentz weighting (`r_max = 0.96`):
        // automatically amplifies rare semantic needles over background clutter in ONE single pole!
        float n2[BLK_SIZE];
        float max_n2 = 1e-12f;
        for (int t = 0; t < BLK_SIZE; ++t) {
            float d2 = simd_dist2_f32(kt_buf + size_t(t) * size_t(nope_dim), c_b, nope_dim);
            n2[t] = d2;
            if (d2 > max_n2) max_n2 = d2;
        }
        const float r2_over_max = (0.96f * 0.96f) / max_n2;
        float sum_g = 0.0f;
        for (int t = 0; t < BLK_SIZE; ++t) {
            float u_n2 = std::min(n2[t] * r2_over_max, 0.999f);
            float g = 1.0f / std::sqrt(1.0f - u_n2);
            sum_g += g;
            simd_axpy_f32(m_h, g, kt_buf + size_t(t) * size_t(nope_dim), nope_dim);
        }
        const float inv_g = 1.0f / std::max(sum_g, 1e-12f);
        for (int d = 0; d < nope_dim; ++d) m_h[d] *= inv_g;

        const size_t p_slot = size_t(h) * size_t(pole_stride) + size_t(blk);
        int8_t *pq_dst = cat0_q.data() + p_slot * size_t(nope_dim);
        float  *ps_dst = cat0_s.data() + p_slot * size_t(nope_blks);
        for (int b = 0; b < nope_blks; ++b) {
            quant64(m_h + b * 64, pq_dst + b * 64, ps_dst[b]);
        }
    }

    static inline void build_merged_ranges(
        const std::vector<int32_t> &sel_blks,
        int32_t loc_start_blk,
        int32_t T_cur,
        std::vector<std::pair<int32_t, int32_t>> &tok_ranges
    ) {
        tok_ranges.clear();
        auto push_merged = [&](int32_t a, int32_t b_end) {
            if (a >= b_end) return;
            if (!tok_ranges.empty() && tok_ranges.back().second == a) {
                tok_ranges.back().second = b_end;
            } else {
                tok_ranges.push_back({a, b_end});
            }
        };
        push_merged(0, std::min<int32_t>(BLK_SIZE, T_cur)); // Sink block 0
        for (int32_t b : sel_blks) {
            push_merged(b * BLK_SIZE, std::min<int32_t>((b + 1) * BLK_SIZE, T_cur));
        }
        push_merged(loc_start_blk * BLK_SIZE, T_cur); // Local causal window + current token
    }

    // Ultra-fast 4-head GQA Q8 SIMD CAT(0) 1-Pole selector (per-head softmax gauge calibration):
    // Supports `n_q_groups = 1` (decode/verify) OR `n_q_groups = 4` (`q_pool4` prefill chunk pooling)!
    // Loads each 204-byte Q8 pole ONCE from L2 across all `4 * n_q_groups` virtual query heads!
    void select_cat0_blocks_4heads(
        int32_t kv_head,
        const ActQ8LinBlock64 (*q_groups)[4][4],
        int n_q_groups,
        int32_t far_end_blk,
        int32_t top_b,
        float attn_scale,
        std::vector<float> &head_scores_scratch,
        std::vector<std::pair<float, int32_t>> &blk_sc,
        std::vector<int32_t> &sel_blks
    ) const {
        const int n_far = far_end_blk - 1;
        const int n_vh  = n_q_groups * 4;
        head_scores_scratch.resize(size_t(n_vh) * size_t(n_far));
        blk_sc.resize(size_t(n_far));
        for (int bi = 0; bi < n_far; ++bi) blk_sc[size_t(bi)] = { -1.0f, 1 + bi };

        float max_vh[16];
        for (int vh = 0; vh < n_vh; ++vh) max_vh[vh] = -1e30f;

        const int8_t *pq_base = cat0_q.data() + size_t(kv_head) * size_t(pole_stride) * size_t(nope_dim);
        const float  *ps_base = cat0_s.data() + size_t(kv_head) * size_t(pole_stride) * size_t(nope_blks);

        // Single linear contiguous pass over L2-resident poles `[1 .. far_end_blk - 1]`!
        for (int bi = 0; bi < n_far; ++bi) {
            const int32_t b = 1 + bi;
            const int8_t *pq = pq_base + size_t(b) * size_t(nope_dim);
            const float  *ps = ps_base + size_t(b) * size_t(nope_blks);
            for (int qg = 0; qg < n_q_groups; ++qg) {
                float s4[4];
                kv_dot_q8_192_4heads(pq, ps, q_groups[qg], attn_scale, s4);
                const int vh0 = qg * 4;
                for (int g = 0; g < 4; ++g) {
                    const int vh = vh0 + g;
                    head_scores_scratch[size_t(vh) * size_t(n_far) + size_t(bi)] = s4[g];
                    if (s4[g] > max_vh[vh]) max_vh[vh] = s4[g];
                }
            }
        }

        // Exact per-head softmax gauge calibration (immune to 20x diffuse distractor heads!)
        for (int vh = 0; vh < n_vh; ++vh) {
            float *sg = head_scores_scratch.data() + size_t(vh) * size_t(n_far);
            const float mx = max_vh[vh];
            float sum_eg = 0.0f;
            for (int bi = 0; bi < n_far; ++bi) {
                float e = fast_exp_scalar_f32(sg[size_t(bi)] - mx);
                sg[size_t(bi)] = e;
                sum_eg += e;
            }
            const float inv_z = (sum_eg > 0.0f) ? (1.0f / sum_eg) : 0.0f;
            for (int bi = 0; bi < n_far; ++bi) {
                float p = sg[size_t(bi)] * inv_z;
                if (p > blk_sc[size_t(bi)].first) blk_sc[size_t(bi)].first = p;
            }
        }

        std::nth_element(blk_sc.begin(), blk_sc.begin() + top_b, blk_sc.end(),
            [](const auto &a, const auto &b) { return a.first > b.first; });
        sel_blks.resize(size_t(top_b));
        for (int k = 0; k < top_b; ++k) sel_blks[size_t(k)] = blk_sc[size_t(k)].second;
        std::sort(sel_blks.begin(), sel_blks.end());
    }

    // Generic GQA / arbitrary head_dim CAT(0) 1-Pole Q8 selector
    void select_cat0_ranges_generic(
        int32_t kv_head,
        const ActQ8LinBlock64 *qh_q8_grp, // [n_q_heads][8]
        int n_q_heads,
        int32_t T_cur,
        int32_t loc_start_blk,
        int32_t far_end_blk,
        int32_t top_b,
        float attn_scale,
        std::vector<float> &head_scores_scratch,
        std::vector<std::pair<float, int32_t>> &blk_sc,
        std::vector<int32_t> &sel_blks,
        std::vector<std::pair<int32_t, int32_t>> &tok_ranges
    ) const {
        const int n_far = far_end_blk - 1;
        head_scores_scratch.resize(size_t(n_q_heads) * size_t(n_far));
        blk_sc.resize(size_t(n_far));
        for (int bi = 0; bi < n_far; ++bi) blk_sc[size_t(bi)] = { -1.0f, 1 + bi };

        const int8_t *pq_base = cat0_q.data() + size_t(kv_head) * size_t(pole_stride) * size_t(nope_dim);
        const float  *ps_base = cat0_s.data() + size_t(kv_head) * size_t(pole_stride) * size_t(nope_blks);
        const int qb_off = (nope_off > 0) ? 1 : 0;

        for (int g = 0; g < n_q_heads; ++g) {
            const ActQ8LinBlock64 *qg = qh_q8_grp + size_t(g) * 8 + qb_off;
            float *sg = head_scores_scratch.data() + size_t(g) * size_t(n_far);
            float max_sg = -1e30f;
            for (int bi = 0; bi < n_far; ++bi) {
                const int32_t b = 1 + bi;
                float s = kv_dot_q8_1head(
                    pq_base + size_t(b) * size_t(nope_dim),
                    ps_base + size_t(b) * size_t(nope_blks),
                    qg, nope_blks, attn_scale
                );
                sg[size_t(bi)] = s;
                if (s > max_sg) max_sg = s;
            }
            float sum_eg = 0.0f;
            for (int bi = 0; bi < n_far; ++bi) {
                float e = fast_exp_scalar_f32(sg[size_t(bi)] - max_sg);
                sg[size_t(bi)] = e;
                sum_eg += e;
            }
            const float inv_z = (sum_eg > 0.0f) ? (1.0f / sum_eg) : 0.0f;
            for (int bi = 0; bi < n_far; ++bi) {
                float p = sg[size_t(bi)] * inv_z;
                if (p > blk_sc[size_t(bi)].first) blk_sc[size_t(bi)].first = p;
            }
        }

        std::nth_element(blk_sc.begin(), blk_sc.begin() + top_b, blk_sc.end(),
            [](const auto &a, const auto &b) { return a.first > b.first; });
        sel_blks.resize(size_t(top_b));
        for (int k = 0; k < top_b; ++k) sel_blks[size_t(k)] = blk_sc[size_t(k)].second;
        std::sort(sel_blks.begin(), sel_blks.end());
        build_merged_ranges(sel_blks, loc_start_blk, T_cur, tok_ranges);
    }

    static inline void quant64(const float *src, int8_t *dst_q, float &dst_s) {
        float amax = quantize_block64_lin_simd(src, dst_q, nullptr);
        dst_s = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    }

    static inline void quantize_query_tail_q8(const float *q, int hd_val, ActQ8LinBlock64 *dst) {
        const int nb = hd_val / 64;
        constexpr float INV_127 = 1.0f / 127.0f;
        dst[0].scale = 0.0f;
#if defined(CUCKOO_X86_VNNI)
        dst[0].sum_x = 0;
        dst[0].bias_sc = 0.0f;
#endif
        for (int b = 1; b < nb; ++b) {
#if defined(CUCKOO_X86_VNNI)
            int32_t sx = 0;
            float amax = quantize_block64_lin_simd(q + b * 64, dst[b].q, nullptr, &sx);
            float sc = (amax > 1e-8f) ? (amax * INV_127) : 0.0f;
            dst[b].scale = sc;
            dst[b].sum_x = sx;
            dst[b].bias_sc = sc * 128.0f * float(sx);
#elif defined(CUCKOO_SIMD_AVX2)
            float amax = quantize_block64_lin_simd(q + b * 64, dst[b].q, dst[b].aq);
            dst[b].scale = (amax > 1e-8f) ? (amax * INV_127) : 0.0f;
#else
            float amax = quantize_block64_lin_simd(q + b * 64, dst[b].q, nullptr);
            dst[b].scale = (amax > 1e-8f) ? (amax * INV_127) : 0.0f;
#endif
        }
    }

    // Thread-safe single-(kv_head, pos) pack into head-major contiguous storage
    inline void append_head_at(int32_t h, int32_t pos, const float *kh_src, const float *vh_src) {
        const size_t slot = size_t(h) * size_t(head_stride) + size_t(pos);
        kv_pack_f16_64(kh_src, k_rot_f16.data() + slot * 64);
        int8_t *kq_dst = k_q.data() + slot * size_t(nope_dim);
        float  *ks_dst = k_s.data() + slot * size_t(nope_blks);
        for (int b = 0; b < nope_blks; ++b) {
            quant64(kh_src + nope_off + b * 64, kq_dst + b * 64, ks_dst[b]);
        }
        int8_t *vq_dst = v_q.data() + slot * size_t(hd);
        float  *vs_dst = v_s.data() + slot * size_t(v_blks);
        for (int b = 0; b < v_blks; ++b) {
            quant64(vh_src + b * 64, vq_dst + b * 64, vs_dst[b]);
        }
    }

    void append(const float *k_src, const float *v_src) {
        if (len >= cap) return;
        const int32_t pos = len;
        for (int h = 0; h < n_kv; ++h) {
            append_head_at(h, pos, k_src + size_t(h) * size_t(hd), v_src + size_t(h) * size_t(hd));
        }
        ++len;
        if ((len % BLK_SIZE) == 0 && blk_ready < max_blks) {
            for (int h = 0; h < n_kv; ++h) finalize_block_cat0_head(blk_ready, h);
            ++blk_ready;
        }
    }

    // Head-major 4-head GQA hybrid dot product (`hd = 256`): contiguous per kv_head!
    inline void dot_k_4heads(
        int32_t pos, int32_t kv_head,
        const float qh_f32[4][256], const ActQ8LinBlock64 qh_q8[4][4],
        float attn_scale, float out_s[4]
    ) const {
        const size_t slot = size_t(kv_head) * size_t(head_stride) + size_t(pos);
        kv_dot_rot64_f16_q8_nope192_4heads(
            k_rot_f16.data() + slot * 64,
            k_q.data() + slot * 192,
            k_s.data() + slot * 3,
            qh_f32, qh_q8, attn_scale, out_s);
    }

    inline float dot_k_1head(
        int32_t pos, int32_t kv_head,
        const float *qh_f32, const ActQ8LinBlock64 *qh_q8, float attn_scale
    ) const {
        const size_t slot = size_t(kv_head) * size_t(head_stride) + size_t(pos);
        return kv_dot_rot64_f16_q8_nope_1head(
            k_rot_f16.data() + slot * 64,
            k_q.data() + slot * size_t(nope_dim),
            k_s.data() + slot * size_t(nope_blks),
            qh_f32, qh_q8, (hd > 64) ? nope_blks : 0, attn_scale);
    }

    // Head-major 4-head GQA SIMD value accumulation (`hd = 256`): contiguous per kv_head!
    inline void add_v_4heads(int32_t pos, int32_t kv_head, const float probs[4], float *oh0, float *oh1, float *oh2, float *oh3) const {
        const size_t slot = size_t(kv_head) * size_t(head_stride) + size_t(pos);
        kv_add_v_4heads_hd256(v_q.data() + slot * 256, v_s.data() + slot * 4, probs, oh0, oh1, oh2, oh3);
    }

    // Single-head dot_k / add_v (kept for tests & arbitrary GQA configs)
    inline float dot_k(int32_t pos, int32_t kv_head, const float *q) const {
        ActQ8LinBlock64 qh[8];
        quantize_query_tail_q8(q, hd, qh);
        return dot_k_1head(pos, kv_head, q, qh, 1.0f);
    }

    inline void add_v(int32_t pos, int32_t kv_head, float prob, float *out) const {
        const size_t slot = size_t(kv_head) * size_t(head_stride) + size_t(pos);
        kv_add_v_1head(v_q.data() + slot * size_t(hd), v_s.data() + slot * size_t(v_blks), v_blks, prob, out);
    }
};

struct StateSnapshot {
    int32_t seq_len = 0;
    int32_t mtp_kv_len = 0;
    std::vector<std::vector<float>> dn_S;
    std::vector<std::vector<float>> dn_conv;
    std::vector<float> last_h; // hidden state of token `seq_len - 1` (for MTP pairing with next token!)
};

enum class LogitsMode {
    NONE = 0,
    LAST_ONLY = 1,
    ALL = 2,
};

// Sphere Prototype Folding Plan (strict 1-NN pole, never averaging!)
struct TnrProtoPlan {
    std::vector<int32_t> act_idx;
    std::vector<int32_t> skip_idx;
    std::vector<int32_t> best_act; // index into act_idx for each skipped token
};

// Cached tiny per-layer inputs for exact FP32 DeltaNet replay on MTP mismatch
struct DnReplayStep {
    std::vector<float> qkv; // [M, DN_QKV]
    std::vector<float> a;   // [M, DN_VH]
    std::vector<float> b;   // [M, DN_VH]
};

// =========================================================================
// Patented Two-Contour Geometric Hybrid KV + SSM Observer Window
// (Rospatent / FIPS Application No. 2026138397, zero word lists, zero forced </think>)
// =========================================================================
struct ObserverWindow {
    bool enabled = true;
    int win = 256;
    int max_p = 128;
    int n_seen = 0;
    int ring_pos = 0;
    float ema_thresh = 0.888f;
    int min_sustain = 40;
    int grid_row_sustain = 144;
    int sustain_cnt = 0;
    float theta_deg = 22.0f;
    int burst_len = 4;
    int burst_rem = 0;
    int cooldown = 0;
    int cooldown_len = 48;
    float gdn_cool_alpha = 0.60f;
    bool pending_gdn_cool = false;
    float cur_theta_rad = 0.0f;
    int32_t prompt_len = 0;
    int32_t sacred_floor = 0;
    bool in_think = true;
    int32_t shadow_lo = 0;
    int32_t shadow_hi = 0;
    int32_t triggers = 0;

    std::vector<float> ring;             // [win * D] L2-normalized states on S^{D-1}
    std::vector<int32_t> tok_ring;       // [win]
    std::vector<float> echo_ema;         // [max_p + 1]
    std::vector<int32_t> tok_match_run;  // [max_p + 1]
    std::vector<float> u_loop;           // [D] unit barycenter of detected loop
    std::vector<float> tmp_h;            // [D]

    void allocate(int D) {
        ring.assign(size_t(win) * size_t(D), 0.0f);
        tok_ring.assign(size_t(win), -1);
        echo_ema.assign(size_t(max_p + 1), 0.0f);
        tok_match_run.assign(size_t(max_p + 1), 0);
        u_loop.assign(size_t(D), 0.0f);
        tmp_h.assign(size_t(D), 0.0f);
        reset(0, true);
    }

    void reset(int32_t plen, bool in_think_init) {
        n_seen = 0;
        ring_pos = 0;
        sustain_cnt = 0;
        burst_rem = 0;
        cooldown = 0;
        pending_gdn_cool = false;
        cur_theta_rad = 0.0f;
        prompt_len = std::max<int32_t>(0, plen);
        sacred_floor = prompt_len; // [P0-1] User prompt [0..sacred_floor) is sacred and can NEVER be shadowed!
        in_think = in_think_init;
        shadow_lo = 0;
        shadow_hi = 0;
        triggers = 0;
        std::fill(echo_ema.begin(), echo_ema.end(), 0.0f);
        std::fill(tok_ring.begin(), tok_ring.end(), -1);
        std::fill(tok_match_run.begin(), tok_match_run.end(), 0);
    }

    inline bool is_active_intervention() const {
        return enabled && (pending_gdn_cool || burst_rem > 0 || cur_theta_rad > 1e-6f);
    }

    // Observe post-L_last hidden state `h_raw` (at `abs_pos`) paired with newly sampled `emitted_tok`.
    // Returns true iff a new two-contour window shift triggered on this step.
    bool observe_and_update(
        const float *h_raw,
        int D,
        int32_t abs_pos,
        int32_t emitted_tok,
        int32_t think_open_id,
        int32_t think_close_id
    ) {
        if (!enabled || D <= 0 || int(tmp_h.size()) != D) return false;
        if (emitted_tok == think_close_id) {
            in_think = false;
            sustain_cnt = 0;
            std::fill(tok_match_run.begin(), tok_match_run.end(), 0);
        } else if (emitted_tok == think_open_id) {
            in_think = true;
        }

        simd_l2_normalize_copy(h_raw, tmp_h.data(), D);
        const float *h = tmp_h.data();

        bool fired_now = false;
        const int n_avail = std::min(n_seen, max_p);
        if (n_avail >= 1) {
            const float eff_thresh = in_think ? ema_thresh : std::max(ema_thresh, 0.975f);
            float best_ema = -1.0f;
            int best_p = 0;
            int fund_p = 0;
            int exact_p = 0;

            for (int p = 1; p <= n_avail; ++p) {
                int slot = (ring_pos - p + win) % win;
                float c = simd_dot_f32(h, ring.data() + size_t(slot) * size_t(D), D);
                float win_p = float(std::max(6, std::min(14, std::max(p, 6))));
                float alpha_p = 1.0f / win_p;
                float e = (1.0f - alpha_p) * echo_ema[size_t(p)] + alpha_p * c;
                echo_ema[size_t(p)] = e;
                if (e > best_ema) { best_ema = e; best_p = p; }
                if (fund_p == 0 && e >= eff_thresh && n_seen >= std::max(8, 2 * p)) {
                    fund_p = p;
                }
                // Channel 2: Language-agnostic exact-return token cycle + sphere basin confirmation
                if (emitted_tok >= 0) {
                    if (emitted_tok == tok_ring[size_t(slot)]) {
                        int rm = tok_match_run[size_t(p)] + 1;
                        tok_match_run[size_t(p)] = rm;
                        if (exact_p == 0 && cooldown == 0) {
                            int req_tok = !in_think ? 384 : (p <= 3 ? std::max(96, grid_row_sustain) : std::max(32, std::min(128, 4 * p)));
                            float ema_floor = in_think ? std::min(eff_thresh, 0.80f) : 0.90f;
                            if (rm >= req_tok && e >= ema_floor) {
                                exact_p = p;
                            }
                        }
                    } else {
                        tok_match_run[size_t(p)] = 0;
                    }
                }
            }

            if (cooldown > 0) {
                --cooldown;
                sustain_cnt = 0;
            } else {
                if (fund_p > 0) ++sustain_cnt;
                else            sustain_cnt = std::max(0, sustain_cnt - 2);
            }

            const int ch1_p = (fund_p > 0) ? fund_p : best_p;
            const int req_trig = !in_think ? std::max(min_sustain, 384)
                                           : (ch1_p <= 3 ? std::max(min_sustain, grid_row_sustain) : min_sustain);
            const bool trig_ch1 = (fund_p > 0 && sustain_cnt >= req_trig);
            const bool trig_ch2 = (exact_p > 0);
            if (trig_ch1 || trig_ch2) {
                const int trig_p = trig_ch2 ? exact_p : fund_p;
                ++triggers;
                // 1) Stuck-loop barycenter `u_loop` on S^{D-1}
                const int L_b = std::min(n_seen, std::max(trig_p, 8));
                std::memcpy(u_loop.data(), h, sizeof(float) * size_t(D));
                for (int k = 1; k < L_b; ++k) {
                    int sl = (ring_pos - k + win) % win;
                    simd_vec_add_inplace(u_loop.data(), ring.data() + size_t(sl) * size_t(D), D);
                }
                simd_l2_normalize_copy(u_loop.data(), u_loop.data(), D);

                // 2a) Contour 1: Push stuck echo band into Full-Attention shadow `[shadow_lo, shadow_hi)`
                //     Strictly bounded below by `sacred_floor` (never touches user prompt!)
                const int32_t band_back = std::max<int32_t>(512, int32_t(24 * trig_p));
                const int32_t new_lo = std::max<int32_t>(sacred_floor, abs_pos - band_back);
                const int32_t new_hi = abs_pos + 1;
                if (shadow_hi <= shadow_lo) {
                    if (new_hi > new_lo) { shadow_lo = new_lo; shadow_hi = new_hi; }
                } else {
                    const int32_t step_back = (triggers >= 2) ? 768 : 512;
                    const int32_t stepped_lo = std::max<int32_t>(sacred_floor, shadow_lo - step_back);
                    const int32_t cand_lo = std::min(stepped_lo, new_lo);
                    const int32_t cand_hi = std::max(shadow_hi, new_hi);
                    if (cand_hi > cand_lo) { shadow_lo = cand_lo; shadow_hi = cand_hi; }
                }

                // 2b) Contour 2: Schedule 1-tick upper Gated DeltaNet cooling + 4-tick geodesic repulsion
                pending_gdn_cool = (gdn_cool_alpha < 0.999f);
                burst_rem = burst_len;
                cooldown = cooldown_len;
                sustain_cnt = 0;
                std::fill(echo_ema.begin(), echo_ema.end(), 0.0f);
                std::fill(tok_match_run.begin(), tok_match_run.end(), 0);
                fired_now = true;
            }
        }

        std::memcpy(ring.data() + size_t(ring_pos) * size_t(D), h, sizeof(float) * size_t(D));
        tok_ring[size_t(ring_pos)] = emitted_tok;
        ring_pos = (ring_pos + 1) % win;
        ++n_seen;

        if (burst_rem > 0) {
            float decay = float(burst_rem) / float(std::max(1, burst_len));
            cur_theta_rad = float((double(theta_deg) * double(decay)) * (3.14159265358979323846 / 180.0));
            --burst_rem;
        } else {
            cur_theta_rad = 0.0f;
        }
        return fired_now;
    }

    // Exact norm-preserving geodesic orthogonal repulsion on S^{D-1} (`||h'|| === ||h||`, clamped at equator pi/2)
    void apply_geodesic_repel_inplace(float *h_row, int D) const {
        if (cur_theta_rad <= 1e-6f || D <= 0 || int(u_loop.size()) != D) return;
        const float *u = u_loop.data();
        const float sq_h = simd_dot_f32(h_row, h_row, D);
        const float h_norm = std::max(std::sqrt(sq_h), 1e-6f);
        const float a = simd_dot_f32(h_row, u, D);
        const float abs_cos = std::max(0.0f, std::min(1.0f, std::fabs(a) / h_norm));
        if (abs_cos < 1e-4f) return;

        // Compute `r_perp = ||h - a * u||`
        double sq_hp = 0.0;
        for (int i = 0; i < D; ++i) {
            double v = double(h_row[i]) - double(a) * double(u[i]);
            sq_hp += v * v;
        }
        const float r_perp = float(std::sqrt(sq_hp));
        if (r_perp < 1e-6f) return;

        const float phi = std::acos(abs_cos);
        const float phi_new = std::min(1.57079632679f, phi + cur_theta_rad);
        const float sgn = (a >= 0.0f) ? 1.0f : -1.0f;
        const float a_new = sgn * h_norm * std::cos(phi_new);
        const float p_scale = (h_norm * std::sin(phi_new)) / r_perp;
        const float u_coeff = a_new - p_scale * a;
        for (int i = 0; i < D; ++i) {
            h_row[i] = p_scale * h_row[i] + u_coeff * u[i];
        }
    }
};

class CuckooModel {
public:
    SphFile sph;
    SphFile mtp_sph; // optional external MTP pack
    QuantTables qt;
    ArchConfig arch;
    std::unique_ptr<ThreadPool> pool;

    TensorView embed_tokens;   // [V, D] token embedding table (also used as tied lm_head)
    TensorView final_proj;     // [D, D] f16 pre-fused final RMSNorm + output projection
    std::vector<LayerWeights> layers;
    MtpWeights mtp;

    // Runtime state (all recurrent DeltaNet states strictly FP32!)
    int32_t max_ctx = 8192;
    int32_t seq_len = 0;
    int32_t n_full = 0;
    int32_t n_dn = 0;
    int32_t fast_prefill_mode = 1; // 0=strict dense, 1=CAT(0) 1-Pole + tail_guard=64 (default), 2=+ProtoFold turbo
    std::vector<KVLayerQ8> kv_layers;
    std::vector<std::vector<float>> dn_S;     // [n_dn][dn_val_heads * dn_hd * dn_hd]
    std::vector<std::vector<float>> dn_conv;  // [n_dn][3 * dn_qkv_dim]
    KVLayerQ8 mtp_kv;

    // Precomputed RoPE cos/sin tables [max_ctx, rotary_dim/2]
    std::vector<float> rope_cos, rope_sin;
    // Pinned system prompt prefix snapshot
    StateSnapshot prefix_snap;
    bool has_prefix = false;
    ObserverWindow obs_win;

    // Reusable scratch buffers (zero heap allocation inside token decode loop!)
    std::vector<float> buf_h, buf_x, buf_qkv, buf_z, buf_ab, buf_conv_out, buf_att, buf_gate, buf_up, buf_fin, buf_logits;
    std::vector<float> buf_x_act, buf_dy_act, buf_xn_scratch, buf_sim_scratch;
    std::vector<float> last_hidden_f32; // [D] hidden state of token `seq_len - 1`
    std::vector<float> buf_h_saved;     // [M * D] post-L31 hidden states for MTP priming/verify

    // MTP scratch & exact DeltaNet rollback buffers
    std::vector<std::vector<float>> dn_S_snap;
    std::vector<std::vector<float>> dn_conv_snap;
    std::vector<DnReplayStep> dn_replay;
    std::vector<float> mtp_fc_in, mtp_u, mtp_x, mtp_qg, mtp_k, mtp_v, mtp_att, mtp_gate, mtp_up, mtp_fin, mtp_logits;
    std::vector<int32_t> mtp_draft_vocab;
    std::vector<int32_t> mtp_draft_vocab_fast;
    std::vector<uint8_t> in_draft_vocab;
    std::vector<uint8_t> in_draft_vocab_fast;
    std::vector<uint8_t> draft_seen_scratch;

    bool load(const std::string &sph_path, int n_threads, int max_context, std::string &err) {
        if (!sph.load(sph_path, err)) return false;
        arch = sph.arch;

        // Validate architecture invariants before any division, modulo, or buffer allocation
        if (arch.n_layers <= 0 || arch.n_layers > 256 ||
            arch.hidden_size <= 0 || (arch.hidden_size % 64) != 0 || arch.hidden_size > 32768 ||
            arch.intermediate_size <= 0 || (arch.intermediate_size % 64) != 0 ||
            arch.n_heads <= 0 || arch.n_kv_heads <= 0 || (arch.n_heads % arch.n_kv_heads) != 0 ||
            arch.head_dim < 64 || arch.head_dim > 512 || (arch.head_dim % 64) != 0 ||
            arch.rotary_dim < 2 || arch.rotary_dim > arch.head_dim || (arch.rotary_dim % 2) != 0 ||
            arch.full_attn_interval <= 0 ||
            arch.dn_key_heads <= 0 || arch.dn_val_heads <= 0 || (arch.dn_val_heads % arch.dn_key_heads) != 0 ||
            arch.dn_hd != 128 || arch.conv_k != 4 ||
            arch.vocab_size <= 0 || arch.vocab_size > 2000000 ||
            !std::isfinite(arch.rope_base) || arch.rope_base <= 0.0f ||
            !std::isfinite(arch.rms_eps) || arch.rms_eps <= 0.0f) {
            err = "Invalid or unsupported model architecture parameters in .sph header";
            return false;
        }

        qt.init(sph.lut16, sph.vq256, sph.has_vq256);
        max_ctx = std::max(32, std::min((max_context > 0) ? max_context : 8192, 262144));
        if (n_threads <= 0) {
            int hw = int(std::thread::hardware_concurrency());
            n_threads = std::max(1, std::min(hw, 8));
        }
        pool = std::make_unique<ThreadPool>(n_threads);

        auto req_mat = [&](const std::string &nm, int32_t exp_r, int32_t exp_c, TensorView &dst) -> bool {
            const TensorView *tv = sph.find(nm);
            if (!tv) { err = "Missing tensor in .sph: " + nm; return false; }
            if (tv->rows != exp_r || tv->cols != exp_c) {
                err = "Shape mismatch for tensor " + nm;
                return false;
            }
            dst = *tv;
            return true;
        };
        auto req_f32 = [&](const std::string &nm, uint64_t exp_elems, const float *&dst) -> bool {
            const TensorView *tv = sph.find(nm);
            if (!tv || tv->dtype != TensorDType::F32) { err = "Missing f32 tensor: " + nm; return false; }
            if (uint64_t(tv->rows) * uint64_t(tv->cols) < exp_elems || tv->nbytes < exp_elems * sizeof(float)) {
                err = "Truncated f32 tensor: " + nm;
                return false;
            }
            dst = reinterpret_cast<const float *>(tv->ptr);
            return true;
        };

        const int32_t D = arch.hidden_size;
        const int32_t F = arch.intermediate_size;
        const int32_t O_DIM = arch.n_heads * arch.head_dim;
        const int32_t KV_DIM = arch.n_kv_heads * arch.head_dim;
        const int32_t DN_QDIM = arch.dn_key_heads * arch.dn_hd;
        const int32_t DN_ODIM = arch.dn_val_heads * arch.dn_hd;
        const int32_t DN_QKV = 2 * DN_QDIM + DN_ODIM;

        if (!req_mat("embed_tokens", arch.vocab_size, D, embed_tokens)) return false;
        if (!req_mat("final_proj", D, D, final_proj)) return false;

        layers.resize(size_t(arch.n_layers));
        n_full = 0; n_dn = 0;
        for (int l = 0; l < arch.n_layers; ++l) {
            auto &L = layers[size_t(l)];
            std::string p = "L" + std::to_string(l) + ".";
            L.is_full = ((l + 1) % arch.full_attn_interval == 0);
            if (L.is_full) {
                ++n_full;
                if (!req_mat(p + "wq", 2 * O_DIM, D, L.wq) ||
                    !req_mat(p + "wk", KV_DIM, D, L.wk) ||
                    !req_mat(p + "wv", KV_DIM, D, L.wv) ||
                    !req_mat(p + "wo", D, O_DIM, L.wo)) return false;
                if (!req_f32(p + "q_norm", uint64_t(arch.head_dim), L.q_norm) ||
                    !req_f32(p + "k_norm", uint64_t(arch.head_dim), L.k_norm)) return false;
            } else {
                ++n_dn;
                if (!req_mat(p + "wqkv", DN_QKV, D, L.wqkv) ||
                    !req_mat(p + "wz", DN_ODIM, D, L.wz) ||
                    !req_mat(p + "wa", arch.dn_val_heads, D, L.wa) ||
                    !req_mat(p + "wb", arch.dn_val_heads, D, L.wb) ||
                    !req_mat(p + "wout", D, DN_ODIM, L.wout)) return false;
                if (!req_f32(p + "conv_w", uint64_t(DN_QKV) * 4ULL, L.conv_w) ||
                    !req_f32(p + "neg_exp_A", uint64_t(arch.dn_val_heads), L.neg_exp_A) ||
                    !req_f32(p + "dt_bias", uint64_t(arch.dn_val_heads), L.dt_bias) ||
                    !req_f32(p + "la_norm", uint64_t(arch.dn_hd), L.la_norm)) return false;
                const size_t qkv_ch = size_t(DN_QKV);
                L.conv_w_soa.resize(4 * qkv_ch);
                for (size_t ch = 0; ch < qkv_ch; ++ch) {
                    for (size_t tap = 0; tap < 4; ++tap) {
                        L.conv_w_soa[tap * qkv_ch + ch] = L.conv_w[ch * 4 + tap];
                    }
                }
            }
            if (!req_mat(p + "w_gate", F, D, L.w_gate) ||
                !req_mat(p + "w_up", F, D, L.w_up) ||
                !req_mat(p + "w_down", D, F, L.w_down)) return false;
        }

        // Load embedded MTP head if present in the same .sph
        if (arch.has_mtp && sph.find("mtp.fc") != nullptr) {
            if (!bind_mtp_from(sph, err)) return false;
        }

        allocate_runtime();
        return true;
    }

    bool load_mtp_file(const std::string &mtp_path, std::string &err) {
        if (!mtp_sph.load(mtp_path, err)) return false;
        if (!bind_mtp_from(mtp_sph, err)) return false;
        allocate_mtp_scratch();
        return true;
    }

    void reset_state() {
        seq_len = 0;
        for (auto &kv : kv_layers) kv.truncate(0);
        for (auto &s : dn_S) std::fill(s.begin(), s.end(), 0.0f);
        for (auto &c : dn_conv) std::fill(c.begin(), c.end(), 0.0f);
        if (mtp.present) mtp_kv.truncate(0);
        obs_win.reset(0, true);
    }

    void save_prefix_snapshot() {
        prefix_snap.seq_len = seq_len;
        prefix_snap.mtp_kv_len = mtp.present ? mtp_kv.len : 0;
        prefix_snap.dn_S = dn_S;
        prefix_snap.dn_conv = dn_conv;
        prefix_snap.last_h = last_hidden_f32;
        has_prefix = true;
    }

    void restore_prefix_snapshot() {
        if (!has_prefix) { reset_state(); return; }
        seq_len = prefix_snap.seq_len;
        for (auto &kv : kv_layers) kv.truncate(seq_len);
        dn_S = prefix_snap.dn_S;
        dn_conv = prefix_snap.dn_conv;
        last_hidden_f32 = prefix_snap.last_h;
        if (mtp.present) mtp_kv.truncate(prefix_snap.mtp_kv_len);
    }

    // Build two-tier adaptive draft vocabulary for CPU MTP:
    //   - `mtp_draft_vocab` (anchor step 0): `[0..base_n)` + prompt/session tokens + special tokens
    //   - `mtp_draft_vocab_fast` (continuation steps >= 1): `[0..fast_n)` + prompt/session tokens + special tokens
    void build_mtp_draft_vocab(const std::vector<int32_t> &extra_ids, int32_t base_n = 24576, int32_t fast_n = 12288) {
        const int V = arch.vocab_size;
        int32_t lim = std::min(base_n, V);
        int32_t flim = std::min(fast_n, lim);
        in_draft_vocab.assign(size_t(V), 0);
        in_draft_vocab_fast.assign(size_t(V), 0);
        if (int(draft_seen_scratch.size()) < V) draft_seen_scratch.assign(size_t(V), 0);

        mtp_draft_vocab.clear();
        mtp_draft_vocab.reserve(size_t(lim + 1024));
        mtp_draft_vocab_fast.clear();
        mtp_draft_vocab_fast.reserve(size_t(flim + 1024));

        for (int32_t i = 0; i < lim; ++i) {
            mtp_draft_vocab.push_back(i);
            in_draft_vocab[size_t(i)] = 1;
            if (i < flim) {
                mtp_draft_vocab_fast.push_back(i);
                in_draft_vocab_fast[size_t(i)] = 1;
            }
        }
        std::vector<int32_t> extras;
        extras.reserve(extra_ids.size() + 64);
        for (int32_t id : extra_ids) {
            if (id >= flim && id < V) extras.push_back(id);
        }
        // Always include Qwen3.5 special control tokens (<|endoftext|>, <|im_end|>, <think>, </think>, etc.)
        for (int32_t sp = 248044; sp <= 248075 && sp < V; ++sp) {
            if (sp >= flim) extras.push_back(sp);
        }
        std::sort(extras.begin(), extras.end());
        extras.erase(std::unique(extras.begin(), extras.end()), extras.end());
        for (int32_t id : extras) {
            if (!in_draft_vocab[size_t(id)]) {
                in_draft_vocab[size_t(id)] = 1;
                mtp_draft_vocab.push_back(id);
            }
            if (!in_draft_vocab_fast[size_t(id)]) {
                in_draft_vocab_fast[size_t(id)] = 1;
                mtp_draft_vocab_fast.push_back(id);
            }
        }
        if (mtp_logits.size() < mtp_draft_vocab.size()) mtp_logits.resize(mtp_draft_vocab.size());
    }

    // Dynamically register newly emitted tokens into active MTP draft vocabularies in O(1)
    inline void register_mtp_draft_token(int32_t tid) {
        const int V = arch.vocab_size;
        if (tid < 0 || tid >= V || in_draft_vocab.empty()) return;
        if (!in_draft_vocab[size_t(tid)]) {
            in_draft_vocab[size_t(tid)] = 1;
            mtp_draft_vocab.push_back(tid);
            if (mtp_logits.size() < mtp_draft_vocab.size()) mtp_logits.resize(mtp_draft_vocab.size());
        }
        if (!in_draft_vocab_fast[size_t(tid)]) {
            in_draft_vocab_fast[size_t(tid)] = 1;
            mtp_draft_vocab_fast.push_back(tid);
        }
    }

    // Ensure DeltaNet snapshot buffers are allocated (zero-cost once allocated; actual 64KB/head copy happens
    // in parallel inside forward_tokens(..., record_dn_replay=true) while each head S[vh] is hot in L1!)
    void snapshot_dn_for_spec() {
        if (dn_S_snap.size() != dn_S.size()) {
            dn_S_snap.resize(dn_S.size());
            dn_conv_snap.resize(dn_conv.size());
            for (size_t i = 0; i < dn_S.size(); ++i) {
                dn_S_snap[i].resize(dn_S[i].size());
                dn_conv_snap[i].resize(dn_conv[i].size());
            }
        }
    }

    // Restore exact FP32 DeltaNet + FullAttn KV state to `seq_pre + keep` tokens after MTP mismatch (`keep < M`)
    void rollback_spec_to(int32_t seq_pre, int keep) {
        seq_len = seq_pre + keep;
        for (auto &kv : kv_layers) kv.truncate(seq_len);

        const int DN_KH = arch.dn_key_heads;
        const int DN_VH = arch.dn_val_heads;
        const int DN_HD = arch.dn_hd;
        const int DN_GQA = DN_VH / DN_KH;
        const int DN_QDIM = DN_KH * DN_HD;
        const int DN_QKV = 2 * DN_QDIM + DN_VH * DN_HD;

        if (buf_conv_out.size() < size_t(std::max(1, keep)) * DN_QKV) {
            buf_conv_out.resize(size_t(std::max(1, keep)) * DN_QKV);
        }

        int di = 0;
        for (int l = 0; l < arch.n_layers; ++l) {
            const auto &L = layers[size_t(l)];
            if (L.is_full) continue;
            float *S_all = dn_S[size_t(di)].data();
            const float *S_snap = dn_S_snap[size_t(di)].data();
            float *C_all = dn_conv[size_t(di)].data();
            const float *C_snap = dn_conv_snap[size_t(di)].data();
            const auto &rep = dn_replay[size_t(di)];

            // ONE parallel_for over 16 disjoint GQA groups: restores conv + S[vh] & replays `keep` steps in L1!
            const size_t head_elems = size_t(DN_HD) * DN_HD;
            pool->parallel_for(DN_KH, [&](int kh0, int kh1, int) {
                for (int kh = kh0; kh < kh1; ++kh) {
                    const int q_off = kh * DN_HD;
                    const int k_off = DN_QDIM + kh * DN_HD;
                    const int v_off = 2 * DN_QDIM + kh * DN_GQA * DN_HD;
                    const int v_len = DN_GQA * DN_HD;
                    auto restore_c = [&](int off, int len) {
                        for (int tap = 0; tap < 3; ++tap) {
                            std::memcpy(C_all + size_t(tap) * DN_QKV + off, C_snap + size_t(tap) * DN_QKV + off, sizeof(float) * size_t(len));
                        }
                    };
                    restore_c(q_off, DN_HD);
                    restore_c(k_off, DN_HD);
                    restore_c(v_off, v_len);

                    float *c0 = C_all, *c1 = C_all + DN_QKV, *c2 = C_all + 2 * DN_QKV;
                    const float *w0 = L.conv_w_soa.data();
                    const float *w1 = w0 + DN_QKV, *w2 = w0 + 2 * DN_QKV, *w3 = w0 + 3 * DN_QKV;
                    for (int m = 0; m < keep; ++m) {
                        const float *qkv_m = rep.qkv.data() + size_t(m) * DN_QKV;
                        float *conv_m = buf_conv_out.data() + size_t(m) * DN_QKV;
                        simd_conv1d_4tap_planar_slice(c0, c1, c2, qkv_m, w0, w1, w2, w3, conv_m, q_off, DN_HD, false);
                        simd_conv1d_4tap_planar_slice(c0, c1, c2, qkv_m, w0, w1, w2, w3, conv_m, k_off, DN_HD, true);
                        l2_norm_inplace(conv_m + k_off, DN_HD, arch.rms_eps, 1.0f);
                        simd_conv1d_4tap_planar_slice(c0, c1, c2, qkv_m, w0, w1, w2, w3, conv_m, v_off, v_len, true);
                    }
                    const float *kh_ptrs[8];
                    const float *vh_ptrs[8];
                    float g_arr[8], beta_arr[8];
                    const int max_rep = (DN_VH > 0) ? int(rep.a.size() / size_t(DN_VH)) : 0;
                    const int safe_keep = std::max(0, std::min(keep, max_rep));
                    for (int g = 0; g < DN_GQA; ++g) {
                        int vh = kh * DN_GQA + g;
                        float *Sh = S_all + size_t(vh) * head_elems;
                        std::memcpy(Sh, S_snap + size_t(vh) * head_elems, sizeof(float) * head_elems);
                        for (int m0 = 0; m0 < safe_keep; m0 += 8) {
                            int mb = std::min(8, safe_keep - m0);
                            for (int k = 0; k < mb; ++k) {
                                int m = m0 + k;
                                const float *conv_m = buf_conv_out.data() + size_t(m) * DN_QKV;
                                kh_ptrs[k] = conv_m + k_off;
                                vh_ptrs[k] = conv_m + 2 * DN_QDIM + vh * DN_HD;
                                float a_v = rep.a[size_t(m) * DN_VH + vh];
                                float b_v = rep.b[size_t(m) * DN_VH + vh];
                                float sp_in = a_v + L.dt_bias[vh];
                                float sp = (sp_in > 20.0f) ? sp_in : std::log1p(std::exp(sp_in));
                                g_arr[k] = std::exp(L.neg_exp_A[vh] * sp);
                                beta_arr[k] = 1.0f / (1.0f + std::exp(-b_v));
                            }
                            deltanet_step_colmajor_multi_simd(Sh, nullptr, kh_ptrs, vh_ptrs, g_arr, beta_arr, mb, nullptr);
                        }
                    }
                }
            });
            ++di;
        }
    }

    // Build strict 1-NN Sphere Prototype Folding plan (Seam-Locked `token_ids[i] == token_ids[j]`):
    //   - Sharp 1-NN pole on S^{D-1} (never averaging!).
    //   - When `tok_ids != nullptr`, enforces lexical seam identity `tok_ids[i] == tok_ids[j]` AND `i - j >= 4`
    //     (protects all multi-digit numbers like '847291' / '100000' inside the 4-tap conv1d stencil AND speeds up
    //     plan construction ~50x by evaluating dot products ONLY on matching lexical seams!).
    //   - Rounds active count up to multiple of 32 for 100% full SIMD micro-tiles (`m0 += 32`).
    void build_tnr_proto_plan(
        const float *X,
        const int32_t *tok_ids,
        int M,
        int dim,
        float keep_frac,
        float min_cos_fold,
        int sink_keep,
        int tail_keep,
        TnrProtoPlan &out
    ) {
        out.act_idx.clear();
        out.skip_idx.clear();
        out.best_act.clear();
        if (M < 64 || keep_frac >= 0.99f) {
            out.act_idx.resize(size_t(M));
            std::iota(out.act_idx.begin(), out.act_idx.end(), 0);
            return;
        }
        if (buf_xn_scratch.size() < size_t(M) * size_t(dim)) buf_xn_scratch.resize(size_t(M) * size_t(dim));
        if (buf_sim_scratch.size() < size_t(M) * size_t(M)) buf_sim_scratch.resize(size_t(M) * size_t(M));
        float *xn = buf_xn_scratch.data();
        float *S  = buf_sim_scratch.data();

        pool->parallel_for(M, [&](int m0, int m1, int) {
            for (int m = m0; m < m1; ++m) {
                simd_l2_normalize_copy(X + size_t(m) * dim, xn + size_t(m) * dim, dim);
            }
        });

        std::vector<float> prev_max(size_t(M), -2.0f);
        // Parallel lower-triangular seam-locked cosine matrix: evaluates dot product ONLY when `tok_ids[i] == tok_ids[j]`!
        pool->parallel_for(M, [&](int i0, int i1, int) {
            for (int i = i0; i < i1; ++i) {
                const float *xi = xn + size_t(i) * dim;
                float *Si = S + size_t(i) * M;
                float mx = -2.0f;
                const int j_lim = tok_ids ? (i - 3) : i; // >=4 step gap outside 4-tap conv1d stencil
                for (int j = 0; j < i; ++j) {
                    if (tok_ids && (j >= j_lim || tok_ids[j] != tok_ids[i])) {
                        Si[j] = -2.0f;
                        continue;
                    }
                    float c = simd_dot_f32(xi, xn + size_t(j) * dim, dim);
                    Si[j] = c;
                    if (c > mx) mx = c;
                }
                prev_max[size_t(i)] = mx;
            }
        });

        if (sink_keep > 0) {
            for (int i = 0; i < std::min(sink_keep, M); ++i) prev_max[size_t(i)] = -3.0f;
        }
        if (tail_keep > 0) {
            for (int i = std::max(0, M - tail_keep); i < M; ++i) prev_max[size_t(i)] = -3.0f;
        }

        std::vector<int32_t> order(static_cast<size_t>(M));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return prev_max[size_t(a)] < prev_max[size_t(b)];
        });

        int k_keep = std::max(32, std::min(M, int(std::lround(keep_frac * float(M)))));
        while (k_keep < M && prev_max[size_t(order[size_t(k_keep)])] <= min_cos_fold) {
            ++k_keep;
        }
        // Round up to multiple of 32 for full SIMD micro-tiles (avoid trailing scalar work!)
        if (k_keep < M) {
            k_keep = std::min(M, ((k_keep + 31) / 32) * 32);
        }
        if (k_keep >= M - 8) {
            out.act_idx.resize(size_t(M));
            std::iota(out.act_idx.begin(), out.act_idx.end(), 0);
            return;
        }

        out.act_idx.assign(order.begin(), order.begin() + k_keep);
        out.skip_idx.assign(order.begin() + k_keep, order.end());
        std::sort(out.act_idx.begin(), out.act_idx.end());
        std::sort(out.skip_idx.begin(), out.skip_idx.end());

        const int Ns = int(out.skip_idx.size());
        const int Na = int(out.act_idx.size());
        out.best_act.resize(size_t(Ns));
        pool->parallel_for(Ns, [&](int s0, int s1, int) {
            for (int si = s0; si < s1; ++si) {
                int s = out.skip_idx[size_t(si)];
                int best_ai = 0;
                float best_c = -2.0f;
                for (int ai = 0; ai < Na; ++ai) {
                    int a = out.act_idx[size_t(ai)];
                    float c = (s > a) ? S[size_t(s) * M + a] : S[size_t(a) * M + s];
                    if (c > best_c) { best_c = c; best_ai = ai; }
                }
                out.best_act[size_t(si)] = best_ai;
            }
        });
    }

    // Parallel head-major K-norm + RoPE + KV pack + CAT(0) 1-Pole finalization
    void append_kv_batch(
        KVLayerQ8 &kv, float *k_buf, const float *v_buf,
        const float *k_norm, int32_t base_pos, int M
    ) {
        if (M <= 0 || kv.len >= kv.cap) return;
        const int NKV = arch.n_kv_heads;
        const int HD  = arch.head_dim;
        const int M_eff = std::min<int>(M, kv.cap - kv.len);
        const int32_t old_len = kv.len;
        const int32_t new_len = old_len + M_eff;
        const int32_t old_blk = kv.blk_ready;
        const int32_t new_blk = std::min<int32_t>(new_len / KVLayerQ8::BLK_SIZE, kv.max_blks);

        auto process_head = [&](int kh) {
            for (int m = 0; m < M_eff; ++m) {
                float *kh_ptr = k_buf + size_t(m) * size_t(NKV * HD) + size_t(kh) * size_t(HD);
                const float *vh_ptr = v_buf + size_t(m) * size_t(NKV * HD) + size_t(kh) * size_t(HD);
                rms_norm_inplace(kh_ptr, k_norm, HD, arch.rms_eps);
                apply_rope_inplace(kh_ptr, base_pos + m);
                kv.append_head_at(kh, old_len + m, kh_ptr, vh_ptr);
            }
            for (int32_t blk = old_blk; blk < new_blk; ++blk) {
                kv.finalize_block_cat0_head(blk, kh);
            }
        };

        if (M_eff >= 4 && pool) {
            pool->parallel_for(NKV, [&](int kh0, int kh1, int) {
                for (int kh = kh0; kh < kh1; ++kh) process_head(kh);
            });
        } else {
            for (int kh = 0; kh < NKV; ++kh) process_head(kh);
        }
        kv.len = new_len;
        kv.blk_ready = new_blk;
    }

    // Forward a batch of M tokens (M=1 decode, M=2..5 MTP verify, M=1..256 amortized prefill).
    // `prefill_rem_after < 0`: decode / speculative verify mode (`!in_prefill`)
    // `prefill_rem_after >= 0`: prefill chunk with `prefill_rem_after` prompt tokens still following this chunk
    void forward_tokens(
        const int32_t *token_ids,
        int M,
        LogitsMode logits_mode = LogitsMode::LAST_ONLY,
        bool save_all_h = false,
        bool record_dn_replay = false,
        int32_t prefill_rem_after = -1
    ) {
        if (M <= 0 || !token_ids) return;
        const int D = arch.hidden_size;
        const int H = arch.n_heads;
        const int NKV = arch.n_kv_heads;
        const int HD = arch.head_dim;
        const int GQA = H / NKV;
        const int O_DIM = H * HD;
        const int DN_KH = arch.dn_key_heads;
        const int DN_VH = arch.dn_val_heads;
        const int DN_HD = arch.dn_hd;
        const int DN_GQA = DN_VH / DN_KH;
        const int DN_QDIM = DN_KH * DN_HD;
        const int DN_QKV = 2 * DN_QDIM + DN_VH * DN_HD;
        const int DN_ODIM = DN_VH * DN_HD;
        const float attn_scale = 1.0f / std::sqrt(float(HD));
        const float dn_q_scale = 1.0f / std::sqrt(float(DN_HD));

        ensure_batch_scratch(M, logits_mode == LogitsMode::ALL ? M : 1);

        // 1. Dequantize input token embeddings into hidden buffer [M, D]
        for (int m = 0; m < M; ++m) {
            dequant_row(embed_tokens, token_ids[m], buf_h.data() + size_t(m) * D, qt);
        }

        // 2. Stream through all layers (with M103 L_last, NoPE-192 Block-Anchor KV, and safe Z3_Quiet 1-NN ProtoFold)
        int fi = 0, di = 0;
        TnrProtoPlan mlp_plan;
        bool mlp_plan_valid = false;
        // Strict Z3_Quiet start (`75%` depth: L24 on 32L, L48 on 64L) to protect multi-digit numbers & DeltaNet recurrent state!
        const bool in_prefill   = (prefill_rem_after >= 0);
        const int proto_l_start = std::max(8, (arch.n_layers * 3) / 4);
        const int sgne_guard_l  = arch.n_layers - 1;
        const int sink_keep_cnt = std::max(0, std::min(M, 16 - seq_len)); // Global attention sink [0..15]
        const int tail_keep_cnt = in_prefill ? std::max(0, std::min(M, 64 - prefill_rem_after)) : M;

        // Two-Contour Observer Window runtime hooks (active strictly outside prefill; 0.0000 KLD delta when inactive!)
        const int32_t sh_lo = (!in_prefill && obs_win.enabled) ? obs_win.shadow_lo : 0;
        const int32_t sh_hi = (!in_prefill && obs_win.enabled) ? obs_win.shadow_hi : 0;
        const bool has_shadow = (sh_hi > sh_lo);
        const bool repel_now = (!in_prefill && obs_win.enabled && obs_win.cur_theta_rad > 1e-6f);
        const int repel_min_l = arch.n_layers - 3 * arch.full_attn_interval; // L23, L27, L31 on 32-layer 4B
        if (!in_prefill && obs_win.enabled && obs_win.pending_gdn_cool) {
            const float alpha = obs_win.gdn_cool_alpha;
            const int di_start = n_dn / 2; // Upper half of Gated DeltaNet layers (L16..L30): clear echo, preserve ADC!
            for (int d_idx = di_start; d_idx < n_dn; ++d_idx) {
                auto &sv = dn_S[size_t(d_idx)];
                const int n_el = int(sv.size());
                float *sp = sv.data();
                pool->parallel_for(n_el, [&](int i0, int i1, int) {
                    for (int i = i0; i < i1; ++i) sp[i] *= alpha;
                });
                auto &cv = dn_conv[size_t(d_idx)];
                std::fill(cv.begin(), cv.end(), 0.0f);
            }
            obs_win.pending_gdn_cool = false;
        }

        for (int l = 0; l < arch.n_layers; ++l) {
            const auto &L = layers[size_t(l)];
            for (int m = 0; m < M; ++m) {
                rms_norm_unit(buf_h.data() + size_t(m) * D, buf_x.data() + size_t(m) * D, D, arch.rms_eps);
            }

            // M103 Exact Dominator Pruning on Final Layer (0.000% loss, bit-exact!):
            // When `!save_all_h` and `logits_mode != ALL` and `M > 1`, tokens 0..M-2 only feed KV cache!
            const bool m103_final_layer = (
                l == arch.n_layers - 1 && L.is_full && !save_all_h &&
                logits_mode != LogitsMode::ALL && M > 1
            );
            if (m103_final_layer) {
                float *qg_buf = buf_qkv.data();
                float *k_buf  = qg_buf + size_t(M) * (2 * O_DIM);
                float *v_buf  = k_buf  + size_t(M) * (NKV * HD);
                Q4ProjTarget kv_t[2] = { {&L.wk, k_buf}, {&L.wv, v_buf} };
                linear_multi_q4_forward(kv_t, 2, buf_x.data(), M, qt, *pool);

                auto &kv = kv_layers[size_t(fi)];
                const int32_t base_pos = seq_len;
                append_kv_batch(kv, k_buf, v_buf, L.k_norm, base_pos, M);

                if (logits_mode == LogitsMode::LAST_ONLY || prefill_rem_after <= 0) {
                    // Compute Q, exact FullAttn, O, and MLP strictly for the final token `m = M - 1`
                    // (guarantees `last_hidden_f32` is always true post-L_last even when `logits_mode == NONE` at end of prefill!)
                    const int m_last = M - 1;
                    const int pos = base_pos + m_last;
                    const int T_cur = std::min(kv.len, pos + 1);
                    linear_forward(L.wq, buf_x.data() + size_t(m_last) * D, qg_buf, 1, qt, *pool);
                    if (GQA == 4 && HD == 256) {
                        pool->parallel_for(NKV, [&](int kh0, int kh1, int) {
                            alignas(64) float qh_f32[4][256];
                            alignas(64) ActQ8LinBlock64 qh_q8[4][4];
                            thread_local std::vector<float> sc4;
                            if (sc4.size() < size_t(4) * size_t(T_cur)) sc4.resize(size_t(4) * size_t(T_cur));
                            for (int kvh = kh0; kvh < kh1; ++kvh) {
                                for (int g = 0; g < 4; ++g) {
                                    int h = kvh * 4 + g;
                                    rms_norm_vec(qg_buf + h * 512, L.q_norm, qh_f32[g], 256, arch.rms_eps);
                                    apply_rope_inplace(qh_f32[g], pos);
                                    KVLayerQ8::quantize_query_tail_q8(qh_f32[g], 256, qh_q8[g]);
                                }
                                float max_s[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
                                for (int t = 0; t < T_cur; ++t) {
                                    float s[4];
                                    kv.dot_k_4heads(t, kvh, qh_f32, qh_q8, attn_scale, s);
                                    if (has_shadow && t >= sh_lo && t < sh_hi) {
                                        for (int g = 0; g < 4; ++g) s[g] -= 16.0f;
                                    }
                                    float *st = sc4.data() + size_t(t) * 4;
                                    for (int g = 0; g < 4; ++g) { st[g] = s[g]; if (s[g] > max_s[g]) max_s[g] = s[g]; }
                                }
                                alignas(16) float sum_e[4] = {};
                                for (int t = 0; t < T_cur; ++t) simd_exp4_sub_accum(sc4.data() + size_t(t) * 4, max_s, sum_e);
                                float inv_s[4] = {
                                    (sum_e[0] > 0.0f) ? (1.0f / sum_e[0]) : 0.0f,
                                    (sum_e[1] > 0.0f) ? (1.0f / sum_e[1]) : 0.0f,
                                    (sum_e[2] > 0.0f) ? (1.0f / sum_e[2]) : 0.0f,
                                    (sum_e[3] > 0.0f) ? (1.0f / sum_e[3]) : 0.0f
                                };
                                float *oh0 = buf_att.data() + (kvh * 4 + 0) * 256;
                                float *oh1 = buf_att.data() + (kvh * 4 + 1) * 256;
                                float *oh2 = buf_att.data() + (kvh * 4 + 2) * 256;
                                float *oh3 = buf_att.data() + (kvh * 4 + 3) * 256;
                                std::memset(oh0, 0, sizeof(float) * 4 * 256);
                                for (int t = 0; t < T_cur; ++t) {
                                    const float *st = sc4.data() + size_t(t) * 4;
                                    float probs[4] = { st[0] * inv_s[0], st[1] * inv_s[1], st[2] * inv_s[2], st[3] * inv_s[3] };
                                    kv.add_v_4heads(t, kvh, probs, oh0, oh1, oh2, oh3);
                                }
                                float *ohs[4] = { oh0, oh1, oh2, oh3 };
                                for (int g = 0; g < 4; ++g) simd_mul_sigmoid_inplace(ohs[g], qg_buf + (kvh * 4 + g) * 512 + 256, 256);
                            }
                        });
                    } else {
                        pool->parallel_for(H, [&](int h0, int h1, int) {
                            alignas(64) float qh[512];
                            ActQ8LinBlock64 qh_q8[8];
                            thread_local std::vector<float> sc;
                            if (int(sc.size()) < T_cur) sc.resize(size_t(T_cur));
                            for (int h = h0; h < h1; ++h) {
                                const float *q_raw = qg_buf + h * (2 * HD);
                                rms_norm_vec(q_raw, L.q_norm, qh, HD, arch.rms_eps);
                                apply_rope_inplace(qh, pos);
                                KVLayerQ8::quantize_query_tail_q8(qh, HD, qh_q8);
                                int kvh = h / GQA;
                                float max_s = -1e30f;
                                for (int t = 0; t < T_cur; ++t) {
                                    float s = kv.dot_k_1head(t, kvh, qh, qh_q8, attn_scale);
                                    if (has_shadow && t >= sh_lo && t < sh_hi) s -= 16.0f;
                                    sc[size_t(t)] = s;
                                    if (s > max_s) max_s = s;
                                }
                                float sum_e = 0.0f;
                                for (int t = 0; t < T_cur; ++t) { float e = fast_exp_scalar_f32(sc[size_t(t)] - max_s); sc[size_t(t)] = e; sum_e += e; }
                                float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                                float *oh = buf_att.data() + h * HD;
                                std::memset(oh, 0, sizeof(float) * HD);
                                for (int t = 0; t < T_cur; ++t) kv.add_v(t, kvh, sc[size_t(t)] * inv_s, oh);
                                simd_mul_sigmoid_inplace(oh, q_raw + HD, HD);
                            }
                        });
                    }
                    float *h_last = buf_h.data() + size_t(m_last) * D;
                    linear_forward(L.wo, buf_att.data(), h_last, 1, qt, *pool, /*accumulate=*/true);
                    rms_norm_unit(h_last, buf_x.data(), D, arch.rms_eps);
                    linear_swiglu_forward(L.w_gate, L.w_up, buf_x.data(), buf_gate.data(), buf_up.data(), 1, qt, *pool, arch.w_down_fwht64);
                    linear_forward(L.w_down, buf_gate.data(), h_last, 1, qt, *pool, /*accumulate=*/true);
                    if (repel_now && l >= repel_min_l) {
                        obs_win.apply_geodesic_repel_inplace(h_last, D);
                    }
                }
                ++fi;
                continue;
            }

            if (L.is_full) {
                float *qg_buf = buf_qkv.data();                      // [M, 2*O_DIM]
                float *k_buf  = qg_buf + size_t(M) * (2 * O_DIM);    // [M, NKV*HD]
                float *v_buf  = k_buf  + size_t(M) * (NKV * HD);     // [M, NKV*HD]
                Q4ProjTarget qkv_t[3] = { {&L.wq, qg_buf}, {&L.wk, k_buf}, {&L.wv, v_buf} };
                linear_multi_q4_forward(qkv_t, 3, buf_x.data(), M, qt, *pool);

                auto &kv = kv_layers[size_t(fi)];
                const int32_t base_pos = seq_len;
                append_kv_batch(kv, k_buf, v_buf, L.k_norm, base_pos, M);

                // ONE parallel_for across all (m, kvh) groups: shares each cached K/V across all 4 GQA heads!
                // With CAT(0) 1-Pole Q8 + q_pool4 prefill chunk pooling + Modular Tail-Window Guard (tail_guard=64)!
                if (GQA == 4 && HD == 256) {
                    const int loc_blks_pre = 4;  // 256..512 local causal window in prefill
                    const int loc_blks_dec = 5;  // 320..384 local window in decode
                    const int top_b_cat0   = 16; // 1024 far tokens (exact match to Cuckoo v2 8K-256K NIAH!)
                    const int chunk_loc_start_blk = std::max(1, (base_pos / KVLayerQ8::BLK_SIZE) - loc_blks_pre);
                    const int chunk_far_end_blk   = std::min(chunk_loc_start_blk, kv.blk_ready);
                    const bool use_qpool4 = (
                        fast_prefill_mode >= 1 && in_prefill && M >= 8 &&
                        (chunk_far_end_blk > 1 + top_b_cat0)
                    );
                    std::vector<std::vector<int32_t>> chunk_sel_blks;
                    if (use_qpool4) {
                        chunk_sel_blks.resize(size_t(NKV));
                        pool->parallel_for(NKV, [&](int kh0, int kh1, int) {
                            alignas(64) float q_tmp[256];
                            alignas(64) float q_pool_f[4][4][256];
                            alignas(64) ActQ8LinBlock64 qp_q8[4][4][4];
                            thread_local std::vector<float> head_sc;
                            thread_local std::vector<std::pair<float, int32_t>> blk_sc;
                            const int rem = M - 1;
                            for (int kvh = kh0; kvh < kh1; ++kvh) {
                                // Pool M queries into 4 representative queries (3 segment averages + exact last token M-1)
                                for (int s_q = 0; s_q < 4; ++s_q) {
                                    int t0, t1;
                                    if (s_q == 3) {
                                        t0 = M - 1; t1 = M;
                                    } else {
                                        t0 = (s_q * rem) / 3;
                                        t1 = std::max(t0 + 1, ((s_q + 1) * rem) / 3);
                                    }
                                    const float inv_n = 1.0f / float(t1 - t0);
                                    for (int g = 0; g < 4; ++g) {
                                        std::memset(q_pool_f[s_q][g], 0, sizeof(float) * 256);
                                        const int h = kvh * 4 + g;
                                        for (int m_i = t0; m_i < t1; ++m_i) {
                                            const float *q_raw = qg_buf + size_t(m_i) * (2 * O_DIM) + h * 512;
                                            rms_norm_vec(q_raw, L.q_norm, q_tmp, 256, arch.rms_eps);
                                            simd_vec_add_inplace(q_pool_f[s_q][g] + 64, q_tmp + 64, 192);
                                        }
                                        if (t1 - t0 > 1) {
                                            for (int d = 64; d < 256; ++d) q_pool_f[s_q][g][d] *= inv_n;
                                        }
                                        KVLayerQ8::quantize_query_tail_q8(q_pool_f[s_q][g], 256, qp_q8[s_q][g]);
                                    }
                                }
                                kv.select_cat0_blocks_4heads(
                                    kvh, qp_q8, 4, chunk_far_end_blk, top_b_cat0, attn_scale,
                                    head_sc, blk_sc, chunk_sel_blks[size_t(kvh)]
                                );
                            }
                        });
                    }

                    pool->parallel_for(M * NKV, [&](int idx0, int idx1, int) {
                        alignas(64) float qh_f32[4][256];
                        alignas(64) ActQ8LinBlock64 qh_q8[4][4];
                        thread_local std::vector<float> sc4;
                        thread_local std::vector<float> head_sc;
                        thread_local std::vector<std::pair<float, int32_t>> blk_sc;
                        thread_local std::vector<int32_t> sel_blks;
                        thread_local std::vector<std::pair<int32_t, int32_t>> tok_ranges;
                        for (int idx = idx0; idx < idx1; ++idx) {
                            int m = idx / NKV;
                            int kvh = idx % NKV;
                            int pos = base_pos + m;
                            const int T_cur = std::min(kv.len, pos + 1);
                            if (T_cur <= 0) continue;
                            const float *qgm = qg_buf + size_t(m) * (2 * O_DIM);
                            float *att_m = buf_att.data() + size_t(m) * O_DIM;

                            for (int g = 0; g < 4; ++g) {
                                int h = kvh * 4 + g;
                                const float *q_raw = qgm + h * (2 * 256);
                                rms_norm_vec(q_raw, L.q_norm, qh_f32[g], 256, arch.rms_eps);
                                apply_rope_inplace(qh_f32[g], pos);
                                KVLayerQ8::quantize_query_tail_q8(qh_f32[g], 256, qh_q8[g]);
                            }

                            const bool is_exact_tail = in_prefill && ((M - 1 - m) + prefill_rem_after < 64);
                            bool run_ba = false;
                            if (use_qpool4 && !is_exact_tail) {
                                KVLayerQ8::build_merged_ranges(chunk_sel_blks[size_t(kvh)], chunk_loc_start_blk, T_cur, tok_ranges);
                                run_ba = true;
                            } else if (fast_prefill_mode >= 1 && !is_exact_tail) {
                                const int cur_blk = (T_cur - 1) / KVLayerQ8::BLK_SIZE;
                                const int loc_start_blk = std::max(1, cur_blk - (in_prefill ? loc_blks_pre : loc_blks_dec));
                                const int far_end_blk   = std::min(loc_start_blk, kv.blk_ready);
                                if (far_end_blk > 1 + top_b_cat0) {
                                    kv.select_cat0_blocks_4heads(
                                        kvh, &qh_q8, 1, far_end_blk, top_b_cat0, attn_scale,
                                        head_sc, blk_sc, sel_blks
                                    );
                                    KVLayerQ8::build_merged_ranges(sel_blks, loc_start_blk, T_cur, tok_ranges);
                                    run_ba = true;
                                }
                            }

                            if (run_ba) {
                                int n_sel = 0;
                                for (const auto &rg : tok_ranges) n_sel += (rg.second - rg.first);
                                if (sc4.size() < size_t(4) * size_t(n_sel)) sc4.resize(size_t(4) * size_t(n_sel));

                                float max_s[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
                                int out_i = 0;
                                for (const auto &rg : tok_ranges) {
                                    for (int t = rg.first; t < rg.second; ++t) {
                                        float s[4];
                                        kv.dot_k_4heads(t, kvh, qh_f32, qh_q8, attn_scale, s);
                                        if (has_shadow && t >= sh_lo && t < sh_hi) {
                                            for (int g = 0; g < 4; ++g) s[g] -= 16.0f;
                                        }
                                        float *st = sc4.data() + size_t(out_i++) * 4;
                                        for (int g = 0; g < 4; ++g) {
                                            st[g] = s[g];
                                            if (s[g] > max_s[g]) max_s[g] = s[g];
                                        }
                                    }
                                }
                                alignas(16) float sum_e[4] = {};
                                for (int i = 0; i < n_sel; ++i) simd_exp4_sub_accum(sc4.data() + size_t(i) * 4, max_s, sum_e);
                                float inv_s[4] = {
                                    (sum_e[0] > 0.0f) ? (1.0f / sum_e[0]) : 0.0f,
                                    (sum_e[1] > 0.0f) ? (1.0f / sum_e[1]) : 0.0f,
                                    (sum_e[2] > 0.0f) ? (1.0f / sum_e[2]) : 0.0f,
                                    (sum_e[3] > 0.0f) ? (1.0f / sum_e[3]) : 0.0f
                                };
                                float *oh0 = att_m + (kvh * 4 + 0) * 256;
                                float *oh1 = att_m + (kvh * 4 + 1) * 256;
                                float *oh2 = att_m + (kvh * 4 + 2) * 256;
                                float *oh3 = att_m + (kvh * 4 + 3) * 256;
                                std::memset(oh0, 0, sizeof(float) * 4 * 256);
                                out_i = 0;
                                for (const auto &rg : tok_ranges) {
                                    for (int t = rg.first; t < rg.second; ++t) {
                                        const float *st = sc4.data() + size_t(out_i++) * 4;
                                        float probs[4] = { st[0] * inv_s[0], st[1] * inv_s[1], st[2] * inv_s[2], st[3] * inv_s[3] };
                                        kv.add_v_4heads(t, kvh, probs, oh0, oh1, oh2, oh3);
                                    }
                                }
                                float *ohs[4] = { oh0, oh1, oh2, oh3 };
                                for (int g = 0; g < 4; ++g) {
                                    const float *g_raw = qgm + (kvh * 4 + g) * 512 + 256;
                                    simd_mul_sigmoid_inplace(ohs[g], g_raw, 256);
                                }
                                continue;
                            }

                            if (sc4.size() < size_t(4) * size_t(T_cur)) sc4.resize(size_t(4) * size_t(T_cur));
                            float max_s[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
                            for (int t = 0; t < T_cur; ++t) {
                                float s[4];
                                kv.dot_k_4heads(t, kvh, qh_f32, qh_q8, attn_scale, s);
                                if (has_shadow && t >= sh_lo && t < sh_hi) {
                                    for (int g = 0; g < 4; ++g) s[g] -= 16.0f;
                                }
                                float *st = sc4.data() + size_t(t) * 4;
                                for (int g = 0; g < 4; ++g) {
                                    st[g] = s[g];
                                    if (s[g] > max_s[g]) max_s[g] = s[g];
                                }
                            }
                            alignas(16) float sum_e[4] = {};
                            for (int t = 0; t < T_cur; ++t) {
                                simd_exp4_sub_accum(sc4.data() + size_t(t) * 4, max_s, sum_e);
                            }
                            float inv_s[4] = {
                                (sum_e[0] > 0.0f) ? (1.0f / sum_e[0]) : 0.0f,
                                (sum_e[1] > 0.0f) ? (1.0f / sum_e[1]) : 0.0f,
                                (sum_e[2] > 0.0f) ? (1.0f / sum_e[2]) : 0.0f,
                                (sum_e[3] > 0.0f) ? (1.0f / sum_e[3]) : 0.0f
                            };
                            float *oh0 = att_m + (kvh * 4 + 0) * 256;
                            float *oh1 = att_m + (kvh * 4 + 1) * 256;
                            float *oh2 = att_m + (kvh * 4 + 2) * 256;
                            float *oh3 = att_m + (kvh * 4 + 3) * 256;
                            std::memset(oh0, 0, sizeof(float) * 4 * 256);
                            for (int t = 0; t < T_cur; ++t) {
                                const float *st = sc4.data() + size_t(t) * 4;
                                float probs[4] = { st[0] * inv_s[0], st[1] * inv_s[1], st[2] * inv_s[2], st[3] * inv_s[3] };
                                kv.add_v_4heads(t, kvh, probs, oh0, oh1, oh2, oh3);
                            }
                            float *ohs[4] = { oh0, oh1, oh2, oh3 };
                            for (int g = 0; g < 4; ++g) {
                                const float *g_raw = qgm + (kvh * 4 + g) * 512 + 256;
                                simd_mul_sigmoid_inplace(ohs[g], g_raw, 256);
                            }
                        }
                    });
                } else {
                    pool->parallel_for(M * NKV, [&](int idx0, int idx1, int) {
                        thread_local std::vector<float> qh_grp;
                        thread_local std::vector<ActQ8LinBlock64> qh_q8_grp;
                        thread_local std::vector<float> sc;
                        thread_local std::vector<float> head_sc;
                        thread_local std::vector<std::pair<float, int32_t>> blk_sc;
                        thread_local std::vector<int32_t> sel_blks;
                        thread_local std::vector<std::pair<int32_t, int32_t>> tok_ranges;
                        qh_grp.resize(size_t(GQA) * size_t(HD));
                        qh_q8_grp.resize(size_t(GQA) * 8);

                        for (int idx = idx0; idx < idx1; ++idx) {
                            int m = idx / NKV, kvh = idx % NKV;
                            int pos = base_pos + m;
                            const int T_cur = std::min(kv.len, pos + 1);
                            if (T_cur <= 0) continue;
                            const float *qgm = qg_buf + size_t(m) * (2 * O_DIM);
                            for (int g = 0; g < GQA; ++g) {
                                int h = kvh * GQA + g;
                                float *qh = qh_grp.data() + size_t(g) * size_t(HD);
                                rms_norm_vec(qgm + h * (2 * HD), L.q_norm, qh, HD, arch.rms_eps);
                                apply_rope_inplace(qh, pos);
                                KVLayerQ8::quantize_query_tail_q8(qh, HD, qh_q8_grp.data() + size_t(g) * 8);
                            }

                            const bool is_exact_tail = in_prefill && ((M - 1 - m) + prefill_rem_after < 64);
                            const int loc_blks = in_prefill ? 4 : 5;
                            const int top_b    = 16;
                            const int cur_blk = (T_cur - 1) / KVLayerQ8::BLK_SIZE;
                            const int loc_start_blk = std::max(1, cur_blk - loc_blks);
                            const int far_end_blk   = std::min(loc_start_blk, kv.blk_ready);
                            const bool run_ba = (fast_prefill_mode >= 1 && !is_exact_tail && far_end_blk > 1 + top_b);

                            if (run_ba) {
                                kv.select_cat0_ranges_generic(
                                    kvh, qh_q8_grp.data(), GQA, T_cur, loc_start_blk, far_end_blk, top_b, attn_scale,
                                    head_sc, blk_sc, sel_blks, tok_ranges
                                );
                            } else {
                                tok_ranges.assign(1, {0, T_cur});
                            }
                            int n_sel = 0;
                            for (const auto &rg : tok_ranges) n_sel += (rg.second - rg.first);
                            if (int(sc.size()) < n_sel) sc.resize(size_t(n_sel));

                            for (int g = 0; g < GQA; ++g) {
                                int h = kvh * GQA + g;
                                const float *qh = qh_grp.data() + size_t(g) * size_t(HD);
                                const ActQ8LinBlock64 *qh_q8 = qh_q8_grp.data() + size_t(g) * 8;
                                const float *g_raw = qgm + h * (2 * HD) + HD;
                                float max_s = -1e30f;
                                int out_i = 0;
                                for (const auto &rg : tok_ranges) {
                                    for (int t = rg.first; t < rg.second; ++t) {
                                        float s = kv.dot_k_1head(t, kvh, qh, qh_q8, attn_scale);
                                        if (has_shadow && t >= sh_lo && t < sh_hi) s -= 16.0f;
                                        sc[size_t(out_i++)] = s;
                                        if (s > max_s) max_s = s;
                                    }
                                }
                                float sum_e = 0.0f;
                                for (int i = 0; i < n_sel; ++i) { float e = fast_exp_scalar_f32(sc[size_t(i)] - max_s); sc[size_t(i)] = e; sum_e += e; }
                                float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                                float *oh = buf_att.data() + size_t(m) * O_DIM + h * HD;
                                std::memset(oh, 0, sizeof(float) * HD);
                                out_i = 0;
                                for (const auto &rg : tok_ranges) {
                                    for (int t = rg.first; t < rg.second; ++t) {
                                        kv.add_v(t, kvh, sc[size_t(out_i++)] * inv_s, oh);
                                    }
                                }
                                simd_mul_sigmoid_inplace(oh, g_raw, HD);
                            }
                        }
                    });
                }
                linear_forward(L.wo, buf_att.data(), buf_h.data(), M, qt, *pool, /*accumulate=*/true);
                ++fi;
            } else {
                Q4ProjTarget dn_t[2] = { {&L.wqkv, buf_qkv.data()}, {&L.wz, buf_z.data()} };
                linear_multi_q4_forward(dn_t, 2, buf_x.data(), M, qt, *pool);
                float *a_buf = buf_ab.data();
                float *b_buf = a_buf + size_t(M) * DN_VH;
                linear_forward(L.wa, buf_x.data(), a_buf, M, qt, *pool);
                linear_forward(L.wb, buf_x.data(), b_buf, M, qt, *pool);

                float *S_all = dn_S[size_t(di)].data();
                float *C_all = dn_conv[size_t(di)].data();
                float *S_snap = nullptr;
                float *C_snap = nullptr;
                float *rep_qkv = nullptr;
                if (record_dn_replay) {
                    if (dn_S_snap.size() != dn_S.size()) snapshot_dn_for_spec();
                    S_snap = dn_S_snap[size_t(di)].data();
                    C_snap = dn_conv_snap[size_t(di)].data();
                    auto &rep = dn_replay[size_t(di)];
                    if (rep.qkv.size() < size_t(M) * DN_QKV) rep.qkv.resize(size_t(M) * DN_QKV);
                    rep_qkv = rep.qkv.data();
                    rep.a.assign(a_buf, a_buf + size_t(M) * DN_VH);
                    rep.b.assign(b_buf, b_buf + size_t(M) * DN_VH);
                }

                // ONE fused parallel_for over 16 disjoint GQA groups:
                //   parallel snapshot + planar SIMD conv1d+SiLU+l2norm + single-write column-major multi-step DeltaNet!
                const size_t head_elems = size_t(DN_HD) * DN_HD;
                pool->parallel_for(DN_KH, [&](int kh0, int kh1, int) {
                    alignas(64) float o_batch[32][128];
                    const float *qh_ptrs[32], *kh_ptrs[32], *vh_ptrs[32];
                    float *o_ptrs[32];
                    float g_arr[32], beta_arr[32];
                    float *c0 = C_all, *c1 = C_all + DN_QKV, *c2 = C_all + 2 * DN_QKV;
                    const float *w0 = L.conv_w_soa.data();
                    const float *w1 = w0 + DN_QKV, *w2 = w0 + 2 * DN_QKV, *w3 = w0 + 3 * DN_QKV;
                    for (int kh = kh0; kh < kh1; ++kh) {
                        const int q_off = kh * DN_HD;
                        const int k_off = DN_QDIM + kh * DN_HD;
                        const int v_off = 2 * DN_QDIM + kh * DN_GQA * DN_HD;
                        const int v_len = DN_GQA * DN_HD;

                        if (C_snap) {
                            auto snap_c = [&](int off, int len) {
                                for (int tap = 0; tap < 3; ++tap) {
                                    std::memcpy(C_snap + size_t(tap) * DN_QKV + off, C_all + size_t(tap) * DN_QKV + off, sizeof(float) * size_t(len));
                                }
                            };
                            snap_c(q_off, DN_HD);
                            snap_c(k_off, DN_HD);
                            snap_c(v_off, v_len);
                        }

                        for (int m = 0; m < M; ++m) {
                            const float *qkv_m = buf_qkv.data() + size_t(m) * DN_QKV;
                            float *conv_m = buf_conv_out.data() + size_t(m) * DN_QKV;
                            if (rep_qkv) {
                                float *rq = rep_qkv + size_t(m) * DN_QKV;
                                std::memcpy(rq + q_off, qkv_m + q_off, sizeof(float) * size_t(DN_HD));
                                std::memcpy(rq + k_off, qkv_m + k_off, sizeof(float) * size_t(DN_HD));
                                std::memcpy(rq + v_off, qkv_m + v_off, sizeof(float) * size_t(v_len));
                            }
                            simd_conv1d_4tap_planar_slice(c0, c1, c2, qkv_m, w0, w1, w2, w3, conv_m, q_off, DN_HD, true);
                            l2_norm_inplace(conv_m + q_off, DN_HD, arch.rms_eps, dn_q_scale);
                            simd_conv1d_4tap_planar_slice(c0, c1, c2, qkv_m, w0, w1, w2, w3, conv_m, k_off, DN_HD, true);
                            l2_norm_inplace(conv_m + k_off, DN_HD, arch.rms_eps, 1.0f);
                            simd_conv1d_4tap_planar_slice(c0, c1, c2, qkv_m, w0, w1, w2, w3, conv_m, v_off, v_len, true);
                        }

                        for (int g = 0; g < DN_GQA; ++g) {
                            int vh = kh * DN_GQA + g;
                            float *Sh = S_all + size_t(vh) * head_elems;
                            if (S_snap) {
                                std::memcpy(S_snap + size_t(vh) * head_elems, Sh, sizeof(float) * head_elems);
                            }
                            for (int m0 = 0; m0 < M; m0 += 32) {
                                int mb = std::min(32, M - m0);
                                for (int k = 0; k < mb; ++k) {
                                    int m = m0 + k;
                                    const float *conv_m = buf_conv_out.data() + size_t(m) * DN_QKV;
                                    qh_ptrs[k] = conv_m + q_off;
                                    kh_ptrs[k] = conv_m + k_off;
                                    vh_ptrs[k] = conv_m + 2 * DN_QDIM + vh * 128;
                                    o_ptrs[k]  = o_batch[k];
                                    float a_v = a_buf[size_t(m) * DN_VH + vh];
                                    float b_v = b_buf[size_t(m) * DN_VH + vh];
                                    float sp_in = a_v + L.dt_bias[vh];
                                    float sp = (sp_in > 20.0f) ? sp_in : std::log1p(std::exp(sp_in));
                                    g_arr[k] = std::exp(L.neg_exp_A[vh] * sp);
                                    beta_arr[k] = 1.0f / (1.0f + std::exp(-b_v));
                                }
                                deltanet_step_colmajor_multi_simd(Sh, qh_ptrs, kh_ptrs, vh_ptrs, g_arr, beta_arr, mb, o_ptrs);
                                for (int k = 0; k < mb; ++k) {
                                    int m = m0 + k;
                                    rms_norm_inplace(o_batch[k], L.la_norm, 128, arch.rms_eps);
                                    const float *zh = buf_z.data()   + size_t(m) * DN_ODIM + vh * 128;
                                    float *om       = buf_att.data() + size_t(m) * DN_ODIM + vh * 128;
                                    simd_mul_silu_vec(o_batch[k], zh, om, 128);
                                }
                            }
                        }
                    }
                });
                linear_forward(L.wout, buf_att.data(), buf_h.data(), M, qt, *pool, /*accumulate=*/true);
                ++di;
            }

            // MLP (Fused w_gate + w_up + parallel SwiGLU; safe Z3_Quiet strict-cosine 1-NN ProtoFold in mode >= 2!)
            for (int m = 0; m < M; ++m) {
                rms_norm_unit(buf_h.data() + size_t(m) * D, buf_x.data() + size_t(m) * D, D, arch.rms_eps);
            }
            const bool can_fold_mlp = (fast_prefill_mode >= 2 && in_prefill && M >= 64 && l >= proto_l_start && l < sgne_guard_l);
            if (can_fold_mlp) {
                if (!mlp_plan_valid || (l % 4 == 0)) {
                    // Seam-Locked (`token_ids[i] == token_ids[j]`) + strict cosine (>0.94):
                    // ~50x faster plan build and mathematically immune to digit/identifier collisions!
                    build_tnr_proto_plan(buf_x.data(), token_ids, M, D, 0.45f, 0.94f, sink_keep_cnt, tail_keep_cnt, mlp_plan);
                    mlp_plan_valid = true;
                }
                if (!mlp_plan.skip_idx.empty()) {
                    const int K = int(mlp_plan.act_idx.size());
                    if (buf_x_act.size() < size_t(K) * size_t(D)) buf_x_act.resize(size_t(K) * size_t(D));
                    if (buf_dy_act.size() < size_t(K) * size_t(D)) buf_dy_act.resize(size_t(K) * size_t(D));
                    for (int k = 0; k < K; ++k) {
                        std::memcpy(buf_x_act.data() + size_t(k) * D,
                                    buf_x.data() + size_t(mlp_plan.act_idx[size_t(k)]) * D,
                                    sizeof(float) * size_t(D));
                    }
                    linear_swiglu_forward(L.w_gate, L.w_up, buf_x_act.data(), buf_gate.data(), buf_up.data(), K, qt, *pool, arch.w_down_fwht64);
                    linear_forward(L.w_down, buf_gate.data(), buf_dy_act.data(), K, qt, *pool, /*accumulate=*/false);
                    for (int k = 0; k < K; ++k) {
                        simd_vec_add_inplace(buf_h.data() + size_t(mlp_plan.act_idx[size_t(k)]) * D,
                                             buf_dy_act.data() + size_t(k) * D, D);
                    }
                    const int Ns = int(mlp_plan.skip_idx.size());
                    for (int si = 0; si < Ns; ++si) {
                        simd_vec_add_inplace(buf_h.data() + size_t(mlp_plan.skip_idx[size_t(si)]) * D,
                                             buf_dy_act.data() + size_t(mlp_plan.best_act[size_t(si)]) * D, D);
                    }
                    continue;
                }
            }
            linear_swiglu_forward(L.w_gate, L.w_up, buf_x.data(), buf_gate.data(), buf_up.data(), M, qt, *pool, arch.w_down_fwht64);
            linear_forward(L.w_down, buf_gate.data(), buf_h.data(), M, qt, *pool, /*accumulate=*/true);
            if (repel_now && L.is_full && l >= repel_min_l) {
                for (int m = 0; m < M; ++m) {
                    obs_win.apply_geodesic_repel_inplace(buf_h.data() + size_t(m) * D, D);
                }
            }
        }

        seq_len += M;
        std::memcpy(last_hidden_f32.data(), buf_h.data() + size_t(M - 1) * D, sizeof(float) * D);
        if (save_all_h) {
            buf_h_saved.assign(buf_h.data(), buf_h.data() + size_t(M) * D);
        }

        if (logits_mode == LogitsMode::LAST_ONLY) {
            rms_norm_unit(buf_h.data() + size_t(M - 1) * D, buf_x.data(), D, arch.rms_eps);
            linear_forward(final_proj, buf_x.data(), buf_fin.data(), 1, qt, *pool);
            linear_forward(embed_tokens, buf_fin.data(), buf_logits.data(), 1, qt, *pool);
        } else if (logits_mode == LogitsMode::ALL) {
            for (int m = 0; m < M; ++m) {
                rms_norm_unit(buf_h.data() + size_t(m) * D, buf_x.data() + size_t(m) * D, D, arch.rms_eps);
            }
            linear_forward(final_proj, buf_x.data(), buf_fin.data(), M, qt, *pool);
            linear_forward(embed_tokens, buf_fin.data(), buf_logits.data(), M, qt, *pool);
        }
    }

    // Backwards-compatible overload (`compute_logits == true` -> `ALL` for M<=4 or `LAST_ONLY` otherwise)
    void forward_tokens(const int32_t *token_ids, int M, bool compute_logits) {
        LogitsMode lm = !compute_logits ? LogitsMode::NONE : (M == 1 ? LogitsMode::LAST_ONLY : LogitsMode::ALL);
        forward_tokens(token_ids, M, lm, false, false);
    }

    // =========================================================================
    // Native 1-Layer Multi-Token Prediction (MTP) Speculative Draft Head
    // =========================================================================
    // Prime MTP KV cache with K/V only for `(next_toks[0..M-1], prev_h[0..M-1])` (skips Q/O/MLP/lm_head!)
    void mtp_prime_kv_only(const int32_t *next_toks, const float *prev_h, int M) {
        if (!mtp.present || M <= 0) return;
        const int D = arch.hidden_size;
        ensure_mtp_batch(M);
        if (M >= 16 && pool && pool->num_threads() > 1) {
            pool->parallel_for(M, [&](int m0, int m1, int) {
                thread_local std::vector<float> tl_fin;
                if (int(tl_fin.size()) < D) tl_fin.resize(size_t(D));
                for (int m = m0; m < m1; ++m) {
                    float *dst = mtp_fc_in.data() + size_t(m) * (2 * D);
                    dequant_row(embed_tokens, next_toks[m], tl_fin.data(), qt);
                    rms_norm_unit(tl_fin.data(), dst, D, arch.rms_eps);
                    rms_norm_unit(prev_h + size_t(m) * D, dst + D, D, arch.rms_eps);
                }
            });
        } else {
            for (int m = 0; m < M; ++m) {
                float *dst = mtp_fc_in.data() + size_t(m) * (2 * D);
                dequant_row(embed_tokens, next_toks[m], mtp_fin.data(), qt);
                rms_norm_unit(mtp_fin.data(), dst, D, arch.rms_eps);
                rms_norm_unit(prev_h + size_t(m) * D, dst + D, D, arch.rms_eps);
            }
        }
        linear_forward(mtp.fc, mtp_fc_in.data(), mtp_u.data(), M, qt, *pool);
        if (M >= 16 && pool && pool->num_threads() > 1) {
            pool->parallel_for(M, [&](int m0, int m1, int) {
                for (int m = m0; m < m1; ++m) {
                    rms_norm_unit(mtp_u.data() + size_t(m) * D, mtp_x.data() + size_t(m) * D, D, arch.rms_eps);
                }
            });
        } else {
            for (int m = 0; m < M; ++m) {
                rms_norm_unit(mtp_u.data() + size_t(m) * D, mtp_x.data() + size_t(m) * D, D, arch.rms_eps);
            }
        }
        Q4ProjTarget kv_t[2] = { {&mtp.layer.wk, mtp_k.data()}, {&mtp.layer.wv, mtp_v.data()} };
        linear_multi_q4_forward(kv_t, 2, mtp_x.data(), M, qt, *pool);
        append_kv_batch(mtp_kv, mtp_k.data(), mtp_v.data(), mtp.layer.k_norm, mtp_kv.len, M);
    }

    // Commit `n_commit` accepted tokens `(commit_toks[0..n_commit-1], commit_h[0..n_commit-1])` into `mtp_kv`,
    // compute hidden output `u_last` for the final committed pair, and draft `K_draft` tokens (`d1..d_K`)!
    // For `temperature > 0`, also outputs normalized sparse draft probabilities `out_q_maps[k]` (vector of (tok, prob)).
    void mtp_commit_and_draft_chain(
        const int32_t *commit_toks,
        const float *commit_h,
        int n_commit,
        int K_draft,
        float temperature,
        float top_p,
        int32_t top_k,
        float presence_penalty,
        const std::vector<uint8_t> &seen_mask,
        std::mt19937_64 &rng,
        std::vector<int32_t> &out_draft_ids,
        std::vector<std::vector<std::pair<int32_t, float>>> &out_q_dists,
        int32_t ban_id = -1
    ) {
        out_draft_ids.clear();
        out_q_dists.clear();
        if (!mtp.present || n_commit <= 0 || K_draft <= 0 || mtp_kv.len + n_commit >= max_ctx - 2) return;

        // 1) If n_commit > 1, K/V-only prime the earlier (n_commit - 1) tokens
        if (n_commit > 1) {
            mtp_prime_kv_only(commit_toks, commit_h, n_commit - 1);
        }

        const int D = arch.hidden_size;
        const int H = arch.n_heads;
        const int NKV = arch.n_kv_heads;
        const int HD = arch.head_dim;
        const int GQA = H / NKV;
        const float attn_scale = 1.0f / std::sqrt(float(HD));
        ensure_mtp_batch(1);

        // Speculative read-only K/V ring for extra steps (step_d = 1..K_draft-1)
        std::vector<float> k_spec, v_spec;
        k_spec.reserve(size_t(K_draft) * NKV * HD);
        v_spec.reserve(size_t(K_draft) * NKV * HD);

        // Track temporary seen mask across draft chain (copy only touched IDs)
        std::vector<int32_t> draft_seen_extra;

        std::vector<float> u_cur(static_cast<size_t>(D));
        std::memcpy(u_cur.data(), commit_h + size_t(n_commit - 1) * D, sizeof(float) * D);
        int32_t tok_cur = commit_toks[n_commit - 1];
#if defined(CUCKOO_SIMD_AVX2) && !((defined(__AVX512VNNI__) && defined(__AVX512VL__)) || defined(__AVXVNNI__))
        // On non-VNNI AVX2, M >= 2 verify is compute-port bound rather than purely DRAM-bound:
        // scale confidence gating with thread count so MTP always outperforms M=1 without wasted verify batches!
        const bool low_t_avx2 = (pool && pool->num_threads() <= 2);
        const bool mid_t_avx2 = !low_t_avx2;
        const bool mid_t_vnni = false;
#elif defined(CUCKOO_SIMD_AVX2)
        const bool low_t_avx2 = false;
        const bool mid_t_avx2 = false;
        const bool mid_t_vnni = (!pool || pool->num_threads() <= 8);
#else
        const bool low_t_avx2 = false;
        const bool mid_t_avx2 = false;
        const bool mid_t_vnni = false;
#endif
        const int K_eff = low_t_avx2 ? std::min(K_draft, 2)
                        : (mid_t_avx2 ? std::min(K_draft, 3) : K_draft);

        for (int step_d = 0; step_d < K_eff; ++step_d) {
            if (mtp_kv.len + step_d >= max_ctx - 2) break;
            // fc([rms_unit(emb(tok_cur)), rms_unit(u_cur)])
            dequant_row(embed_tokens, tok_cur, mtp_fin.data(), qt);
            rms_norm_unit(mtp_fin.data(), mtp_fc_in.data(), D, arch.rms_eps);
            rms_norm_unit(u_cur.data(), mtp_fc_in.data() + D, D, arch.rms_eps);
            linear_forward(mtp.fc, mtp_fc_in.data(), mtp_u.data(), 1, qt, *pool);
            rms_norm_unit(mtp_u.data(), mtp_x.data(), D, arch.rms_eps);

            Q4ProjTarget mtp_qkv_t[3] = { {&mtp.layer.wq, mtp_qg.data()}, {&mtp.layer.wk, mtp_k.data()}, {&mtp.layer.wv, mtp_v.data()} };
            linear_multi_q4_forward(mtp_qkv_t, 3, mtp_x.data(), 1, qt, *pool);

            int pos = (step_d == 0) ? mtp_kv.len : (mtp_kv.len + step_d - 1);
            for (int kh = 0; kh < NKV; ++kh) {
                rms_norm_inplace(mtp_k.data() + kh * HD, mtp.layer.k_norm, HD, arch.rms_eps);
                apply_rope_inplace(mtp_k.data() + kh * HD, pos);
            }

            if (step_d == 0) {
                // Step 0 corresponds to the true last committed token -> commit permanently into mtp_kv!
                mtp_kv.append(mtp_k.data(), mtp_v.data());
            } else {
                // Steps >= 1 are speculative -> append to temporary read-only spec buffers only!
                k_spec.insert(k_spec.end(), mtp_k.data(), mtp_k.data() + NKV * HD);
                v_spec.insert(v_spec.end(), mtp_v.data(), mtp_v.data() + NKV * HD);
            }

            const int T_kv = mtp_kv.len;
            const int T_spec = int(k_spec.size()) / (NKV * HD);
            const int T_tot = T_kv + T_spec;

            if (GQA == 4 && HD == 256) {
                pool->parallel_for(NKV, [&](int kvh0, int kvh1, int) {
                    alignas(64) float qh_f32[4][256];
                    alignas(64) ActQ8LinBlock64 qh_q8[4][4];
                    thread_local std::vector<float> sc4;
                    thread_local std::vector<float> head_sc;
                    thread_local std::vector<std::pair<float, int32_t>> blk_sc;
                    thread_local std::vector<int32_t> sel_blks;
                    thread_local std::vector<std::pair<int32_t, int32_t>> tok_ranges;
                    for (int kvh = kvh0; kvh < kvh1; ++kvh) {
                        for (int g = 0; g < 4; ++g) {
                            const float *q_raw = mtp_qg.data() + (kvh * 4 + g) * 512;
                            rms_norm_vec(q_raw, mtp.layer.q_norm, qh_f32[g], 256, arch.rms_eps);
                            apply_rope_inplace(qh_f32[g], pos);
                            KVLayerQ8::quantize_query_tail_q8(qh_f32[g], 256, qh_q8[g]);
                        }
                        const int top_b = 16;
                        const int cur_blk = (T_kv > 0) ? ((T_kv - 1) / KVLayerQ8::BLK_SIZE) : 0;
                        const int loc_start_blk = std::max(1, cur_blk - 5);
                        const int far_end_blk = std::min(loc_start_blk, mtp_kv.blk_ready);
                        const bool use_ba_mtp = (fast_prefill_mode >= 1 && far_end_blk > 1 + top_b);

                        if (use_ba_mtp) {
                            mtp_kv.select_cat0_blocks_4heads(
                                kvh, &qh_q8, 1, far_end_blk, top_b, attn_scale,
                                head_sc, blk_sc, sel_blks
                            );
                            KVLayerQ8::build_merged_ranges(sel_blks, loc_start_blk, T_kv, tok_ranges);
                            int n_sel = 0;
                            for (const auto &rg : tok_ranges) n_sel += (rg.second - rg.first);
                            if (sc4.size() < size_t(4) * size_t(n_sel + T_spec)) sc4.resize(size_t(4) * size_t(n_sel + T_spec));
                            float max_s[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
                            int out_i = 0;
                            for (const auto &rg : tok_ranges) {
                                for (int t = rg.first; t < rg.second; ++t) {
                                    float s[4];
                                    mtp_kv.dot_k_4heads(t, kvh, qh_f32, qh_q8, attn_scale, s);
                                    float *st = sc4.data() + size_t(out_i++) * 4;
                                    for (int g = 0; g < 4; ++g) { st[g] = s[g]; if (s[g] > max_s[g]) max_s[g] = s[g]; }
                                }
                            }
                            for (int ts = 0; ts < T_spec; ++ts) {
                                const float *ks = k_spec.data() + (size_t(ts) * NKV + kvh) * 256;
                                float *st = sc4.data() + size_t(n_sel + ts) * 4;
                                for (int g = 0; g < 4; ++g) {
                                    float s = simd_dot_f32(ks, qh_f32[g], 256) * attn_scale;
                                    st[g] = s;
                                    if (s > max_s[g]) max_s[g] = s;
                                }
                            }
                            alignas(16) float sum_e[4] = {};
                            for (int i = 0; i < n_sel + T_spec; ++i) simd_exp4_sub_accum(sc4.data() + size_t(i) * 4, max_s, sum_e);
                            float inv_s[4] = {
                                (sum_e[0] > 0.0f) ? (1.0f / sum_e[0]) : 0.0f,
                                (sum_e[1] > 0.0f) ? (1.0f / sum_e[1]) : 0.0f,
                                (sum_e[2] > 0.0f) ? (1.0f / sum_e[2]) : 0.0f,
                                (sum_e[3] > 0.0f) ? (1.0f / sum_e[3]) : 0.0f
                            };
                            float *oh0 = mtp_att.data() + (kvh * 4 + 0) * 256;
                            float *oh1 = mtp_att.data() + (kvh * 4 + 1) * 256;
                            float *oh2 = mtp_att.data() + (kvh * 4 + 2) * 256;
                            float *oh3 = mtp_att.data() + (kvh * 4 + 3) * 256;
                            std::memset(oh0, 0, sizeof(float) * 4 * 256);
                            out_i = 0;
                            for (const auto &rg : tok_ranges) {
                                for (int t = rg.first; t < rg.second; ++t) {
                                    const float *st = sc4.data() + size_t(out_i++) * 4;
                                    float probs[4] = { st[0] * inv_s[0], st[1] * inv_s[1], st[2] * inv_s[2], st[3] * inv_s[3] };
                                    mtp_kv.add_v_4heads(t, kvh, probs, oh0, oh1, oh2, oh3);
                                }
                            }
                            for (int ts = 0; ts < T_spec; ++ts) {
                                const float *vs = v_spec.data() + (size_t(ts) * NKV + kvh) * 256;
                                const float *st = sc4.data() + size_t(n_sel + ts) * 4;
                                float probs[4] = { st[0] * inv_s[0], st[1] * inv_s[1], st[2] * inv_s[2], st[3] * inv_s[3] };
                                for (int d = 0; d < 256; ++d) {
                                    oh0[d] += probs[0] * vs[d]; oh1[d] += probs[1] * vs[d];
                                    oh2[d] += probs[2] * vs[d]; oh3[d] += probs[3] * vs[d];
                                }
                            }
                            float *ohs[4] = { oh0, oh1, oh2, oh3 };
                            for (int g = 0; g < 4; ++g) {
                                const float *g_raw = mtp_qg.data() + (kvh * 4 + g) * 512 + 256;
                                simd_mul_sigmoid_inplace(ohs[g], g_raw, 256);
                            }
                            continue;
                        }
                        if (sc4.size() < size_t(4) * size_t(T_tot)) sc4.resize(size_t(4) * size_t(T_tot));
                        float max_s[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
                        for (int t = 0; t < T_kv; ++t) {
                            float s[4];
                            mtp_kv.dot_k_4heads(t, kvh, qh_f32, qh_q8, attn_scale, s);
                            float *st = sc4.data() + size_t(t) * 4;
                            for (int g = 0; g < 4; ++g) {
                                st[g] = s[g];
                                if (s[g] > max_s[g]) max_s[g] = s[g];
                            }
                        }
                        for (int ts = 0; ts < T_spec; ++ts) {
                            const float *ks = k_spec.data() + (size_t(ts) * NKV + kvh) * 256;
                            float *st = sc4.data() + size_t(T_kv + ts) * 4;
                            for (int g = 0; g < 4; ++g) {
                                float s = 0.0f;
                                for (int d = 0; d < 256; ++d) s += ks[d] * qh_f32[g][d];
                                s *= attn_scale;
                                st[g] = s;
                                if (s > max_s[g]) max_s[g] = s;
                            }
                        }
                        alignas(16) float sum_e[4] = {};
                        for (int t = 0; t < T_tot; ++t) {
                            simd_exp4_sub_accum(sc4.data() + size_t(t) * 4, max_s, sum_e);
                        }
                        float inv_s[4] = {
                            (sum_e[0] > 0.0f) ? (1.0f / sum_e[0]) : 0.0f,
                            (sum_e[1] > 0.0f) ? (1.0f / sum_e[1]) : 0.0f,
                            (sum_e[2] > 0.0f) ? (1.0f / sum_e[2]) : 0.0f,
                            (sum_e[3] > 0.0f) ? (1.0f / sum_e[3]) : 0.0f
                        };
                        float *oh0 = mtp_att.data() + (kvh * 4 + 0) * 256;
                        float *oh1 = mtp_att.data() + (kvh * 4 + 1) * 256;
                        float *oh2 = mtp_att.data() + (kvh * 4 + 2) * 256;
                        float *oh3 = mtp_att.data() + (kvh * 4 + 3) * 256;
                        std::memset(oh0, 0, sizeof(float) * 4 * 256);
                        for (int t = 0; t < T_kv; ++t) {
                            const float *st = sc4.data() + size_t(t) * 4;
                            float probs[4] = { st[0] * inv_s[0], st[1] * inv_s[1], st[2] * inv_s[2], st[3] * inv_s[3] };
                            mtp_kv.add_v_4heads(t, kvh, probs, oh0, oh1, oh2, oh3);
                        }
                        float *ohs[4] = { oh0, oh1, oh2, oh3 };
                        for (int ts = 0; ts < T_spec; ++ts) {
                            const float *vs = v_spec.data() + (size_t(ts) * NKV + kvh) * 256;
                            const float *st = sc4.data() + size_t(T_kv + ts) * 4;
                            for (int g = 0; g < 4; ++g) {
                                float pr = st[g] * inv_s[g];
                                float *oh = ohs[g];
                                for (int d = 0; d < 256; ++d) oh[d] += pr * vs[d];
                            }
                        }
                        for (int g = 0; g < 4; ++g) {
                            const float *g_raw = mtp_qg.data() + (kvh * 4 + g) * 512 + 256;
                            simd_mul_sigmoid_inplace(ohs[g], g_raw, 256);
                        }
                    }
                });
            } else {
                pool->parallel_for(H, [&](int h0, int h1, int) {
                    alignas(64) float qh[512];
                    thread_local std::vector<float> sc;
                    if (int(sc.size()) < T_tot) sc.resize(size_t(T_tot));
                    for (int h = h0; h < h1; ++h) {
                        const float *q_raw = mtp_qg.data() + h * (2 * HD);
                        const float *g_raw = q_raw + HD;
                        rms_norm_vec(q_raw, mtp.layer.q_norm, qh, HD, arch.rms_eps);
                        apply_rope_inplace(qh, pos);
                        int kvh = h / GQA;
                        float max_s = -1e30f;
                        for (int t = 0; t < T_kv; ++t) {
                            float s = mtp_kv.dot_k(t, kvh, qh) * attn_scale;
                            sc[size_t(t)] = s;
                            if (s > max_s) max_s = s;
                        }
                        for (int ts = 0; ts < T_spec; ++ts) {
                            const float *ks = k_spec.data() + (size_t(ts) * NKV + kvh) * HD;
                            float s = 0.0f;
                            for (int d = 0; d < HD; ++d) s += ks[d] * qh[d];
                            s *= attn_scale;
                            sc[size_t(T_kv + ts)] = s;
                            if (s > max_s) max_s = s;
                        }
                        float sum_e = 0.0f;
                        for (int t = 0; t < T_tot; ++t) { float e = fast_exp_scalar_f32(sc[size_t(t)] - max_s); sc[size_t(t)] = e; sum_e += e; }
                        float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                        float *oh = mtp_att.data() + h * HD;
                        std::memset(oh, 0, sizeof(float) * HD);
                        for (int t = 0; t < T_kv; ++t) mtp_kv.add_v(t, kvh, sc[size_t(t)] * inv_s, oh);
                        for (int ts = 0; ts < T_spec; ++ts) {
                            const float *vs = v_spec.data() + (size_t(ts) * NKV + kvh) * HD;
                            float pr = sc[size_t(T_kv + ts)] * inv_s;
                            for (int d = 0; d < HD; ++d) oh[d] += pr * vs[d];
                        }
                        simd_mul_sigmoid_inplace(oh, g_raw, HD);
                    }
                });
            }

            linear_forward(mtp.layer.wo, mtp_att.data(), mtp_u.data(), 1, qt, *pool, /*accumulate=*/true);
            rms_norm_unit(mtp_u.data(), mtp_x.data(), D, arch.rms_eps);
            linear_swiglu_forward(mtp.layer.w_gate, mtp.layer.w_up, mtp_x.data(), mtp_gate.data(), mtp_up.data(), 1, qt, *pool, arch.w_down_fwht64);
            linear_forward(mtp.layer.w_down, mtp_gate.data(), mtp_u.data(), 1, qt, *pool, /*accumulate=*/true);
            std::memcpy(u_cur.data(), mtp_u.data(), sizeof(float) * D);

            // Project u_cur -> two-tier indexed draft lm_head (anchor vocab on step 0, compact fast vocab on step >= 1)
            rms_norm_unit(u_cur.data(), mtp_x.data(), D, arch.rms_eps);
            linear_forward(mtp.norm_proj, mtp_x.data(), mtp_fin.data(), 1, qt, *pool);
            const auto &active_dv = (step_d == 0 || mtp_draft_vocab_fast.empty()) ? mtp_draft_vocab : mtp_draft_vocab_fast;
            const int n_dv = int(active_dv.size());
            if (n_dv <= 0) break;
            if (mtp_logits.size() < active_dv.size()) mtp_logits.resize(active_dv.size());
            const int32_t *dv_ptr = active_dv.data();
            linear_forward_indexed(embed_tokens, mtp_fin.data(), dv_ptr, n_dv, mtp_logits.data(), qt, *pool);
            if (ban_id >= 0) {
                for (int k = 0; k < n_dv; ++k) {
                    if (dv_ptr[k] == ban_id) mtp_logits[size_t(k)] = -1e32f;
                }
            }

            // O(1) seen check across persistent seen_mask + speculative draft_seen_scratch
            const int V_all = arch.vocab_size;
            if (int(draft_seen_scratch.size()) < V_all) draft_seen_scratch.assign(size_t(V_all), 0);
            auto is_seen = [&](int32_t id) -> bool {
                return (id >= 0 && id < int32_t(seen_mask.size()) && seen_mask[size_t(id)] != 0) ||
                       (id >= 0 && id < V_all && draft_seen_scratch[size_t(id)] != 0);
            };

            if (temperature <= 1e-5f) {
                int32_t best_id = dv_ptr[0];
                float best_v = -1e30f;
                float second_v = -1e30f;
                const float neg_pen = std::min(0.0f, presence_penalty);
                int k = 0;
                for (; k < 2 && k < n_dv; ++k) {
                    int32_t id = dv_ptr[k];
                    float v = mtp_logits[size_t(k)] - (presence_penalty != 0.0f && is_seen(id) ? presence_penalty : 0.0f);
                    if (v > best_v) { second_v = best_v; best_v = v; best_id = id; }
                    else if (v > second_v) { second_v = v; }
                }
                while (k + 16 <= n_dv) {
                    if (block16_max_f32(mtp_logits.data() + k) <= second_v + neg_pen) {
                        k += 16;
                        continue;
                    }
                    for (int end = k + 16; k < end; ++k) {
                        float raw = mtp_logits[size_t(k)];
                        if (raw <= second_v + neg_pen) continue;
                        int32_t id = dv_ptr[k];
                        float v = raw - (presence_penalty != 0.0f && is_seen(id) ? presence_penalty : 0.0f);
                        if (v > best_v) { second_v = best_v; best_v = v; best_id = id; }
                        else if (v > second_v) { second_v = v; }
                    }
                }
                for (; k < n_dv; ++k) {
                    float raw = mtp_logits[size_t(k)];
                    if (raw <= second_v + neg_pen) continue;
                    int32_t id = dv_ptr[k];
                    float v = raw - (presence_penalty != 0.0f && is_seen(id) ? presence_penalty : 0.0f);
                    if (v > best_v) { second_v = best_v; best_v = v; best_id = id; }
                    else if (v > second_v) { second_v = v; }
                }
                float margin = best_v - second_v;
                if (step_d == 0 && margin < (low_t_avx2 ? 1.60f : (mid_t_avx2 ? 0.55f : (mid_t_vnni ? 0.35f : 0.0f)))) break;
                out_draft_ids.push_back(best_id);
                out_q_dists.push_back({{best_id, 1.0f}});
                tok_cur = best_id;
                if (best_id >= 0 && best_id < V_all && !draft_seen_scratch[size_t(best_id)]) {
                    draft_seen_scratch[size_t(best_id)] = 1;
                    draft_seen_extra.push_back(best_id);
                }
                // Confidence-gated early stop: skip low-confidence speculative steps & shrink verify batch M!
                const float m0_gate = low_t_avx2 ? 2.10f : (mid_t_avx2 ? 1.05f : (mid_t_vnni ? 0.80f : 0.45f));
                const float m1_gate = low_t_avx2 ? 2.40f : (mid_t_avx2 ? 1.45f : (mid_t_vnni ? 1.15f : 0.70f));
                if ((step_d == 0 && margin < m0_gate) || (step_d >= 1 && margin < m1_gate)) break;
            } else {
                auto dist = build_sparse_dist_indexed(
                    mtp_logits.data(), dv_ptr, n_dv,
                    temperature, top_p, top_k, presence_penalty, is_seen
                );
                int32_t picked = sample_from_sparse_dist(dist, rng);
                float p_pick = lookup_prob(dist, picked);
                float p1 = dist.empty() ? 0.0f : dist[0].second;
                float p2 = (dist.size() >= 2) ? dist[1].second : 0.0f;
                int32_t top1_id = dist.empty() ? picked : dist[0].first;
                if (low_t_avx2 && step_d == 0 && (picked != top1_id || p_pick < 0.68f)) break;
                if (mid_t_avx2 && step_d == 0 && (picked != top1_id || p_pick < 0.50f)) break;
                out_draft_ids.push_back(picked);
                out_q_dists.push_back(std::move(dist));
                tok_cur = picked;
                if (picked >= 0 && picked < V_all && !draft_seen_scratch[size_t(picked)]) {
                    draft_seen_scratch[size_t(picked)] = 1;
                    draft_seen_extra.push_back(picked);
                }
                // Two-signal confidence + top-2 probability margin early stop calibrated to batched verify:
                // prune speculative continuation only when both sampled probability and top-1/top-2 gap are weak.
                float p_gap = p1 - p2;
                if (low_t_avx2) {
                    if (p_pick < 0.78f || p_gap < 0.25f) break;
                } else if (mid_t_avx2) {
                    if (p_pick < 0.58f || p_gap < 0.15f) break;
                } else {
                    if (step_d == 0 && (p_pick < 0.20f || (p_pick < 0.32f && p_gap < 0.04f))) break;
                    if (step_d >= 1 && (p_pick < 0.28f || (p_pick < 0.42f && p_gap < 0.06f) || (picked != top1_id && p_pick < 0.35f))) break;
                }
            }
        }
        for (int32_t id : draft_seen_extra) {
            if (id >= 0 && id < int32_t(draft_seen_scratch.size())) draft_seen_scratch[size_t(id)] = 0;
        }
    }

    static inline float block16_max_f32(const float *p) {
#if defined(CUCKOO_SIMD_AVX2)
        __m256 m = _mm256_max_ps(_mm256_loadu_ps(p + 0), _mm256_loadu_ps(p + 8));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        return _mm_cvtss_f32(m4);
#elif defined(CUCKOO_SIMD_NEON)
        float32x4_t m01 = vmaxq_f32(vld1q_f32(p + 0), vld1q_f32(p + 4));
        float32x4_t m23 = vmaxq_f32(vld1q_f32(p + 8), vld1q_f32(p + 12));
        return vmaxvq_f32(vmaxq_f32(m01, m23));
#else
        float m = p[0];
        for (int k = 1; k < 16; ++k) if (p[k] > m) m = p[k];
        return m;
#endif
    }

    // Build normalized sparse probability distribution (top-k + top-p) over full logits[0..V-1]
    template <typename SeenFn>
    static std::vector<std::pair<int32_t, float>> build_sparse_dist_full(
        const float *logits, int V, float temperature, float top_p, int32_t top_k,
        float presence_penalty, SeenFn &&is_seen, int32_t ban_id = -1
    ) {
        int K = (top_k > 0 && top_k < V) ? top_k : 64;
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(size_t(K + 1));
        const float neg_pen = std::min(0.0f, presence_penalty);
        int i = 0;
        for (; i < V && int(cand.size()) < K; ++i) {
            if (i == ban_id) continue;
            float v = logits[i] - (presence_penalty != 0.0f && is_seen(i) ? presence_penalty : 0.0f);
            cand.push_back({v, i});
        }
        if (int(cand.size()) == K) {
            std::nth_element(cand.begin(), cand.begin(), cand.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        }
        float min_in_k = cand.empty() ? -1e30f : cand[0].first;
        while (i + 16 <= V) {
            if (block16_max_f32(logits + i) <= min_in_k + neg_pen) {
                i += 16;
                continue;
            }
            for (int end = i + 16; i < end; ++i) {
                if (i == ban_id) continue;
                float raw = logits[i];
                if (raw <= min_in_k + neg_pen) continue;
                float v = raw - (presence_penalty != 0.0f && is_seen(i) ? presence_penalty : 0.0f);
                if (v > min_in_k) {
                    cand[0] = {v, i};
                    std::nth_element(cand.begin(), cand.begin(), cand.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
                    min_in_k = cand[0].first;
                }
            }
        }
        for (; i < V; ++i) {
            if (i == ban_id) continue;
            float raw = logits[i];
            if (raw <= min_in_k + neg_pen) continue;
            float v = raw - (presence_penalty != 0.0f && is_seen(i) ? presence_penalty : 0.0f);
            if (v > min_in_k) {
                cand[0] = {v, i};
                std::nth_element(cand.begin(), cand.begin(), cand.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
                min_in_k = cand[0].first;
            }
        }
        return finish_sparse_dist(cand, temperature, top_p);
    }

    template <typename SeenFn>
    static std::vector<std::pair<int32_t, float>> build_sparse_dist_indexed(
        const float *logits, const int32_t *ids, int N, float temperature, float top_p, int32_t top_k,
        float presence_penalty, SeenFn &&is_seen
    ) {
        int K = (top_k > 0 && top_k < N) ? top_k : 64;
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(size_t(K + 1));
        const float neg_pen = std::min(0.0f, presence_penalty);
        int i = 0;
        for (; i < K && i < N; ++i) {
            int32_t id = ids[i];
            float v = logits[i] - (presence_penalty != 0.0f && is_seen(id) ? presence_penalty : 0.0f);
            cand.push_back({v, id});
        }
        if (int(cand.size()) == K) {
            std::nth_element(cand.begin(), cand.begin(), cand.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        }
        float min_in_k = cand.empty() ? -1e30f : cand[0].first;
        while (i + 16 <= N) {
            if (block16_max_f32(logits + i) <= min_in_k + neg_pen) {
                i += 16;
                continue;
            }
            for (int end = i + 16; i < end; ++i) {
                float raw = logits[i];
                if (raw <= min_in_k + neg_pen) continue;
                int32_t id = ids[i];
                float v = raw - (presence_penalty != 0.0f && is_seen(id) ? presence_penalty : 0.0f);
                if (v > min_in_k) {
                    cand[0] = {v, id};
                    std::nth_element(cand.begin(), cand.begin(), cand.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
                    min_in_k = cand[0].first;
                }
            }
        }
        for (; i < N; ++i) {
            float raw = logits[i];
            if (raw <= min_in_k + neg_pen) continue;
            int32_t id = ids[i];
            float v = raw - (presence_penalty != 0.0f && is_seen(id) ? presence_penalty : 0.0f);
            if (v > min_in_k) {
                cand[0] = {v, id};
                std::nth_element(cand.begin(), cand.begin(), cand.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
                min_in_k = cand[0].first;
            }
        }
        return finish_sparse_dist(cand, temperature, top_p);
    }

    static std::vector<std::pair<int32_t, float>> finish_sparse_dist(
        std::vector<std::pair<float, int32_t>> &cand, float temperature, float top_p
    ) {
        if (cand.empty()) return {};
        std::sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) {
            bool fa = std::isfinite(a.first), fb = std::isfinite(b.first);
            if (fa != fb) return fa;
            return a.first > b.first;
        });
        if (!std::isfinite(temperature) || temperature <= 1e-5f || !std::isfinite(cand[0].first)) {
            return {{cand[0].second, 1.0f}};
        }
        float max_v = cand[0].first;
        float inv_t = 1.0f / temperature;
        float sum = 0.0f;
        for (auto &p : cand) {
            p.first = std::isfinite(p.first) ? std::exp((p.first - max_v) * inv_t) : 0.0f;
            sum += p.first;
        }
        if (!(sum > 0.0f) || !std::isfinite(sum)) {
            return {{cand[0].second, 1.0f}};
        }
        float eff_top_p = (std::isfinite(top_p) && top_p > 0.0f) ? top_p : 1.0f;
        float cum = 0.0f;
        size_t cut = cand.size();
        for (size_t i = 0; i < cand.size(); ++i) {
            cand[i].first /= sum;
            cum += cand[i].first;
            if (cum >= eff_top_p) { cut = i + 1; break; }
        }
        float norm = 0.0f;
        for (size_t i = 0; i < cut; ++i) norm += cand[i].first;
        if (!(norm > 0.0f) || !std::isfinite(norm)) {
            return {{cand[0].second, 1.0f}};
        }
        std::vector<std::pair<int32_t, float>> out;
        out.reserve(cut);
        for (size_t i = 0; i < cut; ++i) out.push_back({cand[i].second, cand[i].first / norm});
        return out;
    }

    static int32_t sample_from_sparse_dist(const std::vector<std::pair<int32_t, float>> &dist, std::mt19937_64 &rng) {
        if (dist.empty()) return 0;
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        float r = uni(rng);
        float acc = 0.0f;
        for (const auto &kv : dist) {
            acc += kv.second;
            if (r <= acc) return kv.first;
        }
        return dist.back().first;
    }

    static float lookup_prob(const std::vector<std::pair<int32_t, float>> &dist, int32_t tok) {
        for (const auto &kv : dist) if (kv.first == tok) return kv.second;
        return 0.0f;
    }

    // Sample next token from full logits[0..V-1]
    int32_t sample_token(
        const float *logits,
        float temperature,
        float top_p,
        int32_t top_k,
        float presence_penalty,
        const std::vector<uint8_t> &seen_mask,
        std::mt19937_64 &rng,
        int32_t ban_id = -1
    ) const {
        const int V = arch.vocab_size;
        if (V <= 0 || !logits) return 0;
        if (!std::isfinite(presence_penalty)) presence_penalty = 0.0f;
        if (!std::isfinite(temperature) || temperature <= 1e-5f) {
            int32_t best_i = (ban_id == 0 && V > 1) ? 1 : 0;
            float best_v = -1e30f;
            const float neg_pen = std::min(0.0f, presence_penalty);
            int i = 0;
            while (i + 16 <= V) {
                if (block16_max_f32(logits + i) <= best_v + neg_pen) {
                    i += 16;
                    continue;
                }
                for (int end = i + 16; i < end; ++i) {
                    if (i == ban_id) continue;
                    float raw = logits[i];
                    if (raw <= best_v + neg_pen) continue;
                    float v = raw - (presence_penalty != 0.0f && seen_mask[size_t(i)] ? presence_penalty : 0.0f);
                    if (v > best_v) { best_v = v; best_i = i; }
                }
            }
            for (; i < V; ++i) {
                if (i == ban_id) continue;
                float raw = logits[i];
                if (raw <= best_v + neg_pen) continue;
                float v = raw - (presence_penalty != 0.0f && seen_mask[size_t(i)] ? presence_penalty : 0.0f);
                if (v > best_v) { best_v = v; best_i = i; }
            }
            return best_i;
        }
        auto dist = build_sparse_dist_full(
            logits, V, temperature, top_p, top_k, presence_penalty,
            [&](int32_t id) { return seen_mask[size_t(id)] != 0; }, ban_id
        );
        return sample_from_sparse_dist(dist, rng);
    }

private:
    bool bind_mtp_from(const SphFile &src, std::string &err) {
        auto r = [&](const std::string &nm, int32_t exp_r, int32_t exp_c, TensorView &dst) -> bool {
            const TensorView *tv = src.find(nm);
            if (!tv) { err = "Missing MTP tensor: " + nm; return false; }
            if (tv->rows != exp_r || tv->cols != exp_c) {
                err = "Shape mismatch for MTP tensor: " + nm;
                return false;
            }
            dst = *tv; return true;
        };
        auto rf = [&](const std::string &nm, uint64_t exp_elems, const float *&dst) -> bool {
            const TensorView *tv = src.find(nm);
            if (!tv || tv->dtype != TensorDType::F32) { err = "Missing MTP f32: " + nm; return false; }
            if (uint64_t(tv->rows) * uint64_t(tv->cols) < exp_elems || tv->nbytes < exp_elems * sizeof(float)) {
                err = "Truncated MTP f32 tensor: " + nm;
                return false;
            }
            dst = reinterpret_cast<const float *>(tv->ptr); return true;
        };
        const int32_t D = arch.hidden_size;
        const int32_t F = arch.intermediate_size;
        const int32_t O_DIM = arch.n_heads * arch.head_dim;
        const int32_t KV_DIM = arch.n_kv_heads * arch.head_dim;
        mtp.layer.is_full = true;
        if (!r("mtp.fc", D, 2 * D, mtp.fc) || !r("mtp.norm_proj", D, D, mtp.norm_proj)) return false;
        if (!r("mtp.wq", 2 * O_DIM, D, mtp.layer.wq) ||
            !r("mtp.wk", KV_DIM, D, mtp.layer.wk) ||
            !r("mtp.wv", KV_DIM, D, mtp.layer.wv) ||
            !r("mtp.wo", D, O_DIM, mtp.layer.wo)) return false;
        if (!rf("mtp.q_norm", uint64_t(arch.head_dim), mtp.layer.q_norm) ||
            !rf("mtp.k_norm", uint64_t(arch.head_dim), mtp.layer.k_norm)) return false;
        if (!r("mtp.w_gate", F, D, mtp.layer.w_gate) ||
            !r("mtp.w_up", F, D, mtp.layer.w_up) ||
            !r("mtp.w_down", D, F, mtp.layer.w_down)) return false;
        mtp.present = true;
        mtp_kv.allocate(arch.n_kv_heads, arch.head_dim, max_ctx);
        return true;
    }

    void allocate_mtp_scratch() {
        dn_replay.resize(size_t(n_dn));
        ensure_mtp_batch(32);
        build_mtp_draft_vocab({}, 49152);
    }

    void ensure_mtp_batch(int M) {
        size_t D = size_t(arch.hidden_size);
        size_t F = size_t(arch.intermediate_size);
        size_t O = size_t(arch.n_heads) * arch.head_dim;
        size_t KV = size_t(arch.n_kv_heads) * arch.head_dim;
        if (mtp_fc_in.size() < size_t(M) * 2 * D) {
            mtp_fc_in.resize(size_t(M) * 2 * D);
            mtp_u.resize(size_t(M) * D);
            mtp_x.resize(size_t(M) * D);
            mtp_qg.resize(size_t(M) * 2 * O);
            mtp_k.resize(size_t(M) * KV);
            mtp_v.resize(size_t(M) * KV);
            mtp_att.resize(size_t(M) * O);
            mtp_gate.resize(size_t(M) * F);
            mtp_up.resize(size_t(M) * F);
            mtp_fin.resize(size_t(M) * D);
        }
    }

    void allocate_runtime() {
        kv_layers.resize(size_t(n_full));
        for (auto &kv : kv_layers) kv.allocate(arch.n_kv_heads, arch.head_dim, max_ctx);

        dn_S.resize(size_t(n_dn));
        dn_conv.resize(size_t(n_dn));
        dn_replay.resize(size_t(n_dn));
        size_t s_elems = size_t(arch.dn_val_heads) * arch.dn_hd * arch.dn_hd;
        size_t qkv_dim = size_t(2 * arch.dn_key_heads * arch.dn_hd + arch.dn_val_heads * arch.dn_hd);
        for (int i = 0; i < n_dn; ++i) {
            dn_S[size_t(i)].assign(s_elems, 0.0f);
            dn_conv[size_t(i)].assign(3 * qkv_dim, 0.0f);
        }

        // Precompute RoPE table in float64 -> float32
        int half = arch.rotary_dim / 2;
        rope_cos.resize(size_t(max_ctx) * half);
        rope_sin.resize(size_t(max_ctx) * half);
        std::vector<double> inv_f(static_cast<size_t>(half));
        for (int i = 0; i < half; ++i) {
            inv_f[size_t(i)] = 1.0 / std::pow(double(arch.rope_base), double(2 * i) / double(arch.rotary_dim));
        }
        for (int p = 0; p < max_ctx; ++p) {
            for (int i = 0; i < half; ++i) {
                double ang = double(p) * inv_f[size_t(i)];
                rope_cos[size_t(p) * half + i] = float(std::cos(ang));
                rope_sin[size_t(p) * half + i] = float(std::sin(ang));
            }
        }
        buf_conv_out.resize(qkv_dim);
        last_hidden_f32.assign(size_t(arch.hidden_size), 0.0f);
        obs_win.allocate(arch.hidden_size);
        ensure_batch_scratch(32, 6);
        if (mtp.present) allocate_mtp_scratch();
    }

    void ensure_batch_scratch(int M, int M_logits) {
        size_t D = size_t(arch.hidden_size);
        size_t F = size_t(arch.intermediate_size);
        size_t O = size_t(arch.n_heads) * arch.head_dim;
        size_t qkv_max = std::max(size_t(2 * O + 2 * arch.n_kv_heads * arch.head_dim),
                                  size_t(2 * arch.dn_key_heads * arch.dn_hd + arch.dn_val_heads * arch.dn_hd));
        if (buf_h.size() < size_t(M) * D) {
            buf_h.resize(size_t(M) * D);
            buf_x.resize(size_t(M) * D);
            buf_fin.resize(size_t(M) * D);
            buf_qkv.resize(size_t(M) * qkv_max);
            buf_conv_out.resize(size_t(M) * (2 * arch.dn_key_heads * arch.dn_hd + arch.dn_val_heads * arch.dn_hd));
            buf_z.resize(size_t(M) * arch.dn_val_heads * arch.dn_hd);
            buf_ab.resize(size_t(M) * 2 * arch.dn_val_heads);
            buf_att.resize(size_t(M) * std::max(O, size_t(arch.dn_val_heads * arch.dn_hd)));
            buf_gate.resize(size_t(M) * F);
            buf_up.resize(size_t(M) * F);
        }
        if (buf_logits.size() < size_t(M_logits) * arch.vocab_size) {
            buf_logits.resize(size_t(M_logits) * arch.vocab_size);
        }
    }

    static inline void rms_norm_unit(const float *x, float *out, int n, float eps) {
        simd_rms_norm_unit(x, out, n, eps);
    }
    static inline void rms_norm_vec(const float *x, const float *w, float *out, int n, float eps) {
        simd_rms_norm_vec(x, w, out, n, eps);
    }
    static inline void rms_norm_inplace(float *x, const float *w, int n, float eps) {
        simd_rms_norm_inplace(x, w, n, eps);
    }
    static inline void l2_norm_inplace(float *x, int n, float eps, float scale) {
        simd_l2_norm_inplace(x, n, eps, scale);
    }
    inline void apply_rope_inplace(float *x, int pos) const {
        int half = arch.rotary_dim / 2;
        int p = std::max(0, std::min(pos, max_ctx - 1));
        const float *c = rope_cos.data() + size_t(p) * half;
        const float *s = rope_sin.data() + size_t(p) * half;
        int i = 0;
#if defined(CUCKOO_SIMD_AVX2)
        for (; i + 8 <= half; i += 8) {
            __m256 x1 = _mm256_loadu_ps(x + i), x2 = _mm256_loadu_ps(x + i + half);
            __m256 cv = _mm256_loadu_ps(c + i), sv = _mm256_loadu_ps(s + i);
            _mm256_storeu_ps(x + i,        _mm256_fmsub_ps(x1, cv, _mm256_mul_ps(x2, sv)));
            _mm256_storeu_ps(x + i + half, _mm256_fmadd_ps(x2, cv, _mm256_mul_ps(x1, sv)));
        }
#elif defined(CUCKOO_SIMD_NEON)
        for (; i + 4 <= half; i += 4) {
            float32x4_t x1 = vld1q_f32(x + i), x2 = vld1q_f32(x + i + half);
            float32x4_t cv = vld1q_f32(c + i), sv = vld1q_f32(s + i);
            vst1q_f32(x + i,        vfmsq_f32(vmulq_f32(x1, cv), x2, sv));
            vst1q_f32(x + i + half, vfmaq_f32(vmulq_f32(x2, cv), x1, sv));
        }
#endif
        for (; i < half; ++i) {
            float x1 = x[i], x2 = x[i + half];
            x[i]        = x1 * c[i] - x2 * s[i];
            x[i + half] = x2 * c[i] + x1 * s[i];
        }
    }
};

} // namespace cuckoo
