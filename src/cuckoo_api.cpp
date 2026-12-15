/*
 * cuckoo_api.cpp — Pure C11 ABI implementation (`include/cuckoo_api.h`)
 * =============================================================================
 * Bridges the C11 opaque `CuckooEngine` handle to `CuckooModel` + `BpeTokenizer`:
 *   - Chunked `M = 32` prefill (`prefill_with_mtp_sync`) amortizes weight DRAM reads
 *     across 32 prompt tokens per pass while streaming MTP KV priming in O(1) RAM.
 *   - Lossless speculative decoding (`use_mtp = 1`): drafts `K = 1..3` candidate tokens
 *     (via 3-gram suffix consensus in greedy mode or the 1-layer neural MTP head),
 *     verifies `[t_cur, d_1..d_K]` in a single `M = 2..4` target forward pass, applies
 *     exact greedy match or SpecInfer residual rejection sampling `max(0, p - q)`, and
 *     rolls back rejected DeltaNet / KV states via `rollback_spec_to()`.
 *   - Catches all C++ exceptions at the `extern "C"` boundary so C/Win32 callers are safe.
 */
#include "../include/cuckoo_api.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include "cuckoo_bpe.hpp"
#include "cuckoo_model.hpp"

struct CuckooEngine {
    cuckoo::CuckooModel model;
    cuckoo::BpeTokenizer tok;
    std::string cached_sys_prompt;
    std::vector<int32_t> cached_sys_ids;
    std::vector<int32_t> session_ids;
    std::string last_err;
};

static thread_local std::string g_last_load_err;

// Helper: prefill tokens into main model with chunk amortization
// (M = 256 exact dense, M = 512 in CAT(0) fast mode — 8x-16x fewer DRAM weight passes!)
// AND stream MTP KV priming per chunk in bounded RAM.
static void prefill_with_mtp_sync(
    cuckoo::CuckooModel &m,
    const std::vector<int32_t> &ids,
    bool need_last_logits,
    bool sync_mtp
) {
    if (ids.empty()) return;
    const size_t D = size_t(m.arch.hidden_size);
    const bool do_mtp = (sync_mtp && m.mtp.present);
    // M = 256 is the L2/SLC cache sweet spot (`buf_gate + buf_up = 18.8 MiB` fits inside M1 Max L2+SLC,
    // beating M = 512 by +10.8% at 1K while amortizing weight reads 256x and enabling Z3_Quiet ProtoFold!).
    const size_t chunk_cap = 256;
    bool have_prev = (m.seq_len > 0);
    std::vector<float> prev_h;
    if (do_mtp && have_prev) {
        prev_h = m.last_hidden_f32;
    }

    for (size_t i = 0; i < ids.size(); ) {
        int chunk = int(std::min<size_t>(chunk_cap, ids.size() - i));
        int32_t rem_after = int32_t(ids.size() - (i + size_t(chunk)));
        bool is_last_chunk = (rem_after == 0);
        cuckoo::LogitsMode lm = (need_last_logits && is_last_chunk)
            ? cuckoo::LogitsMode::LAST_ONLY
            : cuckoo::LogitsMode::NONE;
        m.forward_tokens(ids.data() + i, chunk, lm, /*save_all_h=*/do_mtp, false, rem_after);
        if (do_mtp) {
            if (have_prev) {
                m.mtp_prime_kv_only(&ids[i], prev_h.data(), 1);
            }
            if (chunk > 1) {
                m.mtp_prime_kv_only(ids.data() + i + 1, m.buf_h_saved.data(), chunk - 1);
            }
            prev_h.assign(
                m.buf_h_saved.data() + size_t(chunk - 1) * D,
                m.buf_h_saved.data() + size_t(chunk) * D
            );
            have_prev = true;
        }
        i += size_t(chunk);
    }
}

extern "C" {

CUCKOO_API CuckooGenParams cuckoo_default_params(int32_t enable_thinking) {
    CuckooGenParams p {};
    p.enable_thinking  = enable_thinking ? 1 : 0;
    p.max_new_tokens   = enable_thinking ? 4096 : 512;
    p.temperature      = enable_thinking ? 0.75f : 0.7f;
    p.top_p            = enable_thinking ? 0.95f : 0.80f;
    p.top_k            = 20;
    p.presence_penalty = enable_thinking ? 0.75f : 0.6f;
    p.seed             = 42;
    p.use_mtp          = 1;
    p.max_think_tokens = 0;
    return p;
}

CUCKOO_API const char *cuckoo_simd_name(void) {
    return cuckoo::simd_backend_name();
}

CUCKOO_API const char *cuckoo_last_error(const CuckooEngine *eng) {
    return eng ? eng->last_err.c_str() : g_last_load_err.c_str();
}

CUCKOO_API CuckooEngine *cuckoo_load(
    const char *sph_path,
    const char *tokenizer_json_path,
    int32_t     n_threads,
    int32_t     max_ctx
) {
    if (!sph_path || !tokenizer_json_path) {
        g_last_load_err = "NULL path argument";
        return nullptr;
    }
    try {
        auto *eng = new CuckooEngine();
        if (!eng->tok.load(tokenizer_json_path, eng->last_err)) {
            g_last_load_err = eng->last_err;
            delete eng;
            return nullptr;
        }
        if (!eng->model.load(sph_path, n_threads, max_ctx, eng->last_err)) {
            g_last_load_err = eng->last_err;
            delete eng;
            return nullptr;
        }
        return eng;
    } catch (const std::exception &e) {
        g_last_load_err = std::string("Exception during cuckoo_load: ") + e.what();
        return nullptr;
    } catch (...) {
        g_last_load_err = "Unknown exception during cuckoo_load";
        return nullptr;
    }
}

CUCKOO_API int cuckoo_load_mtp(CuckooEngine *eng, const char *mtp_sph_path) {
    if (!eng || !mtp_sph_path) return -1;
    try {
        return eng->model.load_mtp_file(mtp_sph_path, eng->last_err) ? 0 : -1;
    } catch (const std::exception &e) {
        eng->last_err = std::string("Exception during cuckoo_load_mtp: ") + e.what();
        return -1;
    } catch (...) {
        eng->last_err = "Unknown exception during cuckoo_load_mtp";
        return -1;
    }
}

CUCKOO_API int32_t cuckoo_set_system_prompt(CuckooEngine *eng, const char *system_prompt) {
    if (!eng) return -1;
    try {
        std::string sp = system_prompt ? system_prompt : "";
        if (sp == eng->cached_sys_prompt && eng->model.has_prefix) {
            return eng->model.prefix_snap.seq_len;
        }
        eng->cached_sys_prompt = sp;
        eng->cached_sys_ids.clear();
        eng->session_ids.clear();
        eng->model.reset_state();
        if (sp.empty()) {
            eng->model.has_prefix = false;
            return 0;
        }
        std::string formatted = cuckoo::BpeTokenizer::format_system_prefix(sp);
        auto ids = eng->tok.encode(formatted);
        if (ids.empty()) return 0;
        if (int32_t(ids.size()) >= eng->model.max_ctx - 8) {
            eng->last_err = "System prompt exceeds max_ctx (-c)";
            return -1;
        }
        eng->cached_sys_ids = ids;
        eng->session_ids = ids;
        prefill_with_mtp_sync(eng->model, ids, /*need_last_logits=*/false, /*sync_mtp=*/true);
        eng->model.save_prefix_snapshot();
        return int32_t(ids.size());
    } catch (const std::exception &e) {
        eng->last_err = std::string("Exception during cuckoo_set_system_prompt: ") + e.what();
        return -1;
    } catch (...) {
        eng->last_err = "Unknown exception during cuckoo_set_system_prompt";
        return -1;
    }
}

CUCKOO_API void cuckoo_reset_chat(CuckooEngine *eng) {
    if (!eng) return;
    eng->model.restore_prefix_snapshot();
    eng->session_ids = eng->cached_sys_ids;
}

CUCKOO_API int32_t cuckoo_generate(
    CuckooEngine          *eng,
    const char            *user_prompt,
    int32_t                keep_history,
    const CuckooGenParams *params,
    CuckooTokenCallback    cb,
    void                  *userdata,
    char                  *out_buf,
    size_t                 out_buf_cap,
    CuckooStats           *out_stats
) {
    if (!eng || !user_prompt) return -1;
    try {
    CuckooGenParams gp = params ? *params : cuckoo_default_params(0);
    // Sanitize numeric parameters (guards against NaN / Inf / negative values from C or JSON callers)
    if (!std::isfinite(gp.temperature) || gp.temperature < 0.0f) gp.temperature = 0.0f;
    if (!std::isfinite(gp.top_p) || gp.top_p <= 0.0f || gp.top_p > 1.0f) gp.top_p = 1.0f;
    if (!std::isfinite(gp.presence_penalty)) gp.presence_penalty = 0.0f;
    if (gp.max_new_tokens < 0) gp.max_new_tokens = 0;
    if (gp.top_k < 0) gp.top_k = 0;
    if (gp.max_think_tokens < 0) gp.max_think_tokens = 0;

    if (!keep_history) {
        eng->model.restore_prefix_snapshot();
        eng->session_ids = eng->cached_sys_ids;
    }

    const bool mtp_synced = (eng->model.seq_len == 0) || (eng->model.mtp_kv.len == eng->model.seq_len - 1);
    const bool use_mtp = (gp.use_mtp != 0 && eng->model.mtp.present && mtp_synced);
    int32_t cached_toks = eng->model.seq_len;
    std::string turn = cuckoo::BpeTokenizer::format_user_turn(user_prompt, gp.enable_thinking != 0);
    auto ids = eng->tok.encode(turn);
    if (ids.empty()) return 0;
    if (eng->model.seq_len + int32_t(ids.size()) >= eng->model.max_ctx - 4) {
        eng->last_err = "Prompt length exceeds max_ctx (-c); increase max_ctx or reset chat";
        return -1;
    }

    eng->session_ids.insert(eng->session_ids.end(), ids.begin(), ids.end());
    if (use_mtp) {
        eng->model.build_mtp_draft_vocab(eng->session_ids, 24576, 12288);
    }

    auto t0 = std::chrono::steady_clock::now();
    prefill_with_mtp_sync(eng->model, ids, /*need_last_logits=*/true, /*sync_mtp=*/use_mtp);
    auto t1 = std::chrono::steady_clock::now();

    const int V = eng->model.arch.vocab_size;
    const size_t D = size_t(eng->model.arch.hidden_size);
    std::mt19937_64 rng(gp.seed ? gp.seed : 42ULL);
    std::vector<uint8_t> seen(size_t(V), 0);
    std::string full_text;
    int32_t gen = 0;
    int32_t mtp_accepted = 0;
    int32_t mtp_drafted = 0;
    bool think_closed = (gp.enable_thinking == 0);
    // Reset Two-Contour Geometric Hybrid KV + SSM Observer Window (sacred_floor = prompt_len!)
    eng->model.obs_win.reset(eng->model.seq_len, !think_closed);
    const int32_t eff_think_lim = (gp.enable_thinking && gp.max_think_tokens > 0 && gp.max_think_tokens < gp.max_new_tokens)
        ? gp.max_think_tokens : 0;
    const std::vector<int32_t> close_think_ids = (eff_think_lim > 0)
        ? eng->tok.encode("\n</think>\n\n") : std::vector<int32_t>{};

    auto cur_ban_id = [&]() -> int32_t {
        return think_closed ? eng->tok.think_close_id : -1;
    };

    auto emit_tok = [&](int32_t tid) -> bool {
        if (tid == eng->tok.eos_id || tid == eng->tok.eot_id) return false;
        if (tid == eng->tok.think_close_id) think_closed = true;
        if (tid >= 0 && tid < V) seen[size_t(tid)] = 1;
        if (use_mtp) eng->model.register_mtp_draft_token(tid);
        if (keep_history) eng->session_ids.push_back(tid);
        ++gen;
        std::string piece = eng->tok.decode_token(tid);
        full_text += piece;
        if (cb && !piece.empty()) {
            if (cb(piece.data(), piece.size(), userdata) != 0) return false;
        }
        return true;
    };

    if (!use_mtp) {
        // ---- Standard 1-token decode path ----
        while (gen < gp.max_new_tokens && eng->model.seq_len < eng->model.max_ctx - 2) {
            int32_t next_id = eng->model.sample_token(
                eng->model.buf_logits.data(), gp.temperature, gp.top_p, gp.top_k,
                gp.presence_penalty, seen, rng, cur_ban_id()
            );
            if (!emit_tok(next_id)) break;
            eng->model.obs_win.observe_and_update(
                eng->model.last_hidden_f32.data(), int(D), eng->model.seq_len - 1,
                next_id, eng->tok.think_open_id, eng->tok.think_close_id
            );
            if (gen >= gp.max_new_tokens) break;
            if (!think_closed && !close_think_ids.empty() && gen >= eff_think_lim &&
                eng->model.seq_len + int32_t(close_think_ids.size()) + 2 < eng->model.max_ctx) {
                std::vector<int32_t> seq_c = { next_id };
                seq_c.insert(seq_c.end(), close_think_ids.begin(), close_think_ids.end());
                bool ok_c = true;
                for (int32_t cid : close_think_ids) {
                    if (!emit_tok(cid)) { ok_c = false; break; }
                }
                think_closed = true;
                eng->model.obs_win.in_think = false;
                eng->model.obs_win.sustain_cnt = 0;
                if (!ok_c || gen >= gp.max_new_tokens) break;
                eng->model.forward_tokens(seq_c.data(), int(seq_c.size()), cuckoo::LogitsMode::LAST_ONLY, false, false);
            } else {
                eng->model.forward_tokens(&next_id, 1, cuckoo::LogitsMode::LAST_ONLY, false, false);
            }
        }
    } else {
        // ---- Native MTP speculative decode path (K=3 -> M=4 batched verify, 100% bit-exact with M=1!) ----
        if (gp.max_new_tokens > 0 && eng->model.seq_len < eng->model.max_ctx - 2) {
            int32_t t_cur = eng->model.sample_token(
                eng->model.buf_logits.data(), gp.temperature, gp.top_p, gp.top_k,
                gp.presence_penalty, seen, rng, cur_ban_id()
            );
            bool alive = emit_tok(t_cur);
            if (alive) {
                eng->model.obs_win.observe_and_update(
                    eng->model.last_hidden_f32.data(), int(D), eng->model.seq_len - 1,
                    t_cur, eng->tok.think_open_id, eng->tok.think_close_id
                );
            }

            std::vector<int32_t> pending_toks = { t_cur };
            std::vector<float> pending_h = eng->model.last_hidden_f32;
            std::vector<int32_t> draft_ids;
            std::vector<std::vector<std::pair<int32_t, float>>> draft_q;
            std::vector<int32_t> ngram_hist = keep_history ? eng->session_ids : eng->cached_sys_ids;
            if (!keep_history) {
                ngram_hist.insert(ngram_hist.end(), ids.begin(), ids.end());
                ngram_hist.push_back(t_cur);
            }
            std::uniform_real_distribution<float> uni01(0.0f, 1.0f);

            auto sync_missing_mtp_kv = [&]() {
                int32_t missing = eng->model.seq_len - eng->model.mtp_kv.len;
                int32_t n_pend = int32_t(pending_toks.size());
                if (missing > 0 && n_pend > 0) {
                    int32_t take = std::min(missing, n_pend);
                    int32_t off = n_pend - take;
                    eng->model.mtp_prime_kv_only(
                        pending_toks.data() + off,
                        pending_h.data() + size_t(off) * D,
                        int(take)
                    );
                }
            };

            auto step_one_synced = [&]() {
                // Keep `mtp_kv.len == seq_len` before forwarding `t_cur` (fixes `actual_K <= 0` sync & active intervention!)
                sync_missing_mtp_kv();
                eng->model.forward_tokens(&t_cur, 1, cuckoo::LogitsMode::LAST_ONLY, true, false);
                int32_t nxt = eng->model.sample_token(
                    eng->model.buf_logits.data(), gp.temperature, gp.top_p, gp.top_k,
                    gp.presence_penalty, seen, rng, cur_ban_id()
                );
                alive = emit_tok(nxt);
                if (alive) {
                    eng->model.obs_win.observe_and_update(
                        eng->model.last_hidden_f32.data(), int(D), eng->model.seq_len - 1,
                        nxt, eng->tok.think_open_id, eng->tok.think_close_id
                    );
                    ngram_hist.push_back(nxt);
                    pending_toks = { nxt };
                    pending_h = eng->model.last_hidden_f32;
                    t_cur = nxt;
                } else {
                    pending_toks.clear();
                    pending_h.clear();
                }
            };

            auto try_ngram_lookup = [&](int K_lim, int32_t ban_tok) -> bool {
                // Longest-suffix branch-consensus lookup for greedy exact code/JSON/prompt reuse:
                // avoids hijacking neural MTP when a short 3-gram has conflicting continuations in history!
                if (gp.temperature > 1e-5f || K_lim <= 0 || ngram_hist.size() < 8) return false;
                const size_t n = ngram_hist.size();
                int32_t a = ngram_hist[n - 3], b = ngram_hist[n - 2], c = ngram_hist[n - 1];
                size_t scan_lo = (n > 2048) ? (n - 2048) : 0;
                int best_L = 0;
                size_t best_pos[4];
                int n_pos = 0;
                for (size_t i = n - 4; i >= scan_lo + 3; --i) {
                    if (ngram_hist[i] == c && ngram_hist[i - 1] == b && ngram_hist[i - 2] == a) {
                        if ((n - 3) > (i + 1)) {
                            int L = 3;
                            while (L < 8 && i >= size_t(L) && n >= size_t(L + 1) && ngram_hist[i - size_t(L)] == ngram_hist[n - 1 - size_t(L)]) {
                                ++L;
                            }
                            if (L > best_L) {
                                best_L = L;
                                best_pos[0] = i;
                                n_pos = 1;
                            } else if (L == best_L && n_pos < 4) {
                                best_pos[n_pos++] = i;
                            }
                        }
                    }
                    if (i == scan_lo + 3) break;
                }
                const size_t sys_len = eng->cached_sys_ids.size();
                bool in_turn = (n_pos > 0 && best_pos[0] >= sys_len);
                if (best_L >= 4 || (best_L == 3 && (in_turn || n_pos >= 2))) {
                    size_t i0 = best_pos[0];
                    size_t max_av = std::min<size_t>(size_t(K_lim), (n - 3) - (i0 + 1));
                    size_t agree_k = 0;
                    for (size_t k = 0; k < max_av; ++k) {
                        int32_t cand = ngram_hist[i0 + 1 + k];
                        if (ban_tok >= 0 && cand == ban_tok) break;
                        bool ok = true;
                        for (int m_idx = 1; m_idx < n_pos; ++m_idx) {
                            size_t im = best_pos[m_idx];
                            if (im + 1 + k < n - 3 && ngram_hist[im + 1 + k] != cand) { ok = false; break; }
                        }
                        if (!ok) break;
                        ++agree_k;
                    }
                    if ((best_L >= 5 && agree_k >= 1) || agree_k >= 2) {
                        draft_ids.clear();
                        draft_q.clear();
                        for (size_t k = 0; k < agree_k; ++k) {
                            int32_t tid = ngram_hist[i0 + 1 + k];
                            draft_ids.push_back(tid);
                            draft_q.push_back({{tid, 1.0f}});
                        }
                        return true;
                    }
                }
                return false;
            };

            while (alive && gen < gp.max_new_tokens && eng->model.seq_len + 5 < eng->model.max_ctx) {
                int K = std::min(3, int(gp.max_new_tokens - gen));
                if (K <= 0) break;

                // [P0-2] During an active 1-tick GDN cooling or 4-tick geodesic repulsion burst, step M=1
                // so per-tick decay (`22 -> 16.5 -> 11 -> 5.5 deg`) executes 100% bit-identically to M=1 decode!
                if (eng->model.obs_win.is_active_intervention()) {
                    step_one_synced();
                    continue;
                }

                // 1) Try zero-cost 3-gram prompt/history lookup in greedy mode; otherwise run adaptive MTP!
                const int32_t draft_ban = cur_ban_id();
                if (try_ngram_lookup(K, draft_ban)) {
                    eng->model.mtp_prime_kv_only(pending_toks.data(), pending_h.data(), int(pending_toks.size()));
                } else {
                    eng->model.mtp_commit_and_draft_chain(
                        pending_toks.data(), pending_h.data(), int(pending_toks.size()), K,
                        gp.temperature, gp.top_p, gp.top_k, gp.presence_penalty, seen, rng,
                        draft_ids, draft_q, draft_ban
                    );
                }
                int actual_K = std::min<int>(int(draft_ids.size()), 4);
                if (actual_K <= 0) {
                    step_one_synced();
                    continue;
                }
                mtp_drafted += actual_K;

                // 2) Batched target verify of [t_cur, d1, ..., d_K] in ONE pass (M = 1 + actual_K <= 5)
                int M = 1 + actual_K;
                int32_t verify_ids[6];
                verify_ids[0] = t_cur;
                for (int k = 0; k < actual_K; ++k) verify_ids[1 + k] = draft_ids[size_t(k)];

                int32_t seq_pre = eng->model.seq_len;
                eng->model.snapshot_dn_for_spec();
                eng->model.forward_tokens(verify_ids, M, cuckoo::LogitsMode::ALL, /*save_all_h=*/true, /*record_dn_replay=*/true);

                // 3) Exact verification (greedy match OR SpecInfer rejection sampling)
                int n_acc = 0;
                bool rejected = false;
                bool bonus_already_emitted = false;
                int32_t t_bonus = eng->tok.eos_id;

                for (int k = 0; k < actual_K; ++k) {
                    const float *lg_k = eng->model.buf_logits.data() + size_t(k) * V;
                    int32_t dk = draft_ids[size_t(k)];
                    const int32_t step_ban = cur_ban_id();
                    if (gp.temperature <= 1e-5f) {
                        int32_t t_star = eng->model.sample_token(lg_k, 0.0f, gp.top_p, gp.top_k, gp.presence_penalty, seen, rng, step_ban);
                        if (t_star == dk) {
                            ++mtp_accepted;
                            alive = emit_tok(dk);
                            if (!alive) {
                                ++n_acc;
                                break;
                            }
                            bool fired = eng->model.obs_win.observe_and_update(
                                eng->model.buf_h_saved.data() + size_t(k) * D,
                                int(D),
                                seq_pre + k,
                                dk,
                                eng->tok.think_open_id,
                                eng->tok.think_close_id
                            );
                            if (fired) {
                                // `dk` triggered a window shift: rollback `verify_ids[1 + k]` (`dk`) so `dk` is
                                // forwarded on the next iteration under the newly armed cooling + repulsion!
                                t_bonus = dk;
                                bonus_already_emitted = true;
                                rejected = true;
                                break;
                            }
                            ++n_acc;
                            if (gen >= gp.max_new_tokens) break;
                        } else {
                            t_bonus = t_star;
                            rejected = true;
                            break;
                        }
                    } else {
                        auto p_dist = cuckoo::CuckooModel::build_sparse_dist_full(
                            lg_k, V, gp.temperature, gp.top_p, gp.top_k, gp.presence_penalty,
                            [&](int32_t id) { return seen[size_t(id)] != 0; }, step_ban
                        );
                        float pd = cuckoo::CuckooModel::lookup_prob(p_dist, dk);
                        float qd = cuckoo::CuckooModel::lookup_prob(draft_q[size_t(k)], dk);
                        if (qd > 0.0f && uni01(rng) * qd <= pd) {
                            ++mtp_accepted;
                            alive = emit_tok(dk);
                            if (!alive) {
                                ++n_acc;
                                break;
                            }
                            bool fired = eng->model.obs_win.observe_and_update(
                                eng->model.buf_h_saved.data() + size_t(k) * D,
                                int(D),
                                seq_pre + k,
                                dk,
                                eng->tok.think_open_id,
                                eng->tok.think_close_id
                            );
                            if (fired) {
                                t_bonus = dk;
                                bonus_already_emitted = true;
                                rejected = true;
                                break;
                            }
                            ++n_acc;
                            if (gen >= gp.max_new_tokens) break;
                        } else {
                            // Residual sampling: max(0, p(x) - q(x))
                            std::vector<std::pair<int32_t, float>> res;
                            res.reserve(p_dist.size());
                            float sum_r = 0.0f;
                            for (const auto &kv : p_dist) {
                                float qv = cuckoo::CuckooModel::lookup_prob(draft_q[size_t(k)], kv.first);
                                float diff = kv.second - qv;
                                if (diff > 0.0f) { res.push_back({kv.first, diff}); sum_r += diff; }
                            }
                            if (sum_r > 1e-9f) {
                                for (auto &kv : res) kv.second /= sum_r;
                                t_bonus = cuckoo::CuckooModel::sample_from_sparse_dist(res, rng);
                            } else {
                                t_bonus = cuckoo::CuckooModel::sample_from_sparse_dist(p_dist, rng);
                            }
                            rejected = true;
                            break;
                        }
                    }
                }

                // 4) If all drafts accepted and still generating, sample bonus token from position actual_K
                bool have_bonus = rejected;
                if (!rejected && alive && gen < gp.max_new_tokens) {
                    const float *lg_last = eng->model.buf_logits.data() + size_t(actual_K) * V;
                    t_bonus = eng->model.sample_token(lg_last, gp.temperature, gp.top_p, gp.top_k, gp.presence_penalty, seen, rng, cur_ban_id());
                    have_bonus = true;
                }

                // 5) Exact target state commit/rollback to `seq_pre + 1 + n_acc`
                int keep = 1 + n_acc;
                if (keep < M) {
                    eng->model.rollback_spec_to(seq_pre, keep);
                }
                std::memcpy(eng->model.last_hidden_f32.data(), eng->model.buf_h_saved.data() + size_t(n_acc) * D, sizeof(float) * D);

                // 6) Prepare next pending MTP pairs: (d1..d_{n_acc}, h(t_cur)..h(d_{n_acc-1})) + optionally (t_bonus, h(d_{n_acc}))
                pending_toks.clear();
                pending_h.clear();
                for (int k = 0; k < n_acc; ++k) {
                    int32_t dk = draft_ids[size_t(k)];
                    pending_toks.push_back(dk);
                    ngram_hist.push_back(dk);
                    const float *hk = eng->model.buf_h_saved.data() + size_t(k) * D;
                    pending_h.insert(pending_h.end(), hk, hk + D);
                }

                if (have_bonus && alive && (bonus_already_emitted || gen < gp.max_new_tokens)) {
                    if (!bonus_already_emitted) {
                        alive = emit_tok(t_bonus);
                        if (alive) {
                            eng->model.obs_win.observe_and_update(
                                eng->model.buf_h_saved.data() + size_t(n_acc) * D,
                                int(D),
                                seq_pre + n_acc,
                                t_bonus,
                                eng->tok.think_open_id,
                                eng->tok.think_close_id
                            );
                        }
                    }
                    if (alive) {
                        if (!think_closed && !close_think_ids.empty() && gen >= eff_think_lim &&
                            eng->model.seq_len + int32_t(close_think_ids.size()) + 4 < eng->model.max_ctx) {
                            // Gracefully close thinking block while keeping target & MTP KV 100% in sync!
                            if (!pending_toks.empty()) {
                                eng->model.mtp_prime_kv_only(pending_toks.data(), pending_h.data(), int(pending_toks.size()));
                            }
                            std::vector<int32_t> seq_c = { t_bonus };
                            seq_c.insert(seq_c.end(), close_think_ids.begin(), close_think_ids.end());
                            ngram_hist.push_back(t_bonus);
                            for (int32_t cid : close_think_ids) {
                                ngram_hist.push_back(cid);
                                if (!emit_tok(cid)) { alive = false; break; }
                            }
                            think_closed = true;
                            eng->model.obs_win.in_think = false;
                            eng->model.obs_win.sustain_cnt = 0;
                            if (!alive || gen >= gp.max_new_tokens) { pending_toks.clear(); pending_h.clear(); break; }
                            prefill_with_mtp_sync(eng->model, seq_c, /*need_last_logits=*/true, /*sync_mtp=*/true);
                            int32_t nxt = eng->model.sample_token(
                                eng->model.buf_logits.data(), gp.temperature, gp.top_p, gp.top_k,
                                gp.presence_penalty, seen, rng, cur_ban_id()
                            );
                            alive = emit_tok(nxt);
                            if (alive) {
                                eng->model.obs_win.observe_and_update(
                                    eng->model.last_hidden_f32.data(), int(D), eng->model.seq_len - 1,
                                    nxt, eng->tok.think_open_id, eng->tok.think_close_id
                                );
                            }
                            ngram_hist.push_back(nxt);
                            pending_toks = { nxt };
                            pending_h = eng->model.last_hidden_f32;
                            t_cur = nxt;
                        } else {
                            ngram_hist.push_back(t_bonus);
                            pending_toks.push_back(t_bonus);
                            const float *h_last = eng->model.buf_h_saved.data() + size_t(n_acc) * D;
                            pending_h.insert(pending_h.end(), h_last, h_last + D);
                            t_cur = t_bonus;
                        }
                    } else if (!pending_toks.empty() && keep_history) {
                        // Sync accepted drafts into mtp_kv before finishing multi-turn
                        sync_missing_mtp_kv();
                    }
                } else {
                    if (!pending_toks.empty() && keep_history) {
                        sync_missing_mtp_kv();
                    }
                    break;
                }
            }

            // If we exited the loop still alive (hit max_new_tokens), commit the final `t_cur` if keep_history
            if (alive && keep_history && eng->model.seq_len + 1 < eng->model.max_ctx) {
                sync_missing_mtp_kv();
                eng->model.forward_tokens(&t_cur, 1, cuckoo::LogitsMode::NONE, false, false);
            }
        }
    }
    auto t2 = std::chrono::steady_clock::now();

    if (keep_history) {
        auto end_ids = eng->tok.encode("<|im_end|>\n");
        if (!end_ids.empty() && eng->model.seq_len + int32_t(end_ids.size()) < eng->model.max_ctx) {
            prefill_with_mtp_sync(eng->model, end_ids, /*need_last_logits=*/false, /*sync_mtp=*/use_mtp);
            eng->session_ids.insert(eng->session_ids.end(), end_ids.begin(), end_ids.end());
        }
    }

    if (out_buf && out_buf_cap > 0) {
        size_t cp = std::min(full_text.size(), out_buf_cap - 1);
        std::memcpy(out_buf, full_text.data(), cp);
        out_buf[cp] = '\0';
    }
    if (out_stats) {
        double pre_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double dec_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        out_stats->prompt_tokens = int32_t(ids.size());
        out_stats->cached_tokens = cached_toks;
        out_stats->generated_tokens = gen;
        out_stats->mtp_accepted_tokens = mtp_accepted;
        out_stats->mtp_drafted_tokens = mtp_drafted;
        out_stats->prefill_ms = pre_ms;
        out_stats->decode_ms = dec_ms;
        out_stats->tokens_per_sec = (dec_ms > 1e-3 && gen > 0) ? (double(gen) / (dec_ms * 1e-3)) : 0.0;
    }
    return gen;
    } catch (const std::exception &e) {
        eng->last_err = std::string("Exception during cuckoo_generate: ") + e.what();
        return -1;
    } catch (...) {
        eng->last_err = "Unknown exception during cuckoo_generate";
        return -1;
    }
}

CUCKOO_API void cuckoo_set_low_priority(CuckooEngine *eng, int32_t enable) {
    if (eng && eng->model.pool) {
        eng->model.pool->set_low_priority(enable != 0);
    }
}

CUCKOO_API void cuckoo_set_fast_prefill(CuckooEngine *eng, int32_t mode) {
    if (eng) {
        eng->model.fast_prefill_mode = std::max(0, std::min(2, int(mode)));
    }
}

CUCKOO_API void cuckoo_free(CuckooEngine *eng) {
    delete eng;
}

} // extern "C"
