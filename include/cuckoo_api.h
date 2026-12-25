/*
 * cuckoo_api.h — Pure C11 Embeddable Runtime ABI for qwen35-Cuckoo-cpu
 * =============================================================================
 * Zero external dependencies. Drop directly into C11 / Win32 / DirectX 12 games
 * or link statically (`cuckoo_core.lib` / `libcuckoo_core.a`) or dynamically
 * (`cuckoo.dll` / `libcuckoo.dylib` / `libcuckoo.so`) on Windows, macOS, Linux.
 *
 * Lifecycle & Thread-Safety Contract:
 *   1) Create an engine once via `cuckoo_load()` (memory-maps weights read-only
 *      and spawns an internal worker thread pool of `n_threads` threads).
 *   2) Optionally pin a system prompt via `cuckoo_set_system_prompt()` so its
 *      KV and recurrent states are snapshotted once and reused across turns.
 *   3) Call `cuckoo_generate()` for single-turn (`keep_history = 0`) or
 *      multi-turn (`keep_history = 1`) generation; stream UTF-8 pieces via `cb`.
 *   4) Destroy with `cuckoo_free()`.
 *   Note: A single `CuckooEngine*` holds mutable recurrent/KV state and must not
 *   be called concurrently from multiple host threads without external locking.
 *   `cuckoo_last_error(NULL)` uses thread-local storage and is thread-safe.
 *
 * Typical C11 game loop integration:
 *   CuckooEngine *eng = cuckoo_load("qwen35-4b-cuckoo-v2-s63.sph",
 *                                   "tokenizer.json", 4, 8192);
 *   cuckoo_set_system_prompt(eng, "You are an embedded game assistant...");
 *   cuckoo_generate(eng, "Spawn guard at (12, 0, -4)", 0, &params, my_cb, ud, NULL, 0, NULL);
 *   cuckoo_free(eng);
 */
#ifndef CUCKOO_API_H
#define CUCKOO_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(CUCKOO_SHARED)
#  ifdef CUCKOO_BUILD_DLL
#    define CUCKOO_API __declspec(dllexport)
#  else
#    define CUCKOO_API __declspec(dllimport)
#  endif
#else
#  define CUCKOO_API
#endif

typedef struct CuckooEngine CuckooEngine;

typedef struct CuckooGenParams {
    int32_t max_new_tokens;     /* e.g. 256 for fast tool calls, 2048 for C/DX12 */
    int32_t enable_thinking;    /* 0 = instant no_think mode, 1 = reasoning mode */
    float   temperature;        /* 0.0 = greedy; default 0.7 (no_think) / 0.6 (think) */
    float   top_p;              /* e.g. 0.80 (no_think) / 0.95 (think) */
    int32_t top_k;              /* e.g. 20 */
    float   presence_penalty;   /* default 0.6 (no_think, C11-safe) / 1.0 (think, anti-loop) */
    uint64_t seed;              /* PRNG seed for reproducible sampling */
    int32_t use_mtp;            /* 1 = use draft MTP head if present in model */
    int32_t max_think_tokens;   /* Optional thinking token cap (0 = unlimited; e.g. 1024 for bounded CPU latency) */
} CuckooGenParams;

typedef struct CuckooStats {
    int32_t prompt_tokens;
    int32_t cached_tokens;
    int32_t generated_tokens;
    int32_t mtp_accepted_tokens;
    int32_t mtp_drafted_tokens;
    double  prefill_ms;
    double  decode_ms;
    double  tokens_per_sec;
} CuckooStats;

/* Streaming callback invoked for each decoded UTF-8 piece.
 * Return 0 to continue generation, non-zero to abort early (e.g. game frame budget). */
typedef int (*CuckooTokenCallback)(const char *utf8_piece, size_t len, void *userdata);

/* Return sensible defaults (enable_thinking=0 => fast instant mode, 1 => reasoning mode). */
CUCKOO_API CuckooGenParams cuckoo_default_params(int32_t enable_thinking);

/* Load model weights (.sph) and standard HuggingFace tokenizer.json.
 * n_threads <= 0 auto-selects physical cores (clamped sensibly).
 * max_ctx <= 0 defaults to 8192 tokens (low RAM footprint for 16 GB systems). */
CUCKOO_API CuckooEngine *cuckoo_load(
    const char *sph_path,
    const char *tokenizer_json_path,
    int32_t     n_threads,
    int32_t     max_ctx
);

/* Load optional separate MTP draft weights if not embedded in main .sph. Returns 0 on success. */
CUCKOO_API int cuckoo_load_mtp(CuckooEngine *eng, const char *mtp_sph_path);

/* Pre-evaluate and pin a system prompt in KV/recurrent cache so subsequent turns
 * skip re-reading the system prompt. Returns number of cached tokens, or < 0 on error. */
CUCKOO_API int32_t cuckoo_set_system_prompt(CuckooEngine *eng, const char *system_prompt);

/* Clear conversation history while keeping the pinned system prompt cache intact. */
CUCKOO_API void cuckoo_reset_chat(CuckooEngine *eng);

/* Generate a single assistant reply for `user_prompt` (appending to or resetting chat
 * depending on `keep_history`: 0 = stateless single turn from pinned system prompt,
 * 1 = multi-turn chat). If `out_buf` is non-NULL, writes NUL-terminated UTF-8 reply.
 * Returns generated token count, or < 0 on error. */
CUCKOO_API int32_t cuckoo_generate(
    CuckooEngine        *eng,
    const char          *user_prompt,
    int32_t              keep_history,
    const CuckooGenParams *params,
    CuckooTokenCallback  cb,
    void                *userdata,
    char                *out_buf,
    size_t               out_buf_cap,
    CuckooStats         *out_stats
);

/* Lower worker thread priority and spin budget so an active 60 FPS game loop
 * (Win32 / DirectX 12) stays smooth while AI runs in the background. */
CUCKOO_API void cuckoo_set_low_priority(CuckooEngine *eng, int32_t enable);

/* Configure CAT(0) long-context acceleration mode:
 *   0 = Strict dense (M=256 amortized prefill, 0.000% exact dense attention at all lengths)
 *   1 = CAT(0) 1-Pole Q8 + tail_guard=64 (default: bit-exact dense <= 1.4K, sublinear CAT(0) O(1) > 1.5K)
 *   2 = CAT(0) Turbo (+ seam-locked strict-cosine 1-NN ProtoFold in quiet upper layers) */
CUCKOO_API void cuckoo_set_fast_prefill(CuckooEngine *eng, int32_t mode);

/* Return last error message for this engine (or global load error if eng == NULL). */
CUCKOO_API const char *cuckoo_last_error(const CuckooEngine *eng);

/* Return active SIMD backend name ("AVX2+FMA", "ARM64-NEON", or "SCALAR"). */
CUCKOO_API const char *cuckoo_simd_name(void);

/* Free all model memory and unmap files. */
CUCKOO_API void cuckoo_free(CuckooEngine *eng);

#ifdef __cplusplus
}
#endif

#endif /* CUCKOO_API_H */
