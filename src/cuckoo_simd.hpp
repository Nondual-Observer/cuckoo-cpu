/*
 * cuckoo_simd.hpp — High-throughput CPU SIMD kernels & zero-dependency std::thread pool
 * =====================================================================================
 * Hardware backends (selected at compile time, single-header):
 *   - x86_64 AVX2 + FMA (+ F16C)  [Windows 11 MSVC / Linux GCC & Clang on Intel & AMD]
 *   - ARM64 NEON + FP16 (+ dotprod)[Apple Silicon / ARM64 Linux]
 *   - Portable C++17 scalar        [Reference & universal fallback]
 *
 * File organization for C++ maintainers:
 *   1) FP16 <-> FP32 conversion & OS thread QoS helpers (`fp16_to_f32`, `f32_to_fp16`)
 *   2) Low-latency hybrid spin-then-sleep `ThreadPool` (`seq_cst` wake protocol, ~0.5 us barrier)
 *   3) Vectorized `< 1 ULP` `exp`, `SiLU`, `Sigmoid`, `RMSNorm`, `L2Norm`, and planar 4-tap `Conv1d`
 *   4) Block-64 weight & activation formats:
 *        - `Q4_LUT16_G64` (34B / 64 weights): 32 packed nibble bytes + FP16 scale.
 *          Paired with `ActQ8Block64` (even/odd de-interleaved INT8 activations) so 16-entry
 *          non-uniform LUT lookup runs in 1 register instruction (`_mm256_shuffle_epi8` / `vqtbl1q_s8`)
 *          followed by hardware INT8 dot products (`_mm256_maddubs_epi16` / `vdotq_s32`).
 *        - `Q8_0_G64`     (66B / 64 weights): 64 signed INT8 weights + FP16 scale, paired with
 *          contiguous `ActQ8LinBlock64` INT8 activations.
 *        - `Q3_VQ256_G64` (26B / 64 weights): 8B sign bitmask + 16B indices into 4D codebook
 *          `vq256[256][4]` (4 KB L1-resident) + FP16 scale.
 *   5) Hybrid GQA KV-cache attention kernels (FP16 on RoPE dims `[0..63]`, INT8 on `[64..255]`,
 *      shared across 4 query heads per KV head in a single pass).
 *   6) Unified matrix-vector / small-batch matrix-matrix dispatchers (`linear_forward`,
 *      L1-tiled `linear_swiglu_forward`, `linear_multi_q4_forward`, `linear_forward_indexed`).
 *   7) Single-write column-major FP32 Gated DeltaNet state recurrence (`deltanet_step_colmajor_multi_simd`).
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "cuckoo_format.hpp"

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#elif defined(__APPLE__)
#  include <pthread/qos.h>
#  if defined(CUCKOO_USE_ACCELERATE)
#    ifndef ACCELERATE_NEW_LAPACK
#      define ACCELERATE_NEW_LAPACK 1
#    endif
#    include <Accelerate/Accelerate.h>
#  endif
#elif defined(__linux__)
#  include <sys/resource.h>
#endif

#if defined(__AVX2__)
#  include <immintrin.h>
#  define CUCKOO_SIMD_AVX2 1
#  if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512F__)
#    define CUCKOO_X86_AVX512_VNNI 1
#    define CUCKOO_X86_VNNI 1
#  elif (defined(__AVX512VNNI__) && defined(__AVX512VL__)) || (defined(__AVXVNNI__) && (defined(__clang__) || defined(_MSC_VER) || (defined(__GNUC__) && __GNUC__ >= 12)))
#    define CUCKOO_X86_VNNI 1
#  endif
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#  include <intrin.h>
#elif defined(__x86_64__) || defined(_M_X64)
#  include <emmintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#  include <arm_neon.h>
#  define CUCKOO_SIMD_NEON 1
#endif

namespace cuckoo {

inline const char *simd_backend_name() {
#if defined(CUCKOO_SIMD_AVX2)
#  if defined(CUCKOO_X86_AVX512_VNNI)
    return "AVX512-VNNI+BW+F16C";
#  elif defined(CUCKOO_X86_VNNI)
    return "AVX2+FMA+F16C+VNNI";
#  elif defined(__F16C__) || defined(_MSC_VER)
    return "AVX2+FMA+F16C";
#  else
    return "AVX2+FMA";
#  endif
#elif defined(CUCKOO_SIMD_NEON)
#  if defined(__ARM_FEATURE_DOTPROD) && defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
    return "ARM64-NEON+SDOT+AMX";
#  elif defined(__ARM_FEATURE_DOTPROD)
    return "ARM64-NEON+SDOT";
#  else
    return "ARM64-NEON";
#  endif
#else
    return "SCALAR";
#endif
}

#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
static inline void set_blas_threading_tls(bool allow_multi) {
    thread_local int cur_mode = -1;
    int want = allow_multi ? 1 : 0;
    if (cur_mode != want) {
#  if defined(BLAS_THREADING_SINGLE_THREADED)
        BLASSetThreading(allow_multi ? BLAS_THREADING_MULTI_THREADED : BLAS_THREADING_SINGLE_THREADED);
#  endif
        cur_mode = want;
    }
}
#endif

// Fast IEEE-754 binary16 -> float32 (hardware F16C on AVX2/MSVC, hardware __fp16 on ARM64!)
inline float fp16_to_f32(uint16_t h) {
#if defined(CUCKOO_SIMD_AVX2) && (defined(__F16C__) || defined(_MSC_VER))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(h))));
#elif defined(CUCKOO_SIMD_NEON) && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__))
    __fp16 f16;
    std::memcpy(&f16, &h, 2);
    return float(f16);
#else
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
#endif
}

// Portable IEEE-754 float32 -> binary16 with round-to-nearest-even and proper exponent carry
inline uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x > 0x7F800000u) return uint16_t(sign | 0x7E00u); // propagate NaN as quiet FP16 NaN
    if (abs_x >= 0x477FE000u) return uint16_t(sign | 0x7C00u); // overflow -> signed FP16 Inf
    if (abs_x < 0x38800000u) return uint16_t(sign);            // subnormal/underflow -> signed zero
    uint32_t exp = ((abs_x >> 23) & 0xFFu) - 127u + 15u;
    uint32_t mant = abs_x & 0x007FFFFFu;
    uint32_t round_bit = 0x0FFFu + ((mant >> 13) & 1u);        // round-to-nearest-even
    // Note: use `+` (not `|`) so mantissa rounding overflow carries cleanly into `exp`!
    return uint16_t(sign | ((exp << 10) + ((mant + round_bit) >> 13)));
}

static inline void cpu_relax_hint() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

static inline void set_current_thread_low_priority(bool low) {
#if defined(_WIN32)
    SetThreadPriority(GetCurrentThread(), low ? THREAD_PRIORITY_BELOW_NORMAL : THREAD_PRIORITY_NORMAL);
#elif defined(__APPLE__)
    /* QOS_CLASS_DEFAULT yields to USER_INTERACTIVE (60 FPS UI/render) without pinning to slow E-cores */
    pthread_set_qos_class_self_np(low ? QOS_CLASS_DEFAULT : QOS_CLASS_USER_INITIATED, 0);
#elif defined(__linux__)
    (void)setpriority(PRIO_PROCESS, 0, low ? 5 : 0);
#else
    (void)low;
#endif
}

// ---- Low-latency hybrid spin-barrier std::thread worker pool (zero OpenMP / DLL deps!) ----
// Spins briefly between consecutive matmuls (~0.5 us wake latency!) then sleeps when idle.
class ThreadPool {
public:
    explicit ThreadPool(int n_threads) {
        n_threads = std::max(1, n_threads);
        n_ = n_threads;
        for (int i = 1; i < n_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_seq_cst);
        }
        cv_.notify_all();
        for (auto &t : workers_) if (t.joinable()) t.join();
    }
    int num_threads() const { return n_; }

    // Game-engine friendly mode: drop worker thread priority below normal and shrink spin window
    // so an active 60 FPS Win32 / DirectX 12 render thread never experiences frame-time jitter.
    void set_low_priority(bool low) {
        low_priority_.store(low, std::memory_order_release);
        spin_limit_.store(low ? 4096 : 200000, std::memory_order_release);
    }
    bool is_low_priority() const { return low_priority_.load(std::memory_order_acquire); }

    template <typename Fn>
    void parallel_for(int total, Fn &&fn) {
        if (n_ <= 1 || total <= 1) {
            fn(0, total, 0);
            return;
        }
        int active = std::min(n_, total);
        if (active <= 1) {
            fn(0, total, 0);
            return;
        }
        struct Ctx {
            Fn *f;
            int total;
            int active;
            std::mutex exc_mu;
            std::exception_ptr exc;
        };
        Ctx ctx{ &fn, total, active, {}, nullptr };
        trampoline_ = [](void *p, int tid) {
            auto *c = static_cast<Ctx *>(p);
            int c0 = int((int64_t(c->total) * tid) / c->active);
            int c1 = int((int64_t(c->total) * (tid + 1)) / c->active);
            if (c0 < c1) {
                try {
                    (*c->f)(c0, c1, tid);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(c->exc_mu);
                    if (!c->exc) c->exc = std::current_exception();
                }
            }
        };
        ctx_ptr_ = &ctx;
        active_workers_.store(active, std::memory_order_relaxed);
        // Barrier across ALL `n_ - 1` workers so no sleeping/late worker with `tid >= active`
        // can ever straddle two consecutive `gen_` epochs when `active < n_` (e.g. M=2 -> M=4)!
        pending_.store(n_ - 1, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        // Main thread executes slice 0
        trampoline_(ctx_ptr_, 0);
        // Tight spin-wait for all sibling threads (takes < 1 us on balanced slices!)
        int spins = 0;
        while (pending_.load(std::memory_order_acquire) > 0) {
            if (++spins < 4096) cpu_relax_hint();
            else std::this_thread::yield();
        }
        if (ctx.exc) std::rethrow_exception(ctx.exc);
    }

private:
    void worker_loop(int tid) {
        uint64_t seen = 0;
        bool applied_low = false;
        for (;;) {
            bool want_low = low_priority_.load(std::memory_order_acquire);
            if (want_low != applied_low) {
                set_current_thread_low_priority(want_low);
                applied_low = want_low;
            }
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen) {
                // Hybrid spin before sleeping on condvar (short spin in low-priority game mode)
                int limit = spin_limit_.load(std::memory_order_relaxed);
                int sp = 0;
                while ((g = gen_.load(std::memory_order_acquire)) == seen && sp < limit) {
                    cpu_relax_hint();
                    ++sp;
                }
                if (g == seen) {
                    sleeping_.fetch_add(1, std::memory_order_seq_cst);
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&]() { return stop_.load(std::memory_order_acquire) || gen_.load(std::memory_order_seq_cst) != seen; });
                    lk.unlock();
                    sleeping_.fetch_sub(1, std::memory_order_acq_rel);
                    g = gen_.load(std::memory_order_acquire);
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = g;
            if (tid < active_workers_.load(std::memory_order_relaxed)) {
                trampoline_(ctx_ptr_, tid);
            }
            pending_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    int n_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> low_priority_{false};
    std::atomic<int> spin_limit_{200000};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> active_workers_{1};
    std::atomic<int> pending_{0};
    std::atomic<int> sleeping_{0};
    void (*trampoline_)(void *, int) = nullptr;
    void *ctx_ptr_ = nullptr;
};

// ---- Precomputed float32 + int8/uint8 LUT16 tables (for 1-cycle AVX2 vpshufb & NEON vqtbl1q!) ----
struct QuantTables {
    alignas(64) float   lut16[16] = {};
    alignas(64) int8_t  lut16_i8[16] = {};
    alignas(64) uint8_t lut16_u8[16] = {};     // Unsigned [0..128] affine LUT for zero-vpsignb AVX2 maddubs!
    int32_t lut16_u8_off = 0;                  // Exact integer bias: q[i] = lut16_u8[i] - lut16_u8_off
    float   lut16_u8_scale_corr = 1.0f;        // Constant 127.0f / S applied ONCE per row after b-loop
    alignas(64) float   vq256[256 * 4] = {};
    bool has_vq256 = false;

    void init(const float *l16, const float *v256, bool has_v) {
        std::memcpy(lut16, l16, sizeof(lut16));
        float lmin = lut16[0], lmax = lut16[0];
        for (int i = 0; i < 16; ++i) {
            int v = int(std::lrintf(lut16[i] * 127.0f));
            lut16_i8[i] = int8_t(std::max(-127, std::min(127, v)));
            lmin = std::min(lmin, lut16[i]);
            lmax = std::max(lmax, lut16[i]);
        }
        float max_mag = std::max(std::fabs(lmin), std::fabs(lmax));
        float span = lmax - lmin;
        if (max_mag <= 1e-8f) {
            for (int i = 0; i < 16; ++i) lut16_u8[i] = 0;
            lut16_u8_off = 0;
            lut16_u8_scale_corr = 1.0f;
        } else if (span <= 1e-8f) {
            double s = 64.0 / double(max_mag);
            int q0 = (lut16[0] >= 0.0f) ? 64 : -64;
            for (int i = 0; i < 16; ++i) lut16_u8[i] = 0;
            lut16_u8_off = -q0;
            lut16_u8_scale_corr = float(127.0 / s);
        } else {
            // Find optimal integer scale S with max(q)-min(q) <= 128 so u[i] in [0..128].
            // Overflow proof for _mm256_maddubs_epi16(u_u8, x_s8) with x_s8 in [-127..127]:
            // max |u0*x0 + u1*x1| = 128 * 127 * 2 = 32,512 <= 32,767 (INT16_MAX), zero saturation!
            double max_s = 128.0 / double(span);
            double best_rmse = 1e30, best_mx = 1e30, best_s = max_s;
            int best_qmin = 0;
            int best_q[16] = {};
            for (int step = 0; step <= 256; ++step) {
                double s = max_s * (0.60 + 0.40 * (double(step) / 256.0));
                if (s <= 1e-8) continue;
                int q[16];
                int qmin = 1000000, qmax = -1000000;
                for (int i = 0; i < 16; ++i) {
                    q[i] = int(std::lrint(double(lut16[i]) * s));
                    if (q[i] < qmin) qmin = q[i];
                    if (q[i] > qmax) qmax = q[i];
                }
                if (qmax - qmin > 128) continue;
                double sq = 0.0, mx = 0.0;
                for (int i = 0; i < 16; ++i) {
                    double e = std::fabs(double(q[i]) / s - double(lut16[i]));
                    sq += e * e;
                    if (e > mx) mx = e;
                }
                double rmse = std::sqrt(sq / 16.0);
                if (rmse < best_rmse - 1e-12 || (std::fabs(rmse - best_rmse) <= 1e-12 && mx < best_mx)) {
                    best_rmse = rmse;
                    best_mx = mx;
                    best_s = s;
                    best_qmin = qmin;
                    for (int i = 0; i < 16; ++i) best_q[i] = q[i];
                }
            }
            lut16_u8_off = -best_qmin;
            lut16_u8_scale_corr = float(127.0 / best_s);
            for (int i = 0; i < 16; ++i) {
                int u = best_q[i] + lut16_u8_off;
                lut16_u8[i] = uint8_t(std::max(0, std::min(128, u)));
            }
        }
        has_vq256 = has_v;
        if (has_v && v256) std::memcpy(vq256, v256, sizeof(vq256));
    }
};

static inline void prefetch_l1(const void *p) {
#if defined(CUCKOO_SIMD_AVX2) || defined(_MSC_VER)
    _mm_prefetch(reinterpret_cast<const char *>(p), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void)p;
#endif
}

#if defined(CUCKOO_SIMD_AVX2)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, shuf);
    __m128 s1 = _mm_add_ss(s2, _mm_movehl_ps(shuf, s2));
    return _mm_cvtss_f32(s1);
}

// Horizontally sum 4 __m256i int32 vectors into ONE __m128i [sum(p0), sum(p1), sum(p2), sum(p3)]
static inline __m128i hadd4_epi32_avx2(__m256i p0, __m256i p1, __m256i p2, __m256i p3) {
    __m256i h01 = _mm256_hadd_epi32(p0, p1);
    __m256i h23 = _mm256_hadd_epi32(p2, p3);
    __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
}

// Horizontally sum 1 __m256i int32 vector into scalar int32
static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

// Vectorized 4x IEEE-754 binary16 -> __m128 float32 (single hardware vcvtph2ps on F16C!)
static inline __m128 fp16x4_to_f32_avx2(uint16_t s0, uint16_t s1, uint16_t s2, uint16_t s3) {
#if defined(__F16C__) || defined(_MSC_VER)
    __m128i h4 = _mm_set_epi16(0, 0, 0, 0,
        static_cast<short>(s3), static_cast<short>(s2),
        static_cast<short>(s1), static_cast<short>(s0));
    return _mm_cvtph_ps(h4);
#else
    return _mm_set_ps(fp16_to_f32(s3), fp16_to_f32(s2), fp16_to_f32(s1), fp16_to_f32(s0));
#endif
}

// Pairwise uint8 x int8 -> int32 dot product for 64 weights (uses hardware VNNI vpdpbusd when available!)
static inline __m256i avx2_dot_u8s8_pair_i32(
    __m256i u_e, __m256i s_e, __m256i u_o, __m256i s_o, __m256i ones16
) {
#if defined(CUCKOO_X86_VNNI)
    (void)ones16;
    __m256i acc = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u_e, s_e);
    return _mm256_dpbusd_epi32(acc, u_o, s_o);
#else
    __m256i pe = _mm256_madd_epi16(_mm256_maddubs_epi16(u_e, s_e), ones16);
    __m256i po = _mm256_madd_epi16(_mm256_maddubs_epi16(u_o, s_o), ones16);
    return _mm256_add_epi32(pe, po);
#endif
}

// Horizontally sum 4 __m256 float vectors into ONE __m128 [sum(a), sum(b), sum(c), sum(d)] (used ONCE at row end!)
static inline __m128 hsum4_m256_ps(__m256 a, __m256 b, __m256 c, __m256 d) {
    __m256 ab = _mm256_hadd_ps(a, b);
    __m256 cd = _mm256_hadd_ps(c, d);
    __m256 s  = _mm256_hadd_ps(ab, cd);
    return _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
}

#if defined(CUCKOO_X86_AVX512_VNNI)
static inline __m128i hadd4_epi32_avx512(__m512i a, __m512i b, __m512i c, __m512i d) {
    __m256i a2 = _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
    __m256i b2 = _mm256_add_epi32(_mm512_castsi512_si256(b), _mm512_extracti64x4_epi64(b, 1));
    __m256i c2 = _mm256_add_epi32(_mm512_castsi512_si256(c), _mm512_extracti64x4_epi64(c, 1));
    __m256i d2 = _mm256_add_epi32(_mm512_castsi512_si256(d), _mm512_extracti64x4_epi64(d, 1));
    return hadd4_epi32_avx2(a2, b2, c2, d2);
}

static inline __m128 hsum4_m512_ps(__m512 a, __m512 b, __m512 c, __m512 d) {
    __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(a), _mm512_extractf32x8_ps(a, 1));
    __m256 b2 = _mm256_add_ps(_mm512_castps512_ps256(b), _mm512_extractf32x8_ps(b, 1));
    __m256 c2 = _mm256_add_ps(_mm512_castps512_ps256(c), _mm512_extractf32x8_ps(c, 1));
    __m256 d2 = _mm256_add_ps(_mm512_castps512_ps256(d), _mm512_extractf32x8_ps(d, 1));
    return hsum4_m256_ps(a2, b2, c2, d2);
}

// Unpack 64 4-bit nibbles into 64 unsigned LUT16 bytes [even_0..31 | odd_0..31] in ONE ZMM register!
static inline __m512i avx512_unpack_q4_u8_64(const uint8_t *bp, __m512i v_lut512, __m256i mask0f) {
    __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp));
    __m256i lo  = _mm256_and_si256(raw, mask0f);
    __m256i hi  = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
    __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    return _mm512_shuffle_epi8(v_lut512, idx);
}
#endif
#endif

#if defined(CUCKOO_SIMD_NEON)
static inline int32x4_t neon_dot_s8(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, a, b);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vpadalq_s16(vpadalq_s16(acc, p0), p1);
#endif
}
#endif

// ---- Deterministic IEEE-accurate (< 1 ULP) SIMD expf, SiLU, Sigmoid & Planar 4-tap Conv1d ----
static inline float fast_exp_scalar_f32(float x) {
    if (std::isnan(x)) return x;
    x = std::max(-88.0f, std::min(88.0f, x));
    float fx = std::rint(x * 1.44269504088896341f);
    float r = std::fmaf(-fx, 0.693145751953125f, x);
    r = std::fmaf(-fx, 1.428606765330187045e-6f, r);
    float p = 1.9875691500E-4f;
    p = std::fmaf(p, r, 1.3981999507E-3f);
    p = std::fmaf(p, r, 8.3334519073E-3f);
    p = std::fmaf(p, r, 4.1665795894E-2f);
    p = std::fmaf(p, r, 1.6666665459E-1f);
    p = std::fmaf(p, r, 5.0000001201E-1f);
    p = std::fmaf(p, r * r, r) + 1.0f;
    int32_t exp_i = int32_t(fx) + 0x7f;
    if (exp_i < 0) exp_i = 0;
    else if (exp_i > 254) exp_i = 254;
    uint32_t bits = uint32_t(exp_i) << 23;
    float pow2n;
    std::memcpy(&pow2n, &bits, 4);
    return p * pow2n;
}

#if defined(CUCKOO_SIMD_AVX2)
static inline __m128 simd_exp128_f32(__m128 x) {
    x = _mm_min_ps(_mm_max_ps(x, _mm_set1_ps(-88.0f)), _mm_set1_ps(88.0f));
    __m128 fx = _mm_round_ps(_mm_mul_ps(x, _mm_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m128 r = _mm_fnmadd_ps(fx, _mm_set1_ps(0.693145751953125f), x);
    r = _mm_fnmadd_ps(fx, _mm_set1_ps(1.428606765330187045e-6f), r);
    __m128 p = _mm_set1_ps(1.9875691500E-4f);
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.3981999507E-3f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(8.3334519073E-3f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(4.1665795894E-2f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.6666665459E-1f));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(5.0000001201E-1f));
    p = _mm_add_ps(_mm_fmadd_ps(p, _mm_mul_ps(r, r), r), _mm_set1_ps(1.0f));
    __m128i emm0 = _mm_slli_epi32(_mm_add_epi32(_mm_cvtps_epi32(fx), _mm_set1_epi32(0x7f)), 23);
    return _mm_mul_ps(p, _mm_castsi128_ps(emm0));
}

static inline __m256 simd_exp256_f32(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-88.0f)), _mm256_set1_ps(88.0f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693145751953125f), x);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(1.428606765330187045e-6f), r);
    __m256 p = _mm256_set1_ps(1.9875691500E-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507E-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073E-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894E-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459E-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201E-1f));
    p = _mm256_add_ps(_mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r), _mm256_set1_ps(1.0f));
    __m256i emm0 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
}
#elif defined(CUCKOO_SIMD_NEON)
static inline float32x4_t simd_exp128_f32(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-88.0f)), vdupq_n_f32(88.0f));
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
    float32x4_t r = vfmsq_f32(x, fx, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, fx, vdupq_n_f32(1.428606765330187045e-6f));
    float32x4_t p = vdupq_n_f32(1.9875691500E-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), p, r);
    p = vaddq_f32(vfmaq_f32(r, p, vmulq_f32(r, r)), vdupq_n_f32(1.0f));
    int32x4_t emm0 = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(0x7f)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(emm0));
}
#endif

// 4-lane exp(x - max_v) + accumulate into sum_e[4] (used in 4-head GQA softmax)
static inline void simd_exp4_sub_accum(float *st, const float max_s[4], float sum_e[4]) {
#if defined(CUCKOO_SIMD_AVX2)
    __m128 e = simd_exp128_f32(_mm_sub_ps(_mm_loadu_ps(st), _mm_loadu_ps(max_s)));
    _mm_storeu_ps(st, e);
    _mm_storeu_ps(sum_e, _mm_add_ps(_mm_loadu_ps(sum_e), e));
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t e = simd_exp128_f32(vsubq_f32(vld1q_f32(st), vld1q_f32(max_s)));
    vst1q_f32(st, e);
    vst1q_f32(sum_e, vaddq_f32(vld1q_f32(sum_e), e));
#else
    for (int g = 0; g < 4; ++g) {
        float e = fast_exp_scalar_f32(st[g] - max_s[g]);
        st[g] = e;
        sum_e[g] += e;
    }
#endif
}

// 4-lane SwiGLU: dst[0..3] = (g[0..3] / (1 + exp(-g[0..3]))) * u[0..3] (identical 4-channel grouping across all M!)
static inline void simd_swiglu4_store(const float *g4, const float *u4, float *dst4) {
#if defined(CUCKOO_SIMD_AVX2)
    __m128 gv = _mm_loadu_ps(g4);
    __m128 one = _mm_set1_ps(1.0f);
    __m128 denom = _mm_add_ps(one, simd_exp128_f32(_mm_sub_ps(_mm_setzero_ps(), gv)));
    _mm_storeu_ps(dst4, _mm_mul_ps(_mm_div_ps(gv, denom), _mm_loadu_ps(u4)));
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t gv = vld1q_f32(g4);
    float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), simd_exp128_f32(vnegq_f32(gv)));
    vst1q_f32(dst4, vmulq_f32(vdivq_f32(gv, denom), vld1q_f32(u4)));
#else
    for (int i = 0; i < 4; ++i) {
        float gv = g4[i];
        dst4[i] = (gv / (1.0f + fast_exp_scalar_f32(-gv))) * u4[i];
    }
#endif
}

// Vectorized `out[c] = o_head[c] * silu(zh[c])` (n is a multiple of 8, e.g. 128)
static inline void simd_mul_silu_vec(const float *o_head, const float *zh, float *out, int n) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 zv = _mm256_loadu_ps(zh + i);
        __m256 sl = _mm256_div_ps(zv, _mm256_add_ps(one, simd_exp256_f32(_mm256_sub_ps(zero, zv))));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(o_head + i), sl));
    }
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t zv = vld1q_f32(zh + i);
        float32x4_t sl = vdivq_f32(zv, vaddq_f32(one, simd_exp128_f32(vnegq_f32(zv))));
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(o_head + i), sl));
    }
#endif
    for (; i < n; ++i) {
        float zv = zh[i];
        out[i] = o_head[i] * (zv / (1.0f + fast_exp_scalar_f32(-zv)));
    }
}

// Vectorized `oh[d] *= sigmoid(g_raw[d])` (n is a multiple of 8, e.g. 256)
static inline void simd_mul_sigmoid_inplace(float *oh, const float *g_raw, int n) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 gv = _mm256_loadu_ps(g_raw + i);
        __m256 sg = _mm256_div_ps(one, _mm256_add_ps(one, simd_exp256_f32(_mm256_sub_ps(zero, gv))));
        _mm256_storeu_ps(oh + i, _mm256_mul_ps(_mm256_loadu_ps(oh + i), sg));
    }
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t gv = vld1q_f32(g_raw + i);
        float32x4_t sg = vdivq_f32(one, vaddq_f32(one, simd_exp128_f32(vnegq_f32(gv))));
        vst1q_f32(oh + i, vmulq_f32(vld1q_f32(oh + i), sg));
    }
#endif
    for (; i < n; ++i) {
        oh[i] *= 1.0f / (1.0f + fast_exp_scalar_f32(-g_raw[i]));
    }
}

// Planar SoA 4-tap depthwise conv1d + optional SiLU (`cw_soa` = [4, total_ch], `len` multiple of 8)
static inline void simd_conv1d_4tap_planar_slice(
    float *c0, float *c1, float *c2,
    const float *qkv_m,
    const float *w0, const float *w1, const float *w2, const float *w3,
    float *conv_m,
    int off, int len,
    bool need_silu
) {
    int ch = off;
    const int end = off + len;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    for (; ch + 8 <= end; ch += 8) {
        __m256 t0 = _mm256_loadu_ps(c0 + ch);
        __m256 t1 = _mm256_loadu_ps(c1 + ch);
        __m256 t2 = _mm256_loadu_ps(c2 + ch);
        __m256 x3 = _mm256_loadu_ps(qkv_m + ch);
        _mm256_storeu_ps(c0 + ch, t1);
        _mm256_storeu_ps(c1 + ch, t2);
        _mm256_storeu_ps(c2 + ch, x3);
        if (need_silu) {
            __m256 v = _mm256_mul_ps(t0, _mm256_loadu_ps(w0 + ch));
            v = _mm256_fmadd_ps(t1, _mm256_loadu_ps(w1 + ch), v);
            v = _mm256_fmadd_ps(t2, _mm256_loadu_ps(w2 + ch), v);
            v = _mm256_fmadd_ps(x3, _mm256_loadu_ps(w3 + ch), v);
            __m256 sl = _mm256_div_ps(v, _mm256_add_ps(one, simd_exp256_f32(_mm256_sub_ps(zero, v))));
            _mm256_storeu_ps(conv_m + ch, sl);
        }
    }
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t one = vdupq_n_f32(1.0f);
    for (; ch + 4 <= end; ch += 4) {
        float32x4_t t0 = vld1q_f32(c0 + ch);
        float32x4_t t1 = vld1q_f32(c1 + ch);
        float32x4_t t2 = vld1q_f32(c2 + ch);
        float32x4_t x3 = vld1q_f32(qkv_m + ch);
        vst1q_f32(c0 + ch, t1);
        vst1q_f32(c1 + ch, t2);
        vst1q_f32(c2 + ch, x3);
        if (need_silu) {
            float32x4_t v = vmulq_f32(t0, vld1q_f32(w0 + ch));
            v = vfmaq_f32(v, t1, vld1q_f32(w1 + ch));
            v = vfmaq_f32(v, t2, vld1q_f32(w2 + ch));
            v = vfmaq_f32(v, x3, vld1q_f32(w3 + ch));
            float32x4_t sl = vdivq_f32(v, vaddq_f32(one, simd_exp128_f32(vnegq_f32(v))));
            vst1q_f32(conv_m + ch, sl);
        }
    }
#endif
    for (; ch < end; ++ch) {
        float v = c0[ch] * w0[ch] + c1[ch] * w1[ch] + c2[ch] * w2[ch] + qkv_m[ch] * w3[ch];
        c0[ch] = c1[ch]; c1[ch] = c2[ch]; c2[ch] = qkv_m[ch];
        if (need_silu) conv_m[ch] = v / (1.0f + fast_exp_scalar_f32(-v));
    }
}

// Pre-quantized Q8_0 activation block (64 weights split into 32 even + 32 odd int8 for zero-unpack SIMD!)
// On AVX2, stores exact `sum_x` (4 bytes) so unsigned `lut16_u8` kernels run with ZERO vpsignb and 1-cache-line loads!
// On ARM64 NEON (which has signed vdotq_s32), even+odd are used directly.
struct ActQ8Block64 {
    alignas(32) int8_t  even[32];     // x[0], x[2], ..., x[62] (offset 0..31)
    alignas(32) int8_t  odd[32];      // x[1], x[3], ..., x[63] (offset 32..63)
    float scale;                      // (amax / 127.0f) * (1.0f / 127.0f)
#if defined(CUCKOO_SIMD_AVX2)
    int32_t sum_x;                    // exact sum(even[0..31]) + sum(odd[0..31]) for unsigned LUT16 bias!
    float   bias_sc;                  // pre-folded scale * float(sum_x) for zero-hadd4 deferred bias!
#endif
    const void *eo64_ptr() const noexcept { return static_cast<const void *>(this); }
};
static_assert(offsetof(ActQ8Block64, even) == 0 && offsetof(ActQ8Block64, odd) == 32,
              "ActQ8Block64 even[32]+odd[32] must form a contiguous 64-byte ZMM payload");

// Pre-quantized linear Q8_0 activation block for Q8_0_G64 weight matrices & KV cache queries
struct ActQ8LinBlock64 {
    alignas(32) int8_t  q[64];
#if defined(CUCKOO_SIMD_AVX2) && !defined(CUCKOO_X86_VNNI)
    alignas(32) uint8_t aq[64];
#endif
    float scale; // amax / 127.0f
#if defined(CUCKOO_X86_VNNI)
    int32_t sum_x;   // exact sum(q[0..63]) for unsigned (w ^ 0x80) VNNI dot product (ZERO vpsignb/vpabsb)!
    float   bias_sc; // pre-folded scale * 128.0f * float(sum_x) for zero-hadd4 deferred bias!
#endif
    const void *q64_ptr() const noexcept { return static_cast<const void *>(this); }
};
static_assert(offsetof(ActQ8LinBlock64, q) == 0, "ActQ8LinBlock64::q must sit at offset 0");

// Fast SIMD Q8_0 block quantizer (64 floats -> 64 int8 in [-127..127], exact IEEE round-to-nearest-even!)
inline float quantize_block64_lin_simd(const float *xb, int8_t *q_out, uint8_t *aq_out, int32_t *sum_out = nullptr) {
#if defined(CUCKOO_SIMD_AVX2)
    __m256 sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 v0 = _mm256_loadu_ps(xb +  0), v1 = _mm256_loadu_ps(xb +  8);
    __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
    __m256 v4 = _mm256_loadu_ps(xb + 32), v5 = _mm256_loadu_ps(xb + 40);
    __m256 v6 = _mm256_loadu_ps(xb + 48), v7 = _mm256_loadu_ps(xb + 56);
    __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, sign_clear), _mm256_and_ps(v1, sign_clear));
    __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, sign_clear), _mm256_and_ps(v3, sign_clear));
    __m256 m45 = _mm256_max_ps(_mm256_and_ps(v4, sign_clear), _mm256_and_ps(v5, sign_clear));
    __m256 m67 = _mm256_max_ps(_mm256_and_ps(v6, sign_clear), _mm256_and_ps(v7, sign_clear));
    __m256 m_all = _mm256_max_ps(_mm256_max_ps(m01, m23), _mm256_max_ps(m45, m67));
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m_all), _mm256_extractf128_ps(m_all, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
    float amax = _mm_cvtss_f32(m128);
    if (!std::isfinite(amax) || amax <= 1e-8f) {
        std::memset(q_out, 0, 64);
        if (aq_out) std::memset(aq_out, 0, 64);
        if (sum_out) *sum_out = 0;
        return 0.0f;
    }
    __m256 vinv = _mm256_set1_ps(127.0f / amax);
    __m256i vmin127 = _mm256_set1_epi8(-127);
    auto pack32 = [&](__m256 a, __m256 b, __m256 c, __m256 d) -> __m256i {
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(a, vinv));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(b, vinv));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(c, vinv));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(d, vinv));
        __m256i s01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        __m256i s23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        return _mm256_max_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(s01, s23), 0xD8), vmin127);
    };
    __m256i q0 = pack32(v0, v1, v2, v3);
    __m256i q1 = pack32(v4, v5, v6, v7);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(q_out +  0), q0);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(q_out + 32), q1);
    if (aq_out) {
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(aq_out +  0), _mm256_abs_epi8(q0));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(aq_out + 32), _mm256_abs_epi8(q1));
    }
    if (sum_out) {
        __m256i ones_u8 = _mm256_set1_epi8(1);
        __m256i ones_16 = _mm256_set1_epi16(1);
        __m256i s16 = _mm256_add_epi16(_mm256_maddubs_epi16(ones_u8, q0), _mm256_maddubs_epi16(ones_u8, q1));
        *sum_out = hsum_epi32_avx2(_mm256_madd_epi16(s16, ones_16));
    }
    return amax;
#elif defined(CUCKOO_SIMD_NEON)
    (void)aq_out;
    (void)sum_out;
    float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
    float32x4_t m2 = vdupq_n_f32(0.0f), m3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 64; i += 16) {
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(xb + i +  0)));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(xb + i +  4)));
        m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(xb + i +  8)));
        m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(xb + i + 12)));
    }
    float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    if (!std::isfinite(amax) || amax <= 1e-8f) {
        std::memset(q_out, 0, 64);
        return 0.0f;
    }
    float32x4_t vinv = vdupq_n_f32(127.0f / amax);
    int8x16_t vmin127 = vdupq_n_s8(-127);
    for (int i = 0; i < 64; i += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  0), vinv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  4), vinv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  8), vinv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 12), vinv));
        int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        vst1q_s8(q_out + i, vmaxq_s8(vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)), vmin127));
    }
    return amax;
#else
    (void)sum_out;
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) {
        float v = xb[i];
        if (!std::isfinite(v)) {
            std::memset(q_out, 0, 64);
            if (aq_out) std::memset(aq_out, 0, 64);
            return 0.0f;
        }
        float a = std::fabs(v);
        if (a > amax) amax = a;
    }
    if (amax <= 1e-8f) {
        std::memset(q_out, 0, 64);
        if (aq_out) std::memset(aq_out, 0, 64);
        return 0.0f;
    }
    float inv = 127.0f / amax;
    for (int i = 0; i < 64; ++i) {
        int v = std::max(-127, std::min(127, int(std::lrintf(xb[i] * inv))));
        q_out[i] = int8_t(v);
        if (aq_out) aq_out[i] = uint8_t(v < 0 ? -v : v);
    }
    return amax;
#endif
}

inline void quantize_act_q8_eo(const float *X, int M, int C, std::vector<ActQ8Block64> &dst) {
    const int nb = C / 64;
    dst.resize(size_t(M) * size_t(nb));
    constexpr float SCALE_EO = (1.0f / 127.0f) * (1.0f / 127.0f);
#if defined(CUCKOO_SIMD_AVX2)
    alignas(32) static const int8_t SHUF_EV[32] = {
        0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1
    };
    alignas(32) static const int8_t SHUF_OD[32] = {
        1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1,
        1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1
    };
    __m256i mask_ev = _mm256_load_si256(reinterpret_cast<const __m256i *>(SHUF_EV));
    __m256i mask_od = _mm256_load_si256(reinterpret_cast<const __m256i *>(SHUF_OD));
    __m256 sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256i vmin127 = _mm256_set1_epi8(-127);
    __m256i ones_u8 = _mm256_set1_epi8(1);
    __m256i ones_16 = _mm256_set1_epi16(1);
    for (int m = 0; m < M; ++m) {
        const float *xm = X + size_t(m) * C;
        ActQ8Block64 *dm = dst.data() + size_t(m) * nb;
        for (int b = 0; b < nb; ++b) {
            const float *xb = xm + b * 64;
            __m256 v0 = _mm256_loadu_ps(xb +  0), v1 = _mm256_loadu_ps(xb +  8);
            __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
            __m256 v4 = _mm256_loadu_ps(xb + 32), v5 = _mm256_loadu_ps(xb + 40);
            __m256 v6 = _mm256_loadu_ps(xb + 48), v7 = _mm256_loadu_ps(xb + 56);
            __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, sign_clear), _mm256_and_ps(v1, sign_clear));
            __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, sign_clear), _mm256_and_ps(v3, sign_clear));
            __m256 m45 = _mm256_max_ps(_mm256_and_ps(v4, sign_clear), _mm256_and_ps(v5, sign_clear));
            __m256 m67 = _mm256_max_ps(_mm256_and_ps(v6, sign_clear), _mm256_and_ps(v7, sign_clear));
            __m256 m_all = _mm256_max_ps(_mm256_max_ps(m01, m23), _mm256_max_ps(m45, m67));
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m_all), _mm256_extractf128_ps(m_all, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
            float amax = _mm_cvtss_f32(m128);
            if (!std::isfinite(amax) || amax <= 1e-8f) {
                dm[b].scale = 0.0f;
                dm[b].sum_x = 0;
                dm[b].bias_sc = 0.0f;
                std::memset(dm[b].even, 0, 32);
                std::memset(dm[b].odd, 0, 32);
                continue;
            }
            dm[b].scale = amax * SCALE_EO;
            __m256 vinv = _mm256_set1_ps(127.0f / amax);
            auto pack32 = [&](__m256 a, __m256 bb, __m256 c, __m256 d) -> __m256i {
                __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(a, vinv));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(bb, vinv));
                __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(c, vinv));
                __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(d, vinv));
                __m256i s01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                __m256i s23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
                return _mm256_max_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(s01, s23), 0xD8), vmin127);
            };
            __m256i q0 = pack32(v0, v1, v2, v3);
            __m256i q1 = pack32(v4, v5, v6, v7);
            __m256i s16 = _mm256_add_epi16(_mm256_maddubs_epi16(ones_u8, q0), _mm256_maddubs_epi16(ones_u8, q1));
            int32_t sx = hsum_epi32_avx2(_mm256_madd_epi16(s16, ones_16));
            dm[b].sum_x = sx;
            dm[b].bias_sc = dm[b].scale * float(sx);
            __m256i ev = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(_mm256_shuffle_epi8(q0, mask_ev), _mm256_shuffle_epi8(q1, mask_ev)), 0xD8);
            __m256i od = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(_mm256_shuffle_epi8(q0, mask_od), _mm256_shuffle_epi8(q1, mask_od)), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dm[b].even), ev);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dm[b].odd),  od);
        }
    }
#elif defined(CUCKOO_SIMD_NEON)
    int8x16_t vmin127 = vdupq_n_s8(-127);
    for (int m = 0; m < M; ++m) {
        const float *xm = X + size_t(m) * C;
        ActQ8Block64 *dm = dst.data() + size_t(m) * nb;
        for (int b = 0; b < nb; ++b) {
            const float *xb = xm + b * 64;
            float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
            float32x4_t m2 = vdupq_n_f32(0.0f), m3 = vdupq_n_f32(0.0f);
            for (int i = 0; i < 64; i += 16) {
                m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(xb + i +  0)));
                m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(xb + i +  4)));
                m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(xb + i +  8)));
                m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(xb + i + 12)));
            }
            float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
            if (!std::isfinite(amax) || amax <= 1e-8f) {
                dm[b].scale = 0.0f;
                std::memset(dm[b].even, 0, 32);
                std::memset(dm[b].odd, 0, 32);
                continue;
            }
            dm[b].scale = amax * SCALE_EO;
            float32x4_t vinv = vdupq_n_f32(127.0f / amax);
            auto pack16 = [&](const float *p) -> int8x16_t {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p +  0), vinv));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p +  4), vinv));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p +  8), vinv));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + 12), vinv));
                int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                return vmaxq_s8(vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)), vmin127);
            };
            int8x16_t b0 = pack16(xb +  0), b1 = pack16(xb + 16);
            int8x16_t b2 = pack16(xb + 32), b3 = pack16(xb + 48);
            vst1q_s8(dm[b].even +  0, vuzp1q_s8(b0, b1));
            vst1q_s8(dm[b].odd  +  0, vuzp2q_s8(b0, b1));
            vst1q_s8(dm[b].even + 16, vuzp1q_s8(b2, b3));
            vst1q_s8(dm[b].odd  + 16, vuzp2q_s8(b2, b3));
        }
    }
#else
    for (int m = 0; m < M; ++m) {
        const float *xm = X + size_t(m) * C;
        ActQ8Block64 *dm = dst.data() + size_t(m) * nb;
        for (int b = 0; b < nb; ++b) {
            const float *xb = xm + b * 64;
            float amax = 0.0f;
            bool bad = false;
            for (int i = 0; i < 64; ++i) {
                float v = xb[i];
                if (!std::isfinite(v)) { bad = true; break; }
                float a = std::fabs(v);
                if (a > amax) amax = a;
            }
            if (bad || amax <= 1e-8f) {
                dm[b].scale = 0.0f;
                std::memset(dm[b].even, 0, 32);
                std::memset(dm[b].odd, 0, 32);
                continue;
            }
            float inv = 127.0f / amax;
            dm[b].scale = amax * SCALE_EO;
            for (int k = 0; k < 32; ++k) {
                int ve = std::max(-127, std::min(127, int(std::lrintf(xb[2 * k]     * inv))));
                int vo = std::max(-127, std::min(127, int(std::lrintf(xb[2 * k + 1] * inv))));
                dm[b].even[k] = int8_t(ve);
                dm[b].odd[k]  = int8_t(vo);
            }
        }
    }
#endif
}

inline void quantize_act_q8_lin(const float *X, int M, int C, std::vector<ActQ8LinBlock64> &dst) {
    const int nb = C / 64;
    dst.resize(size_t(M) * size_t(nb));
    constexpr float INV_127 = 1.0f / 127.0f;
    for (int m = 0; m < M; ++m) {
        const float *xm = X + size_t(m) * C;
        ActQ8LinBlock64 *dm = dst.data() + size_t(m) * nb;
        for (int b = 0; b < nb; ++b) {
#if defined(CUCKOO_X86_VNNI)
            int32_t sx = 0;
            float amax = quantize_block64_lin_simd(xm + b * 64, dm[b].q, nullptr, &sx);
            float sc = (amax > 1e-8f) ? (amax * INV_127) : 0.0f;
            dm[b].scale = sc;
            dm[b].sum_x = sx;
            dm[b].bias_sc = sc * 128.0f * float(sx);
#elif defined(CUCKOO_SIMD_AVX2)
            float amax = quantize_block64_lin_simd(xm + b * 64, dm[b].q, dm[b].aq);
            dm[b].scale = (amax > 1e-8f) ? (amax * INV_127) : 0.0f;
#else
            float amax = quantize_block64_lin_simd(xm + b * 64, dm[b].q, nullptr);
            dm[b].scale = (amax > 1e-8f) ? (amax * INV_127) : 0.0f;
#endif
        }
    }
}

inline void quantize_query_hd_q8(const float *q, int hd, ActQ8LinBlock64 *dst) {
    const int nb = hd / 64;
    constexpr float INV_127 = 1.0f / 127.0f;
    for (int b = 0; b < nb; ++b) {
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

// 4-head GQA hardware INT8 dot product (`hd = 256` = 4 blocks of 64): loads cached `kq` ONCE for all 4 heads!
inline void kv_dot_q8_4heads_hd256(
    const int8_t *kq,
    const float *ks,
    const ActQ8LinBlock64 qh[4][4],
    float attn_scale,
    float out_s[4]
) {
#if defined(CUCKOO_X86_AVX512_VNNI)
    __m512i x80 = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i z512 = _mm512_setzero_si512();
    __m128 acc = _mm_setzero_ps();
    for (int b = 0; b < 4; ++b) {
        __m512i ku = _mm512_xor_si512(_mm512_loadu_si512(kq + b * 64), x80);
        __m512i p0 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh[0][b].q64_ptr()));
        __m512i p1 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh[1][b].q64_ptr()));
        __m512i p2 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh[2][b].q64_ptr()));
        __m512i p3 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh[3][b].q64_ptr()));
        __m128i bias = _mm_slli_epi32(_mm_set_epi32(qh[3][b].sum_x, qh[2][b].sum_x, qh[1][b].sum_x, qh[0][b].sum_x), 7);
        __m128i s4 = _mm_sub_epi32(hadd4_epi32_avx512(p0, p1, p2, p3), bias);
        __m128 qsc = _mm_set_ps(qh[3][b].scale, qh[2][b].scale, qh[1][b].scale, qh[0][b].scale);
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(qsc, _mm_set1_ps(ks[b] * attn_scale)), acc);
    }
    _mm_storeu_ps(out_s, acc);
#elif defined(CUCKOO_X86_VNNI)
    __m256i x80 = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256i dummy = _mm256_setzero_si256();
    __m128 acc = _mm_setzero_ps();
    for (int b = 0; b < 4; ++b) {
        const int8_t *kp = kq + b * 64;
        __m256i ku0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp +  0)), x80);
        __m256i ku1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp + 32)), x80);
        auto dot1 = [&](const ActQ8LinBlock64 &qb) -> __m256i {
            return avx2_dot_u8s8_pair_i32(
                ku0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q +  0)),
                ku1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q + 32)), dummy);
        };
        __m128i bias = _mm_slli_epi32(_mm_set_epi32(qh[3][b].sum_x, qh[2][b].sum_x, qh[1][b].sum_x, qh[0][b].sum_x), 7);
        __m128i s4 = _mm_sub_epi32(hadd4_epi32_avx2(dot1(qh[0][b]), dot1(qh[1][b]), dot1(qh[2][b]), dot1(qh[3][b])), bias);
        __m128 qsc = _mm_set_ps(qh[3][b].scale, qh[2][b].scale, qh[1][b].scale, qh[0][b].scale);
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(qsc, _mm_set1_ps(ks[b] * attn_scale)), acc);
    }
    _mm_storeu_ps(out_s, acc);
#elif defined(CUCKOO_SIMD_AVX2)
    __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc = _mm_setzero_ps();
    for (int b = 0; b < 4; ++b) {
        const int8_t *kp = kq + b * 64;
        __m256i k0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp +  0));
        __m256i k1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp + 32));
        auto dot1 = [&](const ActQ8LinBlock64 &qb) -> __m256i {
            __m256i sk0 = _mm256_sign_epi8(k0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q +  0)));
            __m256i sk1 = _mm256_sign_epi8(k1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q + 32)));
            __m256i aq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.aq +  0));
            __m256i aq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.aq + 32));
            return _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(aq0, sk0), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(aq1, sk1), ones16));
        };
        __m128i s4 = hadd4_epi32_avx2(dot1(qh[0][b]), dot1(qh[1][b]), dot1(qh[2][b]), dot1(qh[3][b]));
        __m128 qsc = _mm_set_ps(qh[3][b].scale, qh[2][b].scale, qh[1][b].scale, qh[0][b].scale);
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(qsc, _mm_set1_ps(ks[b] * attn_scale)), acc);
    }
    _mm_storeu_ps(out_s, acc);
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < 4; ++b) {
        const int8_t *kp = kq + b * 64;
        int8x16_t k0 = vld1q_s8(kp +  0), k1 = vld1q_s8(kp + 16);
        int8x16_t k2 = vld1q_s8(kp + 32), k3 = vld1q_s8(kp + 48);
        auto dot1 = [&](const ActQ8LinBlock64 &qb) -> int32x4_t {
            int32x4_t s = vdupq_n_s32(0);
            s = neon_dot_s8(s, k0, vld1q_s8(qb.q +  0));
            s = neon_dot_s8(s, k1, vld1q_s8(qb.q + 16));
            s = neon_dot_s8(s, k2, vld1q_s8(qb.q + 32));
            s = neon_dot_s8(s, k3, vld1q_s8(qb.q + 48));
            return s;
        };
        int32x4_t s0 = dot1(qh[0][b]), s1 = dot1(qh[1][b]);
        int32x4_t s2 = dot1(qh[2][b]), s3 = dot1(qh[3][b]);
        int32x4_t sums4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        float qsc_arr[4] = { qh[0][b].scale, qh[1][b].scale, qh[2][b].scale, qh[3][b].scale };
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sums4), vmulq_n_f32(vld1q_f32(qsc_arr), ks[b] * attn_scale));
    }
    vst1q_f32(out_s, acc);
#else
    for (int g = 0; g < 4; ++g) {
        float sum = 0.0f;
        for (int b = 0; b < 4; ++b) {
            const int8_t *kp = kq + b * 64;
            const int8_t *qp = qh[g][b].q;
            int32_t isum = 0;
            for (int i = 0; i < 64; ++i) isum += int32_t(kp[i]) * int32_t(qp[i]);
            sum += float(isum) * (qh[g][b].scale * ks[b] * attn_scale);
        }
        out_s[g] = sum;
    }
#endif
}

inline float kv_dot_q8_1head(const int8_t *kq, const float *ks, const ActQ8LinBlock64 *qh, int nb, float attn_scale) {
#if defined(CUCKOO_X86_AVX512_VNNI)
    __m512i x80 = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i z512 = _mm512_setzero_si512();
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const ActQ8LinBlock64 &qb = qh[b];
        __m512i ku = _mm512_xor_si512(_mm512_loadu_si512(kq + b * 64), x80);
        int32_t s = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qb.q64_ptr()))) - qb.sum_x * 128;
        sum += float(s) * (qb.scale * ks[b] * attn_scale);
    }
    return sum;
#elif defined(CUCKOO_X86_VNNI)
    __m256i x80 = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256i dummy = _mm256_setzero_si256();
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const int8_t *kp = kq + b * 64;
        const ActQ8LinBlock64 &qb = qh[b];
        __m256i ku0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp +  0)), x80);
        __m256i ku1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp + 32)), x80);
        __m256i p32 = avx2_dot_u8s8_pair_i32(
            ku0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q +  0)),
            ku1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q + 32)), dummy);
        int32_t s = hsum_epi32_avx2(p32) - qb.sum_x * 128;
        sum += float(s) * (qb.scale * ks[b] * attn_scale);
    }
    return sum;
#elif defined(CUCKOO_SIMD_AVX2)
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const int8_t *kp = kq + b * 64;
        const ActQ8LinBlock64 &qb = qh[b];
        __m256i sk0 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp +  0)),
                                       _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q +  0)));
        __m256i sk1 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp + 32)),
                                       _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q + 32)));
        __m256i p32 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.aq +  0)), sk0), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.aq + 32)), sk1), ones16));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(qb.scale * ks[b] * attn_scale), acc);
    }
    return hsum256_ps(acc);
#elif defined(CUCKOO_SIMD_NEON)
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const int8_t *kp = kq + b * 64;
        const ActQ8LinBlock64 &qb = qh[b];
        int32x4_t s = vdupq_n_s32(0);
        s = neon_dot_s8(s, vld1q_s8(kp +  0), vld1q_s8(qb.q +  0));
        s = neon_dot_s8(s, vld1q_s8(kp + 16), vld1q_s8(qb.q + 16));
        s = neon_dot_s8(s, vld1q_s8(kp + 32), vld1q_s8(qb.q + 32));
        s = neon_dot_s8(s, vld1q_s8(kp + 48), vld1q_s8(qb.q + 48));
        sum += float(vaddvq_s32(s)) * (qb.scale * ks[b] * attn_scale);
    }
    return sum;
#else
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const int8_t *kp = kq + b * 64;
        const int8_t *qp = qh[b].q;
        int32_t isum = 0;
        for (int i = 0; i < 64; ++i) isum += int32_t(kp[i]) * int32_t(qp[i]);
        sum += float(isum) * (qh[b].scale * ks[b] * attn_scale);
    }
    return sum;
#endif
}

// Pack 64 rotary floats into IEEE binary16 (preserves full FP16 precision on RoPE-rotated channels without block-quantization error)
inline void kv_pack_f16_64(const float *src, uint16_t *dst) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2) && (defined(__F16C__) || defined(_MSC_VER))
    for (; i + 8 <= 64; i += 8) {
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), 0));
    }
#elif defined(CUCKOO_SIMD_NEON) && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__))
    for (; i + 4 <= 64; i += 4) {
        vst1_f16(reinterpret_cast<__fp16 *>(dst + i), vcvt_f16_f32(vld1q_f32(src + i)));
    }
#endif
    for (; i < 64; ++i) dst[i] = f32_to_fp16(src[i]);
}

// 4-head GQA INT8 dot product on a 192-d NoPE block (`3 x 64` Q8_0):
// Used by CAT(0) 1-Pole (`m_H`) block-anchor scorer — loads 204 bytes ONCE across all 4 GQA heads!
inline void kv_dot_q8_192_4heads(
    const int8_t *pq_192,
    const float *ps_3,
    const ActQ8LinBlock64 qh_q8[4][4],
    float attn_scale,
    float out_s[4]
) {
#if defined(CUCKOO_X86_AVX512_VNNI)
    __m512i x80 = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i z512 = _mm512_setzero_si512();
    __m128 acc = _mm_setzero_ps();
    for (int b = 0; b < 3; ++b) {
        const int qb_idx = b + 1;
        __m512i ku = _mm512_xor_si512(_mm512_loadu_si512(pq_192 + b * 64), x80);
        __m512i p0 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh_q8[0][qb_idx].q64_ptr()));
        __m512i p1 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh_q8[1][qb_idx].q64_ptr()));
        __m512i p2 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh_q8[2][qb_idx].q64_ptr()));
        __m512i p3 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh_q8[3][qb_idx].q64_ptr()));
        __m128i bias = _mm_slli_epi32(_mm_set_epi32(qh_q8[3][qb_idx].sum_x, qh_q8[2][qb_idx].sum_x, qh_q8[1][qb_idx].sum_x, qh_q8[0][qb_idx].sum_x), 7);
        __m128i s4 = _mm_sub_epi32(hadd4_epi32_avx512(p0, p1, p2, p3), bias);
        __m128 qsc = _mm_set_ps(qh_q8[3][qb_idx].scale, qh_q8[2][qb_idx].scale, qh_q8[1][qb_idx].scale, qh_q8[0][qb_idx].scale);
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(qsc, _mm_set1_ps(ps_3[b] * attn_scale)), acc);
    }
    _mm_storeu_ps(out_s, acc);
#elif defined(CUCKOO_X86_VNNI)
    __m256i x80 = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256i dummy = _mm256_setzero_si256();
    __m128 acc = _mm_setzero_ps();
    for (int b = 0; b < 3; ++b) {
        const int8_t *kp = pq_192 + b * 64;
        const int qb_idx = b + 1;
        __m256i ku0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp +  0)), x80);
        __m256i ku1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp + 32)), x80);
        auto dot1 = [&](const ActQ8LinBlock64 &qb) -> __m256i {
            return avx2_dot_u8s8_pair_i32(
                ku0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q +  0)),
                ku1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q + 32)), dummy);
        };
        __m128i bias = _mm_slli_epi32(_mm_set_epi32(qh_q8[3][qb_idx].sum_x, qh_q8[2][qb_idx].sum_x, qh_q8[1][qb_idx].sum_x, qh_q8[0][qb_idx].sum_x), 7);
        __m128i s4 = _mm_sub_epi32(hadd4_epi32_avx2(dot1(qh_q8[0][qb_idx]), dot1(qh_q8[1][qb_idx]), dot1(qh_q8[2][qb_idx]), dot1(qh_q8[3][qb_idx])), bias);
        __m128 qsc = _mm_set_ps(qh_q8[3][qb_idx].scale, qh_q8[2][qb_idx].scale, qh_q8[1][qb_idx].scale, qh_q8[0][qb_idx].scale);
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(qsc, _mm_set1_ps(ps_3[b] * attn_scale)), acc);
    }
    _mm_storeu_ps(out_s, acc);
#elif defined(CUCKOO_SIMD_AVX2)
    __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc = _mm_setzero_ps();
    for (int b = 0; b < 3; ++b) {
        const int8_t *kp = pq_192 + b * 64;
        const int qb_idx = b + 1;
        __m256i k0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp +  0));
        __m256i k1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp + 32));
        auto dot1 = [&](const ActQ8LinBlock64 &qb) -> __m256i {
            __m256i sk0 = _mm256_sign_epi8(k0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q +  0)));
            __m256i sk1 = _mm256_sign_epi8(k1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q + 32)));
            __m256i aq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.aq +  0));
            __m256i aq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.aq + 32));
            return _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(aq0, sk0), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(aq1, sk1), ones16));
        };
        __m128i s4 = hadd4_epi32_avx2(dot1(qh_q8[0][qb_idx]), dot1(qh_q8[1][qb_idx]), dot1(qh_q8[2][qb_idx]), dot1(qh_q8[3][qb_idx]));
        __m128 qsc = _mm_set_ps(qh_q8[3][qb_idx].scale, qh_q8[2][qb_idx].scale, qh_q8[1][qb_idx].scale, qh_q8[0][qb_idx].scale);
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(qsc, _mm_set1_ps(ps_3[b] * attn_scale)), acc);
    }
    _mm_storeu_ps(out_s, acc);
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < 3; ++b) {
        const int8_t *kp = pq_192 + b * 64;
        const int qb_idx = b + 1;
        int8x16_t k0 = vld1q_s8(kp +  0), k1 = vld1q_s8(kp + 16);
        int8x16_t k2 = vld1q_s8(kp + 32), k3 = vld1q_s8(kp + 48);
        auto dot1 = [&](const ActQ8LinBlock64 &qb) -> int32x4_t {
            int32x4_t s = vdupq_n_s32(0);
            s = neon_dot_s8(s, k0, vld1q_s8(qb.q +  0));
            s = neon_dot_s8(s, k1, vld1q_s8(qb.q + 16));
            s = neon_dot_s8(s, k2, vld1q_s8(qb.q + 32));
            s = neon_dot_s8(s, k3, vld1q_s8(qb.q + 48));
            return s;
        };
        int32x4_t s0 = dot1(qh_q8[0][qb_idx]), s1 = dot1(qh_q8[1][qb_idx]);
        int32x4_t s2 = dot1(qh_q8[2][qb_idx]), s3 = dot1(qh_q8[3][qb_idx]);
        int32x4_t sums4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        float qsc_arr[4] = { qh_q8[0][qb_idx].scale, qh_q8[1][qb_idx].scale, qh_q8[2][qb_idx].scale, qh_q8[3][qb_idx].scale };
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sums4), vmulq_n_f32(vld1q_f32(qsc_arr), ps_3[b] * attn_scale));
    }
    vst1q_f32(out_s, acc);
#else
    for (int g = 0; g < 4; ++g) {
        float sum = 0.0f;
        for (int b = 0; b < 3; ++b) {
            const int8_t *kp = pq_192 + b * 64;
            const int8_t *qp = qh_q8[g][b + 1].q;
            int32_t isum = 0;
            for (int i = 0; i < 64; ++i) isum += int32_t(kp[i]) * int32_t(qp[i]);
            sum += float(isum) * (qh_q8[g][b + 1].scale * ps_3[b] * attn_scale);
        }
        out_s[g] = sum;
    }
#endif
}

// Hybrid 4-head GQA dot (`hd = 256`) with tightly packed trimmed NoPE-192 Q8 (`kq_192[0..191]`, `ks_3[0..2]`):
// Eliminates the dead 64-byte `[0..63]` hole in `k_q` and runs sequentially on head-major KV memory.
inline void kv_dot_rot64_f16_q8_nope192_4heads(
    const uint16_t *k_rot_f16,
    const int8_t *kq_192,
    const float *ks_3,
    const float qh_f32[4][256],
    const ActQ8LinBlock64 qh_q8[4][4],
    float attn_scale,
    float out_s[4]
) {
#if defined(CUCKOO_SIMD_AVX2)
    float rot_s[4] = {};
#if defined(__F16C__) || defined(_MSC_VER)
    __m256 ra0 = _mm256_setzero_ps(), ra1 = _mm256_setzero_ps();
    __m256 ra2 = _mm256_setzero_ps(), ra3 = _mm256_setzero_ps();
    for (int d = 0; d < 64; d += 8) {
        __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(k_rot_f16 + d)));
        ra0 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qh_f32[0] + d), ra0);
        ra1 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qh_f32[1] + d), ra1);
        ra2 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qh_f32[2] + d), ra2);
        ra3 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qh_f32[3] + d), ra3);
    }
    rot_s[0] = hsum256_ps(ra0); rot_s[1] = hsum256_ps(ra1);
    rot_s[2] = hsum256_ps(ra2); rot_s[3] = hsum256_ps(ra3);
#else
    for (int d = 0; d < 64; ++d) {
        float kv = fp16_to_f32(k_rot_f16[d]);
        for (int g = 0; g < 4; ++g) rot_s[g] += kv * qh_f32[g][d];
    }
#endif
    __m128 acc = _mm_mul_ps(_mm_loadu_ps(rot_s), _mm_set1_ps(attn_scale));
#if defined(CUCKOO_X86_AVX512_VNNI)
    __m512i x80 = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i z512 = _mm512_setzero_si512();
    for (int b = 0; b < 3; ++b) {
        const int qb_idx = b + 1;
        __m512i ku = _mm512_xor_si512(_mm512_loadu_si512(kq_192 + b * 64), x80);
        __m512i p0 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh_q8[0][qb_idx].q64_ptr()));
        __m512i p1 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh_q8[1][qb_idx].q64_ptr()));
        __m512i p2 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh_q8[2][qb_idx].q64_ptr()));
        __m512i p3 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh_q8[3][qb_idx].q64_ptr()));
        __m128i bias = _mm_slli_epi32(_mm_set_epi32(qh_q8[3][qb_idx].sum_x, qh_q8[2][qb_idx].sum_x, qh_q8[1][qb_idx].sum_x, qh_q8[0][qb_idx].sum_x), 7);
        __m128i s4 = _mm_sub_epi32(hadd4_epi32_avx512(p0, p1, p2, p3), bias);
        __m128 qsc = _mm_set_ps(qh_q8[3][qb_idx].scale, qh_q8[2][qb_idx].scale, qh_q8[1][qb_idx].scale, qh_q8[0][qb_idx].scale);
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(qsc, _mm_set1_ps(ks_3[b] * attn_scale)), acc);
    }
#elif defined(CUCKOO_X86_VNNI)
    __m256i x80 = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256i dummy = _mm256_setzero_si256();
    for (int b = 0; b < 3; ++b) {
        const int8_t *kp = kq_192 + b * 64;
        const int qb_idx = b + 1;
        __m256i ku0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp +  0)), x80);
        __m256i ku1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp + 32)), x80);
        auto dot1 = [&](const ActQ8LinBlock64 &qb) -> __m256i {
            return avx2_dot_u8s8_pair_i32(
                ku0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q +  0)),
                ku1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q + 32)), dummy);
        };
        __m128i bias = _mm_slli_epi32(_mm_set_epi32(qh_q8[3][qb_idx].sum_x, qh_q8[2][qb_idx].sum_x, qh_q8[1][qb_idx].sum_x, qh_q8[0][qb_idx].sum_x), 7);
        __m128i s4 = _mm_sub_epi32(hadd4_epi32_avx2(dot1(qh_q8[0][qb_idx]), dot1(qh_q8[1][qb_idx]), dot1(qh_q8[2][qb_idx]), dot1(qh_q8[3][qb_idx])), bias);
        __m128 qsc = _mm_set_ps(qh_q8[3][qb_idx].scale, qh_q8[2][qb_idx].scale, qh_q8[1][qb_idx].scale, qh_q8[0][qb_idx].scale);
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(qsc, _mm_set1_ps(ks_3[b] * attn_scale)), acc);
    }
#else
    __m256i ones16 = _mm256_set1_epi16(1);
    for (int b = 0; b < 3; ++b) {
        const int8_t *kp = kq_192 + b * 64;
        const int qb_idx = b + 1;
        __m256i k0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp +  0));
        __m256i k1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp + 32));
        auto dot1 = [&](const ActQ8LinBlock64 &qb) -> __m256i {
            __m256i sk0 = _mm256_sign_epi8(k0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q +  0)));
            __m256i sk1 = _mm256_sign_epi8(k1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q + 32)));
            __m256i aq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.aq +  0));
            __m256i aq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.aq + 32));
            return _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(aq0, sk0), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(aq1, sk1), ones16));
        };
        __m128i s4 = hadd4_epi32_avx2(dot1(qh_q8[0][qb_idx]), dot1(qh_q8[1][qb_idx]), dot1(qh_q8[2][qb_idx]), dot1(qh_q8[3][qb_idx]));
        __m128 qsc = _mm_set_ps(qh_q8[3][qb_idx].scale, qh_q8[2][qb_idx].scale, qh_q8[1][qb_idx].scale, qh_q8[0][qb_idx].scale);
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(qsc, _mm_set1_ps(ks_3[b] * attn_scale)), acc);
    }
#endif
    _mm_storeu_ps(out_s, acc);
#elif defined(CUCKOO_SIMD_NEON)
    float rot_s[4] = {};
#if defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__)
    float32x4_t ra0 = vdupq_n_f32(0.0f), ra1 = vdupq_n_f32(0.0f);
    float32x4_t ra2 = vdupq_n_f32(0.0f), ra3 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 64; d += 8) {
        float32x4_t kv0 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(k_rot_f16 + d + 0)));
        float32x4_t kv1 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(k_rot_f16 + d + 4)));
        ra0 = vfmaq_f32(vfmaq_f32(ra0, kv0, vld1q_f32(qh_f32[0] + d + 0)), kv1, vld1q_f32(qh_f32[0] + d + 4));
        ra1 = vfmaq_f32(vfmaq_f32(ra1, kv0, vld1q_f32(qh_f32[1] + d + 0)), kv1, vld1q_f32(qh_f32[1] + d + 4));
        ra2 = vfmaq_f32(vfmaq_f32(ra2, kv0, vld1q_f32(qh_f32[2] + d + 0)), kv1, vld1q_f32(qh_f32[2] + d + 4));
        ra3 = vfmaq_f32(vfmaq_f32(ra3, kv0, vld1q_f32(qh_f32[3] + d + 0)), kv1, vld1q_f32(qh_f32[3] + d + 4));
    }
    rot_s[0] = vaddvq_f32(ra0); rot_s[1] = vaddvq_f32(ra1);
    rot_s[2] = vaddvq_f32(ra2); rot_s[3] = vaddvq_f32(ra3);
#else
    for (int d = 0; d < 64; ++d) {
        float kv = fp16_to_f32(k_rot_f16[d]);
        for (int g = 0; g < 4; ++g) rot_s[g] += kv * qh_f32[g][d];
    }
#endif
    float32x4_t acc = vmulq_n_f32(vld1q_f32(rot_s), attn_scale);
    for (int b = 0; b < 3; ++b) {
        const int8_t *kp = kq_192 + b * 64;
        const int qb_idx = b + 1;
        int8x16_t k0 = vld1q_s8(kp +  0), k1 = vld1q_s8(kp + 16);
        int8x16_t k2 = vld1q_s8(kp + 32), k3 = vld1q_s8(kp + 48);
        auto dot1 = [&](const ActQ8LinBlock64 &qb) -> int32x4_t {
            int32x4_t s = vdupq_n_s32(0);
            s = neon_dot_s8(s, k0, vld1q_s8(qb.q +  0));
            s = neon_dot_s8(s, k1, vld1q_s8(qb.q + 16));
            s = neon_dot_s8(s, k2, vld1q_s8(qb.q + 32));
            s = neon_dot_s8(s, k3, vld1q_s8(qb.q + 48));
            return s;
        };
        int32x4_t s0 = dot1(qh_q8[0][qb_idx]), s1 = dot1(qh_q8[1][qb_idx]);
        int32x4_t s2 = dot1(qh_q8[2][qb_idx]), s3 = dot1(qh_q8[3][qb_idx]);
        int32x4_t sums4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        float qsc_arr[4] = { qh_q8[0][qb_idx].scale, qh_q8[1][qb_idx].scale, qh_q8[2][qb_idx].scale, qh_q8[3][qb_idx].scale };
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sums4), vmulq_n_f32(vld1q_f32(qsc_arr), ks_3[b] * attn_scale));
    }
    vst1q_f32(out_s, acc);
#else
    for (int g = 0; g < 4; ++g) {
        float sum = 0.0f;
        for (int d = 0; d < 64; ++d) sum += fp16_to_f32(k_rot_f16[d]) * qh_f32[g][d];
        sum *= attn_scale;
        for (int b = 0; b < 3; ++b) {
            const int8_t *kp = kq_192 + b * 64;
            const int8_t *qp = qh_q8[g][b + 1].q;
            int32_t isum = 0;
            for (int i = 0; i < 64; ++i) isum += int32_t(kp[i]) * int32_t(qp[i]);
            sum += float(isum) * (qh_q8[g][b + 1].scale * ks_3[b] * attn_scale);
        }
        out_s[g] = sum;
    }
#endif
}

// Hybrid 4-head GQA dot (`hd = 256`): FP16 on rotary `[0..63]` + hardware INT8 on unrotated `[64..255]` (`3 x 64`)
inline void kv_dot_rot64_f16_q8_192_4heads(
    const uint16_t *k_rot_f16,
    const int8_t *kq_all,
    const float *ks_all,
    const float qh_f32[4][256],
    const ActQ8LinBlock64 qh_q8[4][4],
    float attn_scale,
    float out_s[4]
) {
#if defined(CUCKOO_SIMD_AVX2)
    float rot_s[4] = {};
#if defined(__F16C__) || defined(_MSC_VER)
    __m256 ra0 = _mm256_setzero_ps(), ra1 = _mm256_setzero_ps();
    __m256 ra2 = _mm256_setzero_ps(), ra3 = _mm256_setzero_ps();
    for (int d = 0; d < 64; d += 8) {
        __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(k_rot_f16 + d)));
        ra0 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qh_f32[0] + d), ra0);
        ra1 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qh_f32[1] + d), ra1);
        ra2 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qh_f32[2] + d), ra2);
        ra3 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qh_f32[3] + d), ra3);
    }
    rot_s[0] = hsum256_ps(ra0); rot_s[1] = hsum256_ps(ra1);
    rot_s[2] = hsum256_ps(ra2); rot_s[3] = hsum256_ps(ra3);
#else
    for (int d = 0; d < 64; ++d) {
        float kv = fp16_to_f32(k_rot_f16[d]);
        for (int g = 0; g < 4; ++g) rot_s[g] += kv * qh_f32[g][d];
    }
#endif
    __m128 acc = _mm_mul_ps(_mm_loadu_ps(rot_s), _mm_set1_ps(attn_scale));
#if defined(CUCKOO_X86_AVX512_VNNI)
    __m512i x80 = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i z512 = _mm512_setzero_si512();
    for (int b = 1; b < 4; ++b) {
        __m512i ku = _mm512_xor_si512(_mm512_loadu_si512(kq_all + b * 64), x80);
        __m512i p0 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh_q8[0][b].q64_ptr()));
        __m512i p1 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh_q8[1][b].q64_ptr()));
        __m512i p2 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh_q8[2][b].q64_ptr()));
        __m512i p3 = _mm512_dpbusd_epi32(z512, ku, _mm512_loadu_si512(qh_q8[3][b].q64_ptr()));
        __m128i bias = _mm_slli_epi32(_mm_set_epi32(qh_q8[3][b].sum_x, qh_q8[2][b].sum_x, qh_q8[1][b].sum_x, qh_q8[0][b].sum_x), 7);
        __m128i s4 = _mm_sub_epi32(hadd4_epi32_avx512(p0, p1, p2, p3), bias);
        __m128 qsc = _mm_set_ps(qh_q8[3][b].scale, qh_q8[2][b].scale, qh_q8[1][b].scale, qh_q8[0][b].scale);
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(qsc, _mm_set1_ps(ks_all[b] * attn_scale)), acc);
    }
#elif defined(CUCKOO_X86_VNNI)
    __m256i x80 = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256i dummy = _mm256_setzero_si256();
    for (int b = 1; b < 4; ++b) {
        const int8_t *kp = kq_all + b * 64;
        __m256i ku0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp +  0)), x80);
        __m256i ku1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp + 32)), x80);
        auto dot1 = [&](const ActQ8LinBlock64 &qb) -> __m256i {
            return avx2_dot_u8s8_pair_i32(
                ku0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q +  0)),
                ku1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q + 32)), dummy);
        };
        __m128i bias = _mm_slli_epi32(_mm_set_epi32(qh_q8[3][b].sum_x, qh_q8[2][b].sum_x, qh_q8[1][b].sum_x, qh_q8[0][b].sum_x), 7);
        __m128i s4 = _mm_sub_epi32(hadd4_epi32_avx2(dot1(qh_q8[0][b]), dot1(qh_q8[1][b]), dot1(qh_q8[2][b]), dot1(qh_q8[3][b])), bias);
        __m128 qsc = _mm_set_ps(qh_q8[3][b].scale, qh_q8[2][b].scale, qh_q8[1][b].scale, qh_q8[0][b].scale);
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(qsc, _mm_set1_ps(ks_all[b] * attn_scale)), acc);
    }
#else
    __m256i ones16 = _mm256_set1_epi16(1);
    for (int b = 1; b < 4; ++b) {
        const int8_t *kp = kq_all + b * 64;
        __m256i k0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp +  0));
        __m256i k1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp + 32));
        auto dot1 = [&](const ActQ8LinBlock64 &qb) -> __m256i {
            __m256i sk0 = _mm256_sign_epi8(k0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q +  0)));
            __m256i sk1 = _mm256_sign_epi8(k1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.q + 32)));
            __m256i aq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.aq +  0));
            __m256i aq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qb.aq + 32));
            return _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(aq0, sk0), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(aq1, sk1), ones16));
        };
        __m128i s4 = hadd4_epi32_avx2(dot1(qh_q8[0][b]), dot1(qh_q8[1][b]), dot1(qh_q8[2][b]), dot1(qh_q8[3][b]));
        __m128 qsc = _mm_set_ps(qh_q8[3][b].scale, qh_q8[2][b].scale, qh_q8[1][b].scale, qh_q8[0][b].scale);
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(qsc, _mm_set1_ps(ks_all[b] * attn_scale)), acc);
    }
#endif
    _mm_storeu_ps(out_s, acc);
#elif defined(CUCKOO_SIMD_NEON)
    float rot_s[4] = {};
#if defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__)
    float32x4_t ra0 = vdupq_n_f32(0.0f), ra1 = vdupq_n_f32(0.0f);
    float32x4_t ra2 = vdupq_n_f32(0.0f), ra3 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 64; d += 8) {
        float32x4_t kv0 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(k_rot_f16 + d + 0)));
        float32x4_t kv1 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(k_rot_f16 + d + 4)));
        ra0 = vfmaq_f32(vfmaq_f32(ra0, kv0, vld1q_f32(qh_f32[0] + d + 0)), kv1, vld1q_f32(qh_f32[0] + d + 4));
        ra1 = vfmaq_f32(vfmaq_f32(ra1, kv0, vld1q_f32(qh_f32[1] + d + 0)), kv1, vld1q_f32(qh_f32[1] + d + 4));
        ra2 = vfmaq_f32(vfmaq_f32(ra2, kv0, vld1q_f32(qh_f32[2] + d + 0)), kv1, vld1q_f32(qh_f32[2] + d + 4));
        ra3 = vfmaq_f32(vfmaq_f32(ra3, kv0, vld1q_f32(qh_f32[3] + d + 0)), kv1, vld1q_f32(qh_f32[3] + d + 4));
    }
    rot_s[0] = vaddvq_f32(ra0); rot_s[1] = vaddvq_f32(ra1);
    rot_s[2] = vaddvq_f32(ra2); rot_s[3] = vaddvq_f32(ra3);
#else
    for (int d = 0; d < 64; ++d) {
        float kv = fp16_to_f32(k_rot_f16[d]);
        for (int g = 0; g < 4; ++g) rot_s[g] += kv * qh_f32[g][d];
    }
#endif
    float32x4_t acc = vmulq_n_f32(vld1q_f32(rot_s), attn_scale);
    for (int b = 1; b < 4; ++b) {
        const int8_t *kp = kq_all + b * 64;
        int8x16_t k0 = vld1q_s8(kp +  0), k1 = vld1q_s8(kp + 16);
        int8x16_t k2 = vld1q_s8(kp + 32), k3 = vld1q_s8(kp + 48);
        auto dot1 = [&](const ActQ8LinBlock64 &qb) -> int32x4_t {
            int32x4_t s = vdupq_n_s32(0);
            s = neon_dot_s8(s, k0, vld1q_s8(qb.q +  0));
            s = neon_dot_s8(s, k1, vld1q_s8(qb.q + 16));
            s = neon_dot_s8(s, k2, vld1q_s8(qb.q + 32));
            s = neon_dot_s8(s, k3, vld1q_s8(qb.q + 48));
            return s;
        };
        int32x4_t s0 = dot1(qh_q8[0][b]), s1 = dot1(qh_q8[1][b]);
        int32x4_t s2 = dot1(qh_q8[2][b]), s3 = dot1(qh_q8[3][b]);
        int32x4_t sums4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        float qsc_arr[4] = { qh_q8[0][b].scale, qh_q8[1][b].scale, qh_q8[2][b].scale, qh_q8[3][b].scale };
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sums4), vmulq_n_f32(vld1q_f32(qsc_arr), ks_all[b] * attn_scale));
    }
    vst1q_f32(out_s, acc);
#else
    for (int g = 0; g < 4; ++g) {
        float sum = 0.0f;
        for (int d = 0; d < 64; ++d) sum += fp16_to_f32(k_rot_f16[d]) * qh_f32[g][d];
        sum *= attn_scale;
        for (int b = 1; b < 4; ++b) {
            const int8_t *kp = kq_all + b * 64;
            const int8_t *qp = qh_q8[g][b].q;
            int32_t isum = 0;
            for (int i = 0; i < 64; ++i) isum += int32_t(kp[i]) * int32_t(qp[i]);
            sum += float(isum) * (qh_q8[g][b].scale * ks_all[b] * attn_scale);
        }
        out_s[g] = sum;
    }
#endif
}

inline float kv_dot_rot64_f16_q8_tail_1head(
    const uint16_t *k_rot_f16,
    const int8_t *kq_all,
    const float *ks_all,
    const float *qh_f32,
    const ActQ8LinBlock64 *qh_q8,
    int nb_total,
    float attn_scale
) {
    float rot = 0.0f;
#if defined(CUCKOO_SIMD_AVX2) && (defined(__F16C__) || defined(_MSC_VER))
    __m256 ra = _mm256_setzero_ps();
    for (int d = 0; d < 64; d += 8) {
        ra = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(k_rot_f16 + d))),
                             _mm256_loadu_ps(qh_f32 + d), ra);
    }
    rot = hsum256_ps(ra);
#elif defined(CUCKOO_SIMD_NEON) && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__))
    float32x4_t ra = vdupq_n_f32(0.0f);
    for (int d = 0; d < 64; d += 8) {
        ra = vfmaq_f32(ra, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(k_rot_f16 + d + 0))), vld1q_f32(qh_f32 + d + 0));
        ra = vfmaq_f32(ra, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(k_rot_f16 + d + 4))), vld1q_f32(qh_f32 + d + 4));
    }
    rot = vaddvq_f32(ra);
#else
    for (int d = 0; d < 64; ++d) rot += fp16_to_f32(k_rot_f16[d]) * qh_f32[d];
#endif
    float tail = (nb_total > 1) ? kv_dot_q8_1head(kq_all + 64, ks_all + 1, qh_q8 + 1, nb_total - 1, attn_scale) : 0.0f;
    return rot * attn_scale + tail;
}

inline float kv_dot_rot64_f16_q8_nope_1head(
    const uint16_t *k_rot_f16,
    const int8_t *kq_nope,
    const float *ks_nope,
    const float *qh_f32,
    const ActQ8LinBlock64 *qh_q8,
    int nb_nope,
    float attn_scale
) {
    float rot = 0.0f;
#if defined(CUCKOO_SIMD_AVX2) && (defined(__F16C__) || defined(_MSC_VER))
    __m256 ra = _mm256_setzero_ps();
    for (int d = 0; d < 64; d += 8) {
        ra = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(k_rot_f16 + d))),
                             _mm256_loadu_ps(qh_f32 + d), ra);
    }
    rot = hsum256_ps(ra);
#elif defined(CUCKOO_SIMD_NEON) && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__))
    float32x4_t ra = vdupq_n_f32(0.0f);
    for (int d = 0; d < 64; d += 8) {
        ra = vfmaq_f32(ra, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(k_rot_f16 + d + 0))), vld1q_f32(qh_f32 + d + 0));
        ra = vfmaq_f32(ra, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(k_rot_f16 + d + 4))), vld1q_f32(qh_f32 + d + 4));
    }
    rot = vaddvq_f32(ra);
#else
    for (int d = 0; d < 64; ++d) rot += fp16_to_f32(k_rot_f16[d]) * qh_f32[d];
#endif
    float tail = (nb_nope > 0) ? kv_dot_q8_1head(kq_nope, ks_nope, qh_q8 + 1, nb_nope, attn_scale) : 0.0f;
    return rot * attn_scale + tail;
}

// 4-head GQA value accumulation (`hd = 256`): unpacks `vq` int8 -> float32 ONCE across all 4 GQA heads!
inline void kv_add_v_4heads_hd256(
    const int8_t *vq,
    const float *vs,
    const float probs[4],
    float *oh0, float *oh1, float *oh2, float *oh3
) {
#if defined(CUCKOO_SIMD_AVX2)
    for (int b = 0; b < 4; ++b) {
        float sc = vs[b];
        __m256 a0 = _mm256_set1_ps(probs[0] * sc), a1 = _mm256_set1_ps(probs[1] * sc);
        __m256 a2 = _mm256_set1_ps(probs[2] * sc), a3 = _mm256_set1_ps(probs[3] * sc);
        const int8_t *vp = vq + b * 64;
        for (int q = 0; q < 64; q += 16) {
            __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(vp + q));
            __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16));
            __m256 wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8)));
            int off = b * 64 + q;
            _mm256_storeu_ps(oh0 + off + 0, _mm256_fmadd_ps(a0, wf0, _mm256_loadu_ps(oh0 + off + 0)));
            _mm256_storeu_ps(oh0 + off + 8, _mm256_fmadd_ps(a0, wf1, _mm256_loadu_ps(oh0 + off + 8)));
            _mm256_storeu_ps(oh1 + off + 0, _mm256_fmadd_ps(a1, wf0, _mm256_loadu_ps(oh1 + off + 0)));
            _mm256_storeu_ps(oh1 + off + 8, _mm256_fmadd_ps(a1, wf1, _mm256_loadu_ps(oh1 + off + 8)));
            _mm256_storeu_ps(oh2 + off + 0, _mm256_fmadd_ps(a2, wf0, _mm256_loadu_ps(oh2 + off + 0)));
            _mm256_storeu_ps(oh2 + off + 8, _mm256_fmadd_ps(a2, wf1, _mm256_loadu_ps(oh2 + off + 8)));
            _mm256_storeu_ps(oh3 + off + 0, _mm256_fmadd_ps(a3, wf0, _mm256_loadu_ps(oh3 + off + 0)));
            _mm256_storeu_ps(oh3 + off + 8, _mm256_fmadd_ps(a3, wf1, _mm256_loadu_ps(oh3 + off + 8)));
        }
    }
#elif defined(CUCKOO_SIMD_NEON)
    for (int b = 0; b < 4; ++b) {
        float sc = vs[b];
        float32x4_t a0 = vdupq_n_f32(probs[0] * sc), a1 = vdupq_n_f32(probs[1] * sc);
        float32x4_t a2 = vdupq_n_f32(probs[2] * sc), a3 = vdupq_n_f32(probs[3] * sc);
        const int8_t *vp = vq + b * 64;
        for (int q = 0; q < 64; q += 16) {
            int8x16_t v16 = vld1q_s8(vp + q);
            int16x8_t lo16 = vmovl_s8(vget_low_s8(v16));
            int16x8_t hi16 = vmovl_s8(vget_high_s8(v16));
            float32x4_t wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
            float32x4_t wf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
            float32x4_t wf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
            float32x4_t wf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
            int off = b * 64 + q;
            auto fma16 = [&](float *oh, float32x4_t a) {
                vst1q_f32(oh + off +  0, vfmaq_f32(vld1q_f32(oh + off +  0), a, wf0));
                vst1q_f32(oh + off +  4, vfmaq_f32(vld1q_f32(oh + off +  4), a, wf1));
                vst1q_f32(oh + off +  8, vfmaq_f32(vld1q_f32(oh + off +  8), a, wf2));
                vst1q_f32(oh + off + 12, vfmaq_f32(vld1q_f32(oh + off + 12), a, wf3));
            };
            fma16(oh0, a0); fma16(oh1, a1); fma16(oh2, a2); fma16(oh3, a3);
        }
    }
#else
    float *ohs[4] = { oh0, oh1, oh2, oh3 };
    for (int b = 0; b < 4; ++b) {
        const int8_t *vp = vq + b * 64;
        for (int g = 0; g < 4; ++g) {
            float a = probs[g] * vs[b];
            float *ob = ohs[g] + b * 64;
            for (int i = 0; i < 64; ++i) ob[i] += a * float(vp[i]);
        }
    }
#endif
}

inline void kv_add_v_1head(const int8_t *vq, const float *vs, int nb, float prob, float *oh) {
#if defined(CUCKOO_SIMD_AVX2)
    for (int b = 0; b < nb; ++b) {
        __m256 a = _mm256_set1_ps(prob * vs[b]);
        const int8_t *vp = vq + b * 64;
        for (int q = 0; q < 64; q += 16) {
            __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(vp + q));
            __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16));
            __m256 wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8)));
            int off = b * 64 + q;
            _mm256_storeu_ps(oh + off + 0, _mm256_fmadd_ps(a, wf0, _mm256_loadu_ps(oh + off + 0)));
            _mm256_storeu_ps(oh + off + 8, _mm256_fmadd_ps(a, wf1, _mm256_loadu_ps(oh + off + 8)));
        }
    }
#elif defined(CUCKOO_SIMD_NEON)
    for (int b = 0; b < nb; ++b) {
        float32x4_t a = vdupq_n_f32(prob * vs[b]);
        const int8_t *vp = vq + b * 64;
        for (int q = 0; q < 64; q += 16) {
            int8x16_t v16 = vld1q_s8(vp + q);
            int16x8_t lo16 = vmovl_s8(vget_low_s8(v16));
            int16x8_t hi16 = vmovl_s8(vget_high_s8(v16));
            int off = b * 64 + q;
            vst1q_f32(oh + off +  0, vfmaq_f32(vld1q_f32(oh + off +  0), a, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)))));
            vst1q_f32(oh + off +  4, vfmaq_f32(vld1q_f32(oh + off +  4), a, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)))));
            vst1q_f32(oh + off +  8, vfmaq_f32(vld1q_f32(oh + off +  8), a, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)))));
            vst1q_f32(oh + off + 12, vfmaq_f32(vld1q_f32(oh + off + 12), a, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)))));
        }
    }
#else
    for (int b = 0; b < nb; ++b) {
        float a = prob * vs[b];
        const int8_t *vp = vq + b * 64;
        float *ob = oh + b * 64;
        for (int i = 0; i < 64; ++i) ob[i] += a * float(vp[i]);
    }
#endif
}

// SIMD vector norms (RMSNorm unit / weighted / L2-norm)
inline float simd_sum_sq(const float *x, int n) {
#if defined(CUCKOO_SIMD_AVX2)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(x + i + 0);
        __m256 v1 = _mm256_loadu_ps(x + i + 8);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
    }
    float ss = hsum256_ps(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) ss += x[i] * x[i];
    return ss;
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t v0 = vld1q_f32(x + i + 0);
        float32x4_t v1 = vld1q_f32(x + i + 4);
        s0 = vfmaq_f32(s0, v0, v0);
        s1 = vfmaq_f32(s1, v1, v1);
    }
    float ss = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; ++i) ss += x[i] * x[i];
    return ss;
#else
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    return ss;
#endif
}

inline void simd_rms_norm_unit(const float *x, float *out, int n, float eps) {
    float inv = 1.0f / std::sqrt(simd_sum_sq(x, n) / float(n) + eps);
#if defined(CUCKOO_SIMD_AVX2)
    __m256 vi = _mm256_set1_ps(inv);
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vi));
    for (; i < n; ++i) out[i] = x[i] * inv;
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t vi = vdupq_n_f32(inv);
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vmulq_f32(vld1q_f32(x + i), vi));
    for (; i < n; ++i) out[i] = x[i] * inv;
#else
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv;
#endif
}

inline void simd_rms_norm_vec(const float *x, const float *w, float *out, int n, float eps) {
    float inv = 1.0f / std::sqrt(simd_sum_sq(x, n) / float(n) + eps);
#if defined(CUCKOO_SIMD_AVX2)
    __m256 vi = _mm256_set1_ps(inv);
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vi), _mm256_loadu_ps(w + i)));
    for (; i < n; ++i) out[i] = x[i] * inv * w[i];
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t vi = vdupq_n_f32(inv);
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vi), vld1q_f32(w + i)));
    for (; i < n; ++i) out[i] = x[i] * inv * w[i];
#else
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
#endif
}

inline void simd_rms_norm_inplace(float *x, const float *w, int n, float eps) {
    simd_rms_norm_vec(x, w, x, n, eps);
}

inline void simd_l2_norm_inplace(float *x, int n, float eps, float scale) {
    float inv = scale / std::sqrt(simd_sum_sq(x, n) + eps);
#if defined(CUCKOO_SIMD_AVX2)
    __m256 vi = _mm256_set1_ps(inv);
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vi));
    for (; i < n; ++i) x[i] *= inv;
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t vi = vdupq_n_f32(inv);
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vi));
    for (; i < n; ++i) x[i] *= inv;
#else
    for (int i = 0; i < n; ++i) x[i] *= inv;
#endif
}

// Scalar reference for Q8_0_G64 (66 bytes / 64 weights: 64B int8 + 2B fp16 scale)
template <int MB>
inline void dot_q8_0_row_m_scalar(const uint8_t *row_ptr, const float *X, int stride_C, int n_blocks, float *out) {
    float acc[MB] = {};
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 66;
        const int8_t *wq = reinterpret_cast<const int8_t *>(bp);
        uint16_t sc_u16;
        std::memcpy(&sc_u16, bp + 64, 2);
        float sc = fp16_to_f32(sc_u16);
        float bsum[MB] = {};
        for (int m = 0; m < MB; ++m) {
            const float *xb = X + size_t(m) * stride_C + b * 64;
            float s = 0.0f;
            for (int i = 0; i < 64; ++i) s += float(wq[i]) * xb[i];
            bsum[m] = s;
        }
        for (int m = 0; m < MB; ++m) acc[m] += bsum[m] * sc;
    }
    for (int m = 0; m < MB; ++m) out[m] = acc[m];
}

inline float dot_q8_0_row_scalar(const uint8_t *row_ptr, const float *x, int n_blocks) {
    float r = 0.0f;
    dot_q8_0_row_m_scalar<1>(row_ptr, x, 0, n_blocks, &r);
    return r;
}

// =============================================================================
// 1. Q4_LUT16_G64 (34 bytes / 64 weights) — Scalar reference + AVX2 + NEON
//    Templated over MB in {1, 2, 3, 4}: loads & unpacks each weight block ONCE!
// =============================================================================
template <int MB>
inline void dot_q4_lut16_row_m_scalar(const uint8_t *row_ptr, const float *X, int stride_C, int n_blocks, const float *lut16, float *out) {
    float acc[MB] = {};
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 34;
        uint16_t sc_u16;
        std::memcpy(&sc_u16, bp + 32, 2);
        float sc = fp16_to_f32(sc_u16);
        float bsum[MB] = {};
        for (int k = 0; k < 32; ++k) {
            uint8_t byte = bp[k];
            float w0 = lut16[byte & 0x0Fu];
            float w1 = lut16[byte >> 4];
            for (int m = 0; m < MB; ++m) {
                const float *xb = X + size_t(m) * stride_C + b * 64;
                bsum[m] += w0 * xb[2 * k] + w1 * xb[2 * k + 1];
            }
        }
        for (int m = 0; m < MB; ++m) acc[m] += bsum[m] * sc;
    }
    for (int m = 0; m < MB; ++m) out[m] = acc[m];
}

inline float dot_q4_lut16_row_scalar(const uint8_t *row_ptr, const float *x, int n_blocks, const float *lut16) {
    float r = 0.0f;
    dot_q4_lut16_row_m_scalar<1>(row_ptr, x, 0, n_blocks, lut16, &r);
    return r;
}

template <int MB>
inline void saxpy_q4_lut16_col_m_scalar(const uint8_t *col_ptr, const float *x_vals, float *Y, int stride_R, int b0, int b1, const float *lut16) {
    for (int b = b0; b < b1; ++b) {
        const uint8_t *bp = col_ptr + size_t(b) * 34;
        uint16_t sc_u16;
        std::memcpy(&sc_u16, bp + 32, 2);
        float sc = fp16_to_f32(sc_u16);
        float alpha[MB];
        for (int m = 0; m < MB; ++m) alpha[m] = x_vals[m] * sc;
        for (int k = 0; k < 32; ++k) {
            uint8_t byte = bp[k];
            float w0 = lut16[byte & 0x0Fu];
            float w1 = lut16[byte >> 4];
            for (int m = 0; m < MB; ++m) {
                float *yb = Y + size_t(m) * stride_R + b * 64;
                yb[2 * k]     += alpha[m] * w0;
                yb[2 * k + 1] += alpha[m] * w1;
            }
        }
    }
}

inline void saxpy_q4_lut16_col_scalar(const uint8_t *col_ptr, float x_val, float *y, int b0, int b1, const float *lut16) {
    saxpy_q4_lut16_col_m_scalar<1>(col_ptr, &x_val, y, 0, b0, b1, lut16);
}

#if defined(CUCKOO_SIMD_AVX2)
template <int MB>
inline void dot_q4_lut16_row_m_avx2(const uint8_t *row_ptr, const float *X, int stride_C, int n_blocks, const float *lut16, float *out) {
    __m256 v_acc[MB];
    for (int m = 0; m < MB; ++m) v_acc[m] = _mm256_setzero_ps();
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 34;
        uint16_t sc_u16;
        std::memcpy(&sc_u16, bp + 32, 2);
        __m256 v_sc = _mm256_set1_ps(fp16_to_f32(sc_u16));
        __m256 bsum0[MB], bsum1[MB];
        for (int m = 0; m < MB; ++m) { bsum0[m] = _mm256_setzero_ps(); bsum1[m] = _mm256_setzero_ps(); }
        for (int k = 0; k < 32; k += 8) {
            uint8_t b0 = bp[k + 0], b1 = bp[k + 1], b2 = bp[k + 2], b3 = bp[k + 3];
            uint8_t b4 = bp[k + 4], b5 = bp[k + 5], b6 = bp[k + 6], b7 = bp[k + 7];
            __m256 w0 = _mm256_set_ps(
                lut16[b3 >> 4], lut16[b3 & 15], lut16[b2 >> 4], lut16[b2 & 15],
                lut16[b1 >> 4], lut16[b1 & 15], lut16[b0 >> 4], lut16[b0 & 15]);
            __m256 w1 = _mm256_set_ps(
                lut16[b7 >> 4], lut16[b7 & 15], lut16[b6 >> 4], lut16[b6 & 15],
                lut16[b5 >> 4], lut16[b5 & 15], lut16[b4 >> 4], lut16[b4 & 15]);
            for (int m = 0; m < MB; ++m) {
                const float *xb = X + size_t(m) * stride_C + b * 64;
                bsum0[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 2 * k), bsum0[m]);
                bsum1[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 2 * k + 8), bsum1[m]);
            }
        }
        for (int m = 0; m < MB; ++m) {
            v_acc[m] = _mm256_fmadd_ps(_mm256_add_ps(bsum0[m], bsum1[m]), v_sc, v_acc[m]);
        }
    }
    for (int m = 0; m < MB; ++m) out[m] = hsum256_ps(v_acc[m]);
}

inline float dot_q4_lut16_row_avx2(const uint8_t *row_ptr, const float *x, int n_blocks, const float *lut16) {
    float r = 0.0f;
    dot_q4_lut16_row_m_avx2<1>(row_ptr, x, 0, n_blocks, lut16, &r);
    return r;
}

template <int MB>
inline void saxpy_q4_lut16_col_m_avx2(const uint8_t *col_ptr, const float *x_vals, float *Y, int stride_R, int b0, int b1, const float *lut16) {
    for (int b = b0; b < b1; ++b) {
        const uint8_t *bp = col_ptr + size_t(b) * 34;
        uint16_t sc_u16;
        std::memcpy(&sc_u16, bp + 32, 2);
        float sc = fp16_to_f32(sc_u16);
        __m256 va[MB];
        for (int m = 0; m < MB; ++m) va[m] = _mm256_set1_ps(x_vals[m] * sc);
        for (int k = 0; k < 32; k += 4) {
            uint8_t c0 = bp[k + 0], c1 = bp[k + 1], c2 = bp[k + 2], c3 = bp[k + 3];
            __m256 w = _mm256_set_ps(
                lut16[c3 >> 4], lut16[c3 & 15], lut16[c2 >> 4], lut16[c2 & 15],
                lut16[c1 >> 4], lut16[c1 & 15], lut16[c0 >> 4], lut16[c0 & 15]);
            for (int m = 0; m < MB; ++m) {
                float *yb = Y + size_t(m) * stride_R + b * 64;
                __m256 yv = _mm256_loadu_ps(yb + 2 * k);
                _mm256_storeu_ps(yb + 2 * k, _mm256_fmadd_ps(va[m], w, yv));
            }
        }
    }
}

inline void saxpy_q4_lut16_col_avx2(const uint8_t *col_ptr, float x_val, float *y, int b0, int b1, const float *lut16) {
    saxpy_q4_lut16_col_m_avx2<1>(col_ptr, &x_val, y, 0, b0, b1, lut16);
}
#endif

#if defined(CUCKOO_SIMD_NEON)
template <int MB>
inline void dot_q4_lut16_row_m_neon(const uint8_t *row_ptr, const float *X, int stride_C, int n_blocks, const float *lut16, float *out) {
    float32x4_t v_acc[MB];
    for (int m = 0; m < MB; ++m) v_acc[m] = vdupq_n_f32(0.0f);
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 34;
        uint16_t sc_u16;
        std::memcpy(&sc_u16, bp + 32, 2);
        float32x4_t v_sc = vdupq_n_f32(fp16_to_f32(sc_u16));
        float32x4_t s0[MB], s1[MB];
        for (int m = 0; m < MB; ++m) { s0[m] = vdupq_n_f32(0.0f); s1[m] = vdupq_n_f32(0.0f); }
        for (int k = 0; k < 32; k += 4) {
            uint8_t b0 = bp[k + 0], b1 = bp[k + 1], b2 = bp[k + 2], b3 = bp[k + 3];
            float tmp0[4] = { lut16[b0 & 15], lut16[b0 >> 4], lut16[b1 & 15], lut16[b1 >> 4] };
            float tmp1[4] = { lut16[b2 & 15], lut16[b2 >> 4], lut16[b3 & 15], lut16[b3 >> 4] };
            float32x4_t w0 = vld1q_f32(tmp0);
            float32x4_t w1 = vld1q_f32(tmp1);
            for (int m = 0; m < MB; ++m) {
                const float *xb = X + size_t(m) * stride_C + b * 64;
                s0[m] = vfmaq_f32(s0[m], w0, vld1q_f32(xb + 2 * k));
                s1[m] = vfmaq_f32(s1[m], w1, vld1q_f32(xb + 2 * k + 4));
            }
        }
        for (int m = 0; m < MB; ++m) v_acc[m] = vfmaq_f32(v_acc[m], vaddq_f32(s0[m], s1[m]), v_sc);
    }
    for (int m = 0; m < MB; ++m) out[m] = vaddvq_f32(v_acc[m]);
}

inline float dot_q4_lut16_row_neon(const uint8_t *row_ptr, const float *x, int n_blocks, const float *lut16) {
    float r = 0.0f;
    dot_q4_lut16_row_m_neon<1>(row_ptr, x, 0, n_blocks, lut16, &r);
    return r;
}

template <int MB>
inline void saxpy_q4_lut16_col_m_neon(const uint8_t *col_ptr, const float *x_vals, float *Y, int stride_R, int b0, int b1, const float *lut16) {
    for (int b = b0; b < b1; ++b) {
        const uint8_t *bp = col_ptr + size_t(b) * 34;
        uint16_t sc_u16;
        std::memcpy(&sc_u16, bp + 32, 2);
        float sc = fp16_to_f32(sc_u16);
        float32x4_t va[MB];
        for (int m = 0; m < MB; ++m) va[m] = vdupq_n_f32(x_vals[m] * sc);
        for (int k = 0; k < 32; k += 2) {
            uint8_t c0 = bp[k + 0], c1 = bp[k + 1];
            float tmp[4] = { lut16[c0 & 15], lut16[c0 >> 4], lut16[c1 & 15], lut16[c1 >> 4] };
            float32x4_t w = vld1q_f32(tmp);
            for (int m = 0; m < MB; ++m) {
                float *yb = Y + size_t(m) * stride_R + b * 64;
                vst1q_f32(yb + 2 * k, vfmaq_f32(vld1q_f32(yb + 2 * k), va[m], w));
            }
        }
    }
}

inline void saxpy_q4_lut16_col_neon(const uint8_t *col_ptr, float x_val, float *y, int b0, int b1, const float *lut16) {
    saxpy_q4_lut16_col_m_neon<1>(col_ptr, &x_val, y, 0, b0, b1, lut16);
}
#endif

// =============================================================================
// 2. Q3_VQ256_G64 (26 bytes / 64 weights, 2 KB L1 codebook) — Scalar + AVX2 + NEON
// =============================================================================
template <int MB>
inline void dot_q3_vq256_row_m_scalar(const uint8_t *row_ptr, const float *X, int stride_C, int n_blocks, const float *vq256, float *out) {
    float acc[MB] = {};
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 26;
        uint64_t signs;
        uint16_t sc_u16;
        std::memcpy(&signs, bp, 8);
        std::memcpy(&sc_u16, bp + 24, 2);
        float sc = fp16_to_f32(sc_u16);
        const uint8_t *idxs = bp + 8;
        float bsum[MB] = {};
        for (int q = 0; q < 16; ++q) {
            const float *c4 = vq256 + size_t(idxs[q]) * 4;
            uint64_t sb = (signs >> (4 * q)) & 0xFu;
            float s0 = (sb & 1u) ? -c4[0] : c4[0];
            float s1 = (sb & 2u) ? -c4[1] : c4[1];
            float s2 = (sb & 4u) ? -c4[2] : c4[2];
            float s3 = (sb & 8u) ? -c4[3] : c4[3];
            for (int m = 0; m < MB; ++m) {
                const float *xb = X + size_t(m) * stride_C + b * 64;
                bsum[m] += s0 * xb[4 * q + 0] + s1 * xb[4 * q + 1] + s2 * xb[4 * q + 2] + s3 * xb[4 * q + 3];
            }
        }
        for (int m = 0; m < MB; ++m) acc[m] += bsum[m] * sc;
    }
    for (int m = 0; m < MB; ++m) out[m] = acc[m];
}

inline float dot_q3_vq256_row_scalar(const uint8_t *row_ptr, const float *x, int n_blocks, const float *vq256) {
    float r = 0.0f;
    dot_q3_vq256_row_m_scalar<1>(row_ptr, x, 0, n_blocks, vq256, &r);
    return r;
}

template <int MB>
inline void saxpy_q3_vq256_col_m_scalar(const uint8_t *col_ptr, const float *x_vals, float *Y, int stride_R, int b0, int b1, const float *vq256) {
    for (int b = b0; b < b1; ++b) {
        const uint8_t *bp = col_ptr + size_t(b) * 26;
        uint64_t signs;
        uint16_t sc_u16;
        std::memcpy(&signs, bp, 8);
        std::memcpy(&sc_u16, bp + 24, 2);
        float sc = fp16_to_f32(sc_u16);
        float alpha[MB];
        for (int m = 0; m < MB; ++m) alpha[m] = x_vals[m] * sc;
        const uint8_t *idxs = bp + 8;
        for (int q = 0; q < 16; ++q) {
            const float *c4 = vq256 + size_t(idxs[q]) * 4;
            uint64_t sb = (signs >> (4 * q)) & 0xFu;
            float w0 = (sb & 1u) ? -c4[0] : c4[0];
            float w1 = (sb & 2u) ? -c4[1] : c4[1];
            float w2 = (sb & 4u) ? -c4[2] : c4[2];
            float w3 = (sb & 8u) ? -c4[3] : c4[3];
            for (int m = 0; m < MB; ++m) {
                float *yb = Y + size_t(m) * stride_R + b * 64;
                yb[4 * q + 0] += alpha[m] * w0;
                yb[4 * q + 1] += alpha[m] * w1;
                yb[4 * q + 2] += alpha[m] * w2;
                yb[4 * q + 3] += alpha[m] * w3;
            }
        }
    }
}

inline void saxpy_q3_vq256_col_scalar(const uint8_t *col_ptr, float x_val, float *y, int b0, int b1, const float *vq256) {
    saxpy_q3_vq256_col_m_scalar<1>(col_ptr, &x_val, y, 0, b0, b1, vq256);
}

#if defined(CUCKOO_SIMD_AVX2)
alignas(64) static const uint32_t SIGN_MASKS_4[16][4] = {
    {0,0,0,0}, {0x80000000u,0,0,0}, {0,0x80000000u,0,0}, {0x80000000u,0x80000000u,0,0},
    {0,0,0x80000000u,0}, {0x80000000u,0,0x80000000u,0}, {0,0x80000000u,0x80000000u,0}, {0x80000000u,0x80000000u,0x80000000u,0},
    {0,0,0,0x80000000u}, {0x80000000u,0,0,0x80000000u}, {0,0x80000000u,0,0x80000000u}, {0x80000000u,0x80000000u,0,0x80000000u},
    {0,0,0x80000000u,0x80000000u}, {0x80000000u,0,0x80000000u,0x80000000u}, {0,0x80000000u,0x80000000u,0x80000000u}, {0x80000000u,0x80000000u,0x80000000u,0x80000000u},
};

template <int MB>
inline void dot_q3_vq256_row_m_avx2(const uint8_t *row_ptr, const float *X, int stride_C, int n_blocks, const float *vq256, float *out) {
    __m256 v_acc[MB];
    for (int m = 0; m < MB; ++m) v_acc[m] = _mm256_setzero_ps();
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 26;
        uint64_t signs;
        uint16_t sc_u16;
        std::memcpy(&signs, bp, 8);
        std::memcpy(&sc_u16, bp + 24, 2);
        __m256 v_sc = _mm256_set1_ps(fp16_to_f32(sc_u16));
        const uint8_t *idxs = bp + 8;
        __m256 s0[MB];
        for (int m = 0; m < MB; ++m) s0[m] = _mm256_setzero_ps();
        for (int q = 0; q < 16; q += 2) {
            uint32_t m0 = uint32_t((signs >> (4 * q)) & 0xFu);
            uint32_t m1 = uint32_t((signs >> (4 * (q + 1))) & 0xFu);
            __m128 w0 = _mm_xor_ps(_mm_loadu_ps(vq256 + size_t(idxs[q]) * 4),
                                   _mm_castsi128_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(SIGN_MASKS_4[m0]))));
            __m128 w1 = _mm_xor_ps(_mm_loadu_ps(vq256 + size_t(idxs[q + 1]) * 4),
                                   _mm_castsi128_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(SIGN_MASKS_4[m1]))));
            __m256 w8 = _mm256_insertf128_ps(_mm256_castps128_ps256(w0), w1, 1);
            for (int m = 0; m < MB; ++m) {
                const float *xb = X + size_t(m) * stride_C + b * 64;
                s0[m] = _mm256_fmadd_ps(w8, _mm256_loadu_ps(xb + 4 * q), s0[m]);
            }
        }
        for (int m = 0; m < MB; ++m) v_acc[m] = _mm256_fmadd_ps(s0[m], v_sc, v_acc[m]);
    }
    for (int m = 0; m < MB; ++m) out[m] = hsum256_ps(v_acc[m]);
}

inline float dot_q3_vq256_row_avx2(const uint8_t *row_ptr, const float *x, int n_blocks, const float *vq256) {
    float r = 0.0f;
    dot_q3_vq256_row_m_avx2<1>(row_ptr, x, 0, n_blocks, vq256, &r);
    return r;
}

template <int MB>
inline void saxpy_q3_vq256_col_m_avx2(const uint8_t *col_ptr, const float *x_vals, float *Y, int stride_R, int b0, int b1, const float *vq256) {
    for (int b = b0; b < b1; ++b) {
        const uint8_t *bp = col_ptr + size_t(b) * 26;
        uint64_t signs;
        uint16_t sc_u16;
        std::memcpy(&signs, bp, 8);
        std::memcpy(&sc_u16, bp + 24, 2);
        float sc = fp16_to_f32(sc_u16);
        __m128 va[MB];
        for (int m = 0; m < MB; ++m) va[m] = _mm_set1_ps(x_vals[m] * sc);
        const uint8_t *idxs = bp + 8;
        for (int q = 0; q < 16; ++q) {
            uint32_t m0 = uint32_t((signs >> (4 * q)) & 0xFu);
            __m128 w0 = _mm_xor_ps(_mm_loadu_ps(vq256 + size_t(idxs[q]) * 4),
                                   _mm_castsi128_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(SIGN_MASKS_4[m0]))));
            for (int m = 0; m < MB; ++m) {
                float *yb = Y + size_t(m) * stride_R + b * 64;
                _mm_storeu_ps(yb + 4 * q, _mm_fmadd_ps(va[m], w0, _mm_loadu_ps(yb + 4 * q)));
            }
        }
    }
}

inline void saxpy_q3_vq256_col_avx2(const uint8_t *col_ptr, float x_val, float *y, int b0, int b1, const float *vq256) {
    saxpy_q3_vq256_col_m_avx2<1>(col_ptr, &x_val, y, 0, b0, b1, vq256);
}
#endif

#if defined(CUCKOO_SIMD_NEON)
alignas(64) static const uint32_t SIGN_MASKS_4_NEON[16][4] = {
    {0,0,0,0}, {0x80000000u,0,0,0}, {0,0x80000000u,0,0}, {0x80000000u,0x80000000u,0,0},
    {0,0,0x80000000u,0}, {0x80000000u,0,0x80000000u,0}, {0,0x80000000u,0x80000000u,0}, {0x80000000u,0x80000000u,0x80000000u,0},
    {0,0,0,0x80000000u}, {0x80000000u,0,0,0x80000000u}, {0,0x80000000u,0,0x80000000u}, {0x80000000u,0x80000000u,0,0x80000000u},
    {0,0,0x80000000u,0x80000000u}, {0x80000000u,0,0x80000000u,0x80000000u}, {0,0x80000000u,0x80000000u,0x80000000u}, {0x80000000u,0x80000000u,0x80000000u,0x80000000u},
};

template <int MB>
inline void dot_q3_vq256_row_m_neon(const uint8_t *row_ptr, const float *X, int stride_C, int n_blocks, const float *vq256, float *out) {
    float32x4_t v_acc[MB];
    for (int m = 0; m < MB; ++m) v_acc[m] = vdupq_n_f32(0.0f);
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 26;
        uint64_t signs;
        uint16_t sc_u16;
        std::memcpy(&signs, bp, 8);
        std::memcpy(&sc_u16, bp + 24, 2);
        float32x4_t v_sc = vdupq_n_f32(fp16_to_f32(sc_u16));
        const uint8_t *idxs = bp + 8;
        float32x4_t s0[MB], s1[MB];
        for (int m = 0; m < MB; ++m) { s0[m] = vdupq_n_f32(0.0f); s1[m] = vdupq_n_f32(0.0f); }
        for (int q = 0; q < 16; q += 2) {
            uint32_t m0 = uint32_t((signs >> (4 * q)) & 0xFu);
            uint32_t m1 = uint32_t((signs >> (4 * (q + 1))) & 0xFu);
            float32x4_t w0 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(vq256 + size_t(idxs[q]) * 4)), vld1q_u32(SIGN_MASKS_4_NEON[m0])));
            float32x4_t w1 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(vq256 + size_t(idxs[q + 1]) * 4)), vld1q_u32(SIGN_MASKS_4_NEON[m1])));
            for (int m = 0; m < MB; ++m) {
                const float *xb = X + size_t(m) * stride_C + b * 64;
                s0[m] = vfmaq_f32(s0[m], w0, vld1q_f32(xb + 4 * q));
                s1[m] = vfmaq_f32(s1[m], w1, vld1q_f32(xb + 4 * q + 4));
            }
        }
        for (int m = 0; m < MB; ++m) v_acc[m] = vfmaq_f32(v_acc[m], vaddq_f32(s0[m], s1[m]), v_sc);
    }
    for (int m = 0; m < MB; ++m) out[m] = vaddvq_f32(v_acc[m]);
}

inline float dot_q3_vq256_row_neon(const uint8_t *row_ptr, const float *x, int n_blocks, const float *vq256) {
    float r = 0.0f;
    dot_q3_vq256_row_m_neon<1>(row_ptr, x, 0, n_blocks, vq256, &r);
    return r;
}

template <int MB>
inline void saxpy_q3_vq256_col_m_neon(const uint8_t *col_ptr, const float *x_vals, float *Y, int stride_R, int b0, int b1, const float *vq256) {
    for (int b = b0; b < b1; ++b) {
        const uint8_t *bp = col_ptr + size_t(b) * 26;
        uint64_t signs;
        uint16_t sc_u16;
        std::memcpy(&signs, bp, 8);
        std::memcpy(&sc_u16, bp + 24, 2);
        float sc = fp16_to_f32(sc_u16);
        float32x4_t va[MB];
        for (int m = 0; m < MB; ++m) va[m] = vdupq_n_f32(x_vals[m] * sc);
        const uint8_t *idxs = bp + 8;
        for (int q = 0; q < 16; ++q) {
            uint32_t m0 = uint32_t((signs >> (4 * q)) & 0xFu);
            float32x4_t w0 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(vq256 + size_t(idxs[q]) * 4)), vld1q_u32(SIGN_MASKS_4_NEON[m0])));
            for (int m = 0; m < MB; ++m) {
                float *yb = Y + size_t(m) * stride_R + b * 64;
                vst1q_f32(yb + 4 * q, vfmaq_f32(vld1q_f32(yb + 4 * q), va[m], w0));
            }
        }
    }
}

inline void saxpy_q3_vq256_col_neon(const uint8_t *col_ptr, float x_val, float *y, int b0, int b1, const float *vq256) {
    saxpy_q3_vq256_col_m_neon<1>(col_ptr, &x_val, y, 0, b0, b1, vq256);
}
#endif

#if defined(CUCKOO_SIMD_AVX2)
// Zero-vpsignb, zero-hadd4, zero-spill AVX2 unsigned LUT16 (`lut16_u8` in [0..128] + deferred `bias_sc`)
// Eliminates ALL vpsignb AND ALL Port-5 vphaddd stalls in M=2..32 batched loops!
template <int MB>
inline void dot_q4_lut16_row_q8_m_avx2(const uint8_t *row_ptr, const ActQ8Block64 *X_q8, int nb, const QuantTables &qt, float *out) {
    __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qt.lut16_u8));
    __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i ones16 = _mm256_set1_epi16(1);
    const int32_t off = qt.lut16_u8_off;
    __m128 acc4 = _mm_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 34;
        if (b + 2 < nb) prefetch_l1(bp + 68);
        uint16_t sc_u16;
        std::memcpy(&sc_u16, bp + 32, 2);
        float w_sc = fp16_to_f32(sc_u16);

        __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp));
        __m256i we  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw, mask0f));
        __m256i wo  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));

        if constexpr (MB == 1) {
            const ActQ8Block64 &xb = X_q8[b];
            __m256i p = avx2_dot_u8s8_pair_i32(
                we, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.even)),
                wo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.odd)), ones16);
            int32_t s = hsum_epi32_avx2(p) - off * xb.sum_x;
            acc4 = _mm_fmadd_ss(_mm_set_ss(float(s)), _mm_set_ss(w_sc * xb.scale), acc4);
        } else {
            const ActQ8Block64 &xb0 = X_q8[size_t(0) * nb + b];
            const ActQ8Block64 &xb1 = X_q8[size_t(1) * nb + b];
            __m256i p0 = avx2_dot_u8s8_pair_i32(
                we, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb0.even)),
                wo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb0.odd)), ones16);
            __m256i p1 = avx2_dot_u8s8_pair_i32(
                we, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb1.even)),
                wo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb1.odd)), ones16);
            __m256i p2 = _mm256_setzero_si256(), p3 = _mm256_setzero_si256();
            float s2 = 0.0f, s3 = 0.0f;
            int32_t b2 = 0, b3 = 0;
            if constexpr (MB >= 3) {
                const ActQ8Block64 &xb2 = X_q8[size_t(2) * nb + b];
                p2 = avx2_dot_u8s8_pair_i32(
                    we, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb2.even)),
                    wo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb2.odd)), ones16);
                s2 = xb2.scale; b2 = xb2.sum_x * off;
            }
            if constexpr (MB >= 4) {
                const ActQ8Block64 &xb3 = X_q8[size_t(3) * nb + b];
                p3 = avx2_dot_u8s8_pair_i32(
                    we, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb3.even)),
                    wo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb3.odd)), ones16);
                s3 = xb3.scale; b3 = xb3.sum_x * off;
            }
            __m128i s4 = _mm_sub_epi32(hadd4_epi32_avx2(p0, p1, p2, p3),
                                       _mm_set_epi32(b3, b2, xb1.sum_x * off, xb0.sum_x * off));
            acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(_mm_set1_ps(w_sc), _mm_set_ps(s3, s2, xb1.scale, xb0.scale)), acc4);
        }
    }
    acc4 = _mm_mul_ps(acc4, _mm_set1_ps(qt.lut16_u8_scale_corr));
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, acc4);
    for (int m = 0; m < MB; ++m) out[m] = tmp[m];
}

// 4-row unrolled AVX2 Q4_LUT16_G64 (M=1 decode & lm_head): loads 1 cache line of X once per 4 weight rows,
// ZERO vpsignb, ONE hadd4 + ONE vectorized F16C scale convert + ONE FMA per block! (13 YMM peak, zero spills!)
inline void dot_q4_lut16_4rows_q8_m1_avx2(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8Block64 *X_q8, int nb, const QuantTables &qt, float out[4]
) {
    __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qt.lut16_u8));
    __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i ones16 = _mm256_set1_epi16(1);
    const int32_t off = qt.lut16_u8_off;
    __m128 acc4 = _mm_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const ActQ8Block64 &xb = X_q8[b];
        __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.even));
        __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.odd));
        __m128i v_bias = _mm_set1_epi32(off * xb.sum_x);

        const size_t boff = size_t(b) * 34;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68);
            prefetch_l1(bp2 + 68); prefetch_l1(bp3 + 68);
        }

        auto dot_row = [&](const uint8_t *bp) -> __m256i {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp));
            __m256i we  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw, mask0f));
            __m256i wo  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
            return avx2_dot_u8s8_pair_i32(we, xe, wo, xo, ones16);
        };
        __m256i p0 = dot_row(bp0);
        __m256i p1 = dot_row(bp1);
        __m256i p2 = dot_row(bp2);
        __m256i p3 = dot_row(bp3);

        uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
        std::memcpy(&s0_u16, bp0 + 32, 2); std::memcpy(&s1_u16, bp1 + 32, 2);
        std::memcpy(&s2_u16, bp2 + 32, 2); std::memcpy(&s3_u16, bp3 + 32, 2);
        __m128 wsc4 = fp16x4_to_f32_avx2(s0_u16, s1_u16, s2_u16, s3_u16);
        __m128i s4  = _mm_sub_epi32(hadd4_epi32_avx2(p0, p1, p2, p3), v_bias);
        acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc4);
    }
    acc4 = _mm_mul_ps(acc4, _mm_set1_ps(qt.lut16_u8_scale_corr));
    _mm_storeu_ps(out, acc4);
}

// 2-row x MB (MB in {2,3,4}) 0-ULP BIT-EXACT, ZERO-spill AVX2 Q4_LUT16_G64 (MTP verify & short prefill!):
// Reduces each 64-weight block in exact int32 before a single fused FMA, guaranteeing 0.0f ULP parity vs M=1!
// For MB==2: packs 2 rows x 2 tokens into ONE hadd4_epi32_avx2 + ONE _mm_fmadd_ps (11 YMM peak, 0 spills!).
template <int MB>
inline void dot_q4_lut16_2rows_q8_m_avx2(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8Block64 *X_q8, int nb, const QuantTables &qt, float out0[MB], float out1[MB]
) {
    if constexpr (MB == 2) {
        __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qt.lut16_u8));
        __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
        __m256i mask0f = _mm256_set1_epi8(0x0F);
        __m256i ones16 = _mm256_set1_epi16(1);
        const int32_t off = qt.lut16_u8_off;
        __m128 acc4 = _mm_setzero_ps(); // [r0_m0, r1_m0, r0_m1, r1_m1]

        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 34;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68); }
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 32, 2);
            std::memcpy(&s1_u16, bp1 + 32, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);
            __m128 wsc01 = _mm_set_ps(wsc1, wsc0, wsc1, wsc0);

            __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp0));
            __m256i we0  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw0, mask0f));
            __m256i wo0  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f));
            __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp1));
            __m256i we1  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw1, mask0f));
            __m256i wo1  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f));

            const ActQ8Block64 &x0 = X_q8[size_t(0) * nb + b];
            const ActQ8Block64 &x1 = X_q8[size_t(1) * nb + b];
            __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x0.even));
            __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x0.odd));
            __m256i p00 = avx2_dot_u8s8_pair_i32(we0, xe0, wo0, xo0, ones16);
            __m256i p10 = avx2_dot_u8s8_pair_i32(we1, xe0, wo1, xo0, ones16);

            __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x1.even));
            __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x1.odd));
            __m256i p01 = avx2_dot_u8s8_pair_i32(we0, xe1, wo0, xo1, ones16);
            __m256i p11 = avx2_dot_u8s8_pair_i32(we1, xe1, wo1, xo1, ones16);

            int32_t b0 = x0.sum_x * off, b1 = x1.sum_x * off;
            __m128i s4 = _mm_sub_epi32(hadd4_epi32_avx2(p00, p10, p01, p11), _mm_set_epi32(b1, b1, b0, b0));
            __m128 xsc = _mm_set_ps(x1.scale, x1.scale, x0.scale, x0.scale);
            acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc01, xsc), acc4);
        }
        alignas(16) float tmp[4];
        _mm_store_ps(tmp, _mm_mul_ps(acc4, _mm_set1_ps(qt.lut16_u8_scale_corr)));
        out0[0] = tmp[0]; out1[0] = tmp[1];
        out0[1] = tmp[2]; out1[1] = tmp[3];
    } else {
        __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qt.lut16_u8));
        __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
        __m256i mask0f = _mm256_set1_epi8(0x0F);
        __m256i ones16 = _mm256_set1_epi16(1);
        const int32_t off = qt.lut16_u8_off;
        __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();

        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 34;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68); }
            const ActQ8Block64 &xb0 = X_q8[size_t(0) * nb + b];
            const ActQ8Block64 &xb1 = X_q8[size_t(1) * nb + b];
            float s2 = 0.0f, s3 = 0.0f;
            int32_t b2 = 0, b3 = 0;
            if constexpr (MB >= 3) { s2 = X_q8[size_t(2) * nb + b].scale; b2 = X_q8[size_t(2) * nb + b].sum_x * off; }
            if constexpr (MB >= 4) { s3 = X_q8[size_t(3) * nb + b].scale; b3 = X_q8[size_t(3) * nb + b].sum_x * off; }
            __m128  xsc4   = _mm_set_ps(s3, s2, xb1.scale, xb0.scale);
            __m128i xbias4 = _mm_set_epi32(b3, b2, xb1.sum_x * off, xb0.sum_x * off);

            auto step_row = [&](const uint8_t *bp, __m128 &acc) {
                uint16_t sc_u16; std::memcpy(&sc_u16, bp + 32, 2);
                __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp));
                __m256i we  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw, mask0f));
                __m256i wo  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
                __m256i p0  = avx2_dot_u8s8_pair_i32(
                    we, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb0.even)),
                    wo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb0.odd)), ones16);
                __m256i p1  = avx2_dot_u8s8_pair_i32(
                    we, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb1.even)),
                    wo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb1.odd)), ones16);
                __m256i p2 = _mm256_setzero_si256(), p3 = _mm256_setzero_si256();
                if constexpr (MB >= 3) {
                    const ActQ8Block64 &xb2 = X_q8[size_t(2) * nb + b];
                    p2 = avx2_dot_u8s8_pair_i32(
                        we, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb2.even)),
                        wo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb2.odd)), ones16);
                }
                if constexpr (MB >= 4) {
                    const ActQ8Block64 &xb3 = X_q8[size_t(3) * nb + b];
                    p3 = avx2_dot_u8s8_pair_i32(
                        we, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb3.even)),
                        wo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb3.odd)), ones16);
                }
                __m128i s4 = _mm_sub_epi32(hadd4_epi32_avx2(p0, p1, p2, p3), xbias4);
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(_mm_set1_ps(fp16_to_f32(sc_u16)), xsc4), acc);
            };
            step_row(bp0, acc0);
            step_row(bp1, acc1);
        }
        __m128 vcorr = _mm_set1_ps(qt.lut16_u8_scale_corr);
        alignas(16) float t0[4], t1[4];
        _mm_store_ps(t0, _mm_mul_ps(acc0, vcorr));
        _mm_store_ps(t1, _mm_mul_ps(acc1, vcorr));
        for (int m = 0; m < MB; ++m) { out0[m] = t0[m]; out1[m] = t1[m]; }
    }
}

// 2-row x mb (`1 <= mb <= 32`) ZERO-HADD4, ZERO-SPILL AVX2 Q4_LUT16_G64 prefill kernel (`M >= 5`)!
// Keeps 4 __m256 float vector accumulators (`2 rows x 2 tokens`, 15 <= 16 YMM registers, 0 spills!) across all `nb` blocks,
// eliminating 100% of Port-5 `vphaddd` horizontal reductions from the `b = 0..nb-1` inner loop!
inline void dot_q4_lut16_2rows_q8_many_avx2(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8Block64 *X_q8, int mb, int nb, const QuantTables &qt,
    float (*out_m4)[4], int col_off
) {
    __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qt.lut16_u8));
    __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i ones16 = _mm256_set1_epi16(1);
    const float f_off  = float(qt.lut16_u8_off);
    const float f_corr = qt.lut16_u8_scale_corr;
    __m128 v_neg_off = _mm_set1_ps(-f_off);
    __m128 v_corr    = _mm_set1_ps(f_corr);

    int m0 = 0;
    for (; m0 + 2 <= mb; m0 += 2) {
        __m256 a00 = _mm256_setzero_ps(), a10 = _mm256_setzero_ps();
        __m256 a01 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        __m128 bias4 = _mm_setzero_ps(); // [wsc1*b1, wsc0*b1, wsc1*b0, wsc0*b0]
        const ActQ8Block64 *x_base0 = X_q8 + size_t(m0 + 0) * nb;
        const ActQ8Block64 *x_base1 = X_q8 + size_t(m0 + 1) * nb;

        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 34;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68); }
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 32, 2);
            std::memcpy(&s1_u16, bp1 + 32, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);

            __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp0));
            __m256i we0  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw0, mask0f));
            __m256i wo0  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f));
            __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp1));
            __m256i we1  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw1, mask0f));
            __m256i wo1  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f));

            const ActQ8Block64 &x0 = x_base0[b];
            __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x0.even));
            __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x0.odd));
            a00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(avx2_dot_u8s8_pair_i32(we0, xe0, wo0, xo0, ones16)), _mm256_set1_ps(wsc0 * x0.scale), a00);
            a10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(avx2_dot_u8s8_pair_i32(we1, xe0, wo1, xo0, ones16)), _mm256_set1_ps(wsc1 * x0.scale), a10);

            const ActQ8Block64 &x1 = x_base1[b];
            __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x1.even));
            __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x1.odd));
            a01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(avx2_dot_u8s8_pair_i32(we0, xe1, wo0, xo1, ones16)), _mm256_set1_ps(wsc0 * x1.scale), a01);
            a11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(avx2_dot_u8s8_pair_i32(we1, xe1, wo1, xo1, ones16)), _mm256_set1_ps(wsc1 * x1.scale), a11);

            bias4 = _mm_fmadd_ps(_mm_set_ps(wsc1, wsc0, wsc1, wsc0), _mm_set_ps(x1.bias_sc, x1.bias_sc, x0.bias_sc, x0.bias_sc), bias4);
        }
        __m128 sums = hsum4_m256_ps(a00, a10, a01, a11);
        __m128 res  = _mm_mul_ps(_mm_fmadd_ps(bias4, v_neg_off, sums), v_corr);
        alignas(16) float tmp[4];
        _mm_store_ps(tmp, res);
        out_m4[m0 + 0][col_off + 0] = tmp[0];
        out_m4[m0 + 0][col_off + 1] = tmp[1];
        out_m4[m0 + 1][col_off + 0] = tmp[2];
        out_m4[m0 + 1][col_off + 1] = tmp[3];
    }
    if (m0 < mb) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        float bsum0 = 0.0f, bsum1 = 0.0f;
        const ActQ8Block64 *x_base = X_q8 + size_t(m0) * nb;
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 34;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 32, 2);
            std::memcpy(&s1_u16, bp1 + 32, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);
            __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp0));
            __m256i we0  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw0, mask0f));
            __m256i wo0  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f));
            __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp1));
            __m256i we1  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw1, mask0f));
            __m256i wo1  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f));
            const ActQ8Block64 &xt = x_base[b];
            __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xt.even));
            __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xt.odd));
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(avx2_dot_u8s8_pair_i32(we0, xe, wo0, xo, ones16)), _mm256_set1_ps(wsc0 * xt.scale), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(avx2_dot_u8s8_pair_i32(we1, xe, wo1, xo, ones16)), _mm256_set1_ps(wsc1 * xt.scale), a1);
            bsum0 += wsc0 * xt.bias_sc;
            bsum1 += wsc1 * xt.bias_sc;
        }
        out_m4[m0][col_off + 0] = (hsum256_ps(a0) - f_off * bsum0) * f_corr;
        out_m4[m0][col_off + 1] = (hsum256_ps(a1) - f_off * bsum1) * f_corr;
    }
}

#if defined(CUCKOO_X86_AVX512_VNNI)
// =============================================================================
// 512-bit AVX-512 BW + AVX-512 VNNI Kernels (`64` INT8 MACs per `vpdpbusd`!)
//   - `M = 1..4`: 0.0f ULP bit-exact integer block reduction (MTP === M=1!)
//   - `M >= 5`:   4-row x 4-token ZMM register-tiled zero-hadd4 prefill!
// =============================================================================
template <int MB>
inline void dot_q4_lut16_row_q8_m_avx512(const uint8_t *row_ptr, const ActQ8Block64 *X_q8, int nb, const QuantTables &qt, float *out) {
    __m512i v_lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qt.lut16_u8)));
    __m256i mask0f   = _mm256_set1_epi8(0x0F);
    __m512i z512     = _mm512_setzero_si512();
    const int32_t off = qt.lut16_u8_off;
    __m128 acc4 = _mm_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 34;
        if (b + 2 < nb) prefetch_l1(bp + 68);
        uint16_t sc_u16;
        std::memcpy(&sc_u16, bp + 32, 2);
        float w_sc = fp16_to_f32(sc_u16);
        __m512i wu = avx512_unpack_q4_u8_64(bp, v_lut512, mask0f);

        if constexpr (MB == 1) {
            const ActQ8Block64 &xb = X_q8[b];
            int32_t s = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512(xb.eo64_ptr()))) - off * xb.sum_x;
            acc4 = _mm_fmadd_ss(_mm_set_ss(float(s)), _mm_set_ss(w_sc * xb.scale), acc4);
        } else {
            const ActQ8Block64 &xb0 = X_q8[size_t(0) * nb + b];
            const ActQ8Block64 &xb1 = X_q8[size_t(1) * nb + b];
            __m512i p0 = _mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512(xb0.eo64_ptr()));
            __m512i p1 = _mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512(xb1.eo64_ptr()));
            __m512i p2 = z512, p3 = z512;
            float s2 = 0.0f, s3 = 0.0f;
            int32_t b2 = 0, b3 = 0;
            if constexpr (MB >= 3) {
                const ActQ8Block64 &xb2 = X_q8[size_t(2) * nb + b];
                p2 = _mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512(xb2.eo64_ptr()));
                s2 = xb2.scale; b2 = xb2.sum_x * off;
            }
            if constexpr (MB >= 4) {
                const ActQ8Block64 &xb3 = X_q8[size_t(3) * nb + b];
                p3 = _mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512(xb3.eo64_ptr()));
                s3 = xb3.scale; b3 = xb3.sum_x * off;
            }
            __m128i s4 = _mm_sub_epi32(hadd4_epi32_avx512(p0, p1, p2, p3),
                                       _mm_set_epi32(b3, b2, xb1.sum_x * off, xb0.sum_x * off));
            acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(_mm_set1_ps(w_sc), _mm_set_ps(s3, s2, xb1.scale, xb0.scale)), acc4);
        }
    }
    acc4 = _mm_mul_ps(acc4, _mm_set1_ps(qt.lut16_u8_scale_corr));
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, acc4);
    for (int m = 0; m < MB; ++m) out[m] = tmp[m];
}

inline void dot_q4_lut16_4rows_q8_m1_avx512(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8Block64 *X_q8, int nb, const QuantTables &qt, float out[4]
) {
    __m512i v_lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qt.lut16_u8)));
    __m256i mask0f   = _mm256_set1_epi8(0x0F);
    __m512i z512     = _mm512_setzero_si512();
    const int32_t off = qt.lut16_u8_off;
    __m128 acc4 = _mm_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const ActQ8Block64 &xb = X_q8[b];
        __m512i x512   = _mm512_loadu_si512(xb.eo64_ptr());
        __m128i v_bias = _mm_set1_epi32(off * xb.sum_x);
        const size_t boff = size_t(b) * 34;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68);
            prefetch_l1(bp2 + 68); prefetch_l1(bp3 + 68);
        }
        __m512i p0 = _mm512_dpbusd_epi32(z512, avx512_unpack_q4_u8_64(bp0, v_lut512, mask0f), x512);
        __m512i p1 = _mm512_dpbusd_epi32(z512, avx512_unpack_q4_u8_64(bp1, v_lut512, mask0f), x512);
        __m512i p2 = _mm512_dpbusd_epi32(z512, avx512_unpack_q4_u8_64(bp2, v_lut512, mask0f), x512);
        __m512i p3 = _mm512_dpbusd_epi32(z512, avx512_unpack_q4_u8_64(bp3, v_lut512, mask0f), x512);

        uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
        std::memcpy(&s0_u16, bp0 + 32, 2); std::memcpy(&s1_u16, bp1 + 32, 2);
        std::memcpy(&s2_u16, bp2 + 32, 2); std::memcpy(&s3_u16, bp3 + 32, 2);
        __m128 wsc4 = fp16x4_to_f32_avx2(s0_u16, s1_u16, s2_u16, s3_u16);
        __m128i s4  = _mm_sub_epi32(hadd4_epi32_avx512(p0, p1, p2, p3), v_bias);
        acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc4);
    }
    acc4 = _mm_mul_ps(acc4, _mm_set1_ps(qt.lut16_u8_scale_corr));
    _mm_storeu_ps(out, acc4);
}

template <int MB>
inline void dot_q4_lut16_2rows_q8_m_avx512(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8Block64 *X_q8, int nb, const QuantTables &qt, float out0[MB], float out1[MB]
) {
    __m512i v_lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qt.lut16_u8)));
    __m256i mask0f   = _mm256_set1_epi8(0x0F);
    __m512i z512     = _mm512_setzero_si512();
    const int32_t off = qt.lut16_u8_off;

    if constexpr (MB == 2) {
        __m128 acc4 = _mm_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 34;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68); }
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 32, 2);
            std::memcpy(&s1_u16, bp1 + 32, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);
            __m512i wu0 = avx512_unpack_q4_u8_64(bp0, v_lut512, mask0f);
            __m512i wu1 = avx512_unpack_q4_u8_64(bp1, v_lut512, mask0f);
            const ActQ8Block64 &x0 = X_q8[size_t(0) * nb + b];
            const ActQ8Block64 &x1 = X_q8[size_t(1) * nb + b];
            __m512i xv0 = _mm512_loadu_si512(x0.eo64_ptr());
            __m512i xv1 = _mm512_loadu_si512(x1.eo64_ptr());
            __m128i s4 = _mm_sub_epi32(
                hadd4_epi32_avx512(_mm512_dpbusd_epi32(z512, wu0, xv0), _mm512_dpbusd_epi32(z512, wu1, xv0),
                                   _mm512_dpbusd_epi32(z512, wu0, xv1), _mm512_dpbusd_epi32(z512, wu1, xv1)),
                _mm_set_epi32(x1.sum_x * off, x1.sum_x * off, x0.sum_x * off, x0.sum_x * off));
            acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(_mm_set_ps(wsc1, wsc0, wsc1, wsc0), _mm_set_ps(x1.scale, x1.scale, x0.scale, x0.scale)), acc4);
        }
        alignas(16) float tmp[4];
        _mm_store_ps(tmp, _mm_mul_ps(acc4, _mm_set1_ps(qt.lut16_u8_scale_corr)));
        out0[0] = tmp[0]; out1[0] = tmp[1];
        out0[1] = tmp[2]; out1[1] = tmp[3];
    } else {
        __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 34;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68); }
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 32, 2);
            std::memcpy(&s1_u16, bp1 + 32, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);
            __m512i wu0 = avx512_unpack_q4_u8_64(bp0, v_lut512, mask0f);
            __m512i wu1 = avx512_unpack_q4_u8_64(bp1, v_lut512, mask0f);

            const ActQ8Block64 &xb0 = X_q8[size_t(0) * nb + b];
            const ActQ8Block64 &xb1 = X_q8[size_t(1) * nb + b];
            __m512i xv0 = _mm512_loadu_si512(xb0.eo64_ptr());
            __m512i xv1 = _mm512_loadu_si512(xb1.eo64_ptr());
            __m512i p00 = _mm512_dpbusd_epi32(z512, wu0, xv0), p10 = _mm512_dpbusd_epi32(z512, wu1, xv0);
            __m512i p01 = _mm512_dpbusd_epi32(z512, wu0, xv1), p11 = _mm512_dpbusd_epi32(z512, wu1, xv1);
            __m512i p02 = z512, p12 = z512, p03 = z512, p13 = z512;
            float s2 = 0.0f, s3 = 0.0f;
            int32_t b2 = 0, b3 = 0;
            if constexpr (MB >= 3) {
                const ActQ8Block64 &xb2 = X_q8[size_t(2) * nb + b];
                __m512i xv2 = _mm512_loadu_si512(xb2.eo64_ptr());
                p02 = _mm512_dpbusd_epi32(z512, wu0, xv2); p12 = _mm512_dpbusd_epi32(z512, wu1, xv2);
                s2 = xb2.scale; b2 = xb2.sum_x * off;
            }
            if constexpr (MB >= 4) {
                const ActQ8Block64 &xb3 = X_q8[size_t(3) * nb + b];
                __m512i xv3 = _mm512_loadu_si512(xb3.eo64_ptr());
                p03 = _mm512_dpbusd_epi32(z512, wu0, xv3); p13 = _mm512_dpbusd_epi32(z512, wu1, xv3);
                s3 = xb3.scale; b3 = xb3.sum_x * off;
            }
            __m128  xsc4   = _mm_set_ps(s3, s2, xb1.scale, xb0.scale);
            __m128i xbias4 = _mm_set_epi32(b3, b2, xb1.sum_x * off, xb0.sum_x * off);
            acc0 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_sub_epi32(hadd4_epi32_avx512(p00, p01, p02, p03), xbias4)), _mm_mul_ps(_mm_set1_ps(wsc0), xsc4), acc0);
            acc1 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_sub_epi32(hadd4_epi32_avx512(p10, p11, p12, p13), xbias4)), _mm_mul_ps(_mm_set1_ps(wsc1), xsc4), acc1);
        }
        __m128 vcorr = _mm_set1_ps(qt.lut16_u8_scale_corr);
        alignas(16) float t0[4], t1[4];
        _mm_store_ps(t0, _mm_mul_ps(acc0, vcorr));
        _mm_store_ps(t1, _mm_mul_ps(acc1, vcorr));
        for (int m = 0; m < MB; ++m) { out0[m] = t0[m]; out1[m] = t1[m]; }
    }
}

// 4-row x 4-token ZMM-tiled ZERO-HADD4 AVX-512 VNNI Q4_LUT16_G64 prefill kernel (`1 <= mb <= 32`)!
// Unpacks 4 weight rows ONCE in 4 ZMMs, loads each token's 64-byte activation ONCE across all 4 rows,
// accumulates in 16 ZMM float registers + 1 ZMM fused bias register (25 <= 32 ZMMs -> ZERO stack spills, ZERO vphaddd!).
inline void dot_q4_lut16_4rows_q8_many_avx512(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8Block64 *X_q8, int mb, int nb, const QuantTables &qt, float (*out_m4)[4]
) {
    __m512i v_lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qt.lut16_u8)));
    __m256i mask0f   = _mm256_set1_epi8(0x0F);
    __m512i z512     = _mm512_setzero_si512();
    const __m512i idx_rep4 = _mm512_set_epi32(3,3,3,3, 2,2,2,2, 1,1,1,1, 0,0,0,0);
    __m128 v_neg_off = _mm_set1_ps(-float(qt.lut16_u8_off));
    __m128 v_corr    = _mm_set1_ps(qt.lut16_u8_scale_corr);

    int m0 = 0;
    for (; m0 + 4 <= mb; m0 += 4) {
        __m512 a00 = _mm512_setzero_ps(), a10 = _mm512_setzero_ps(), a20 = _mm512_setzero_ps(), a30 = _mm512_setzero_ps();
        __m512 a01 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
        __m512 a02 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps();
        __m512 a03 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
        __m512 bias_all = _mm512_setzero_ps();

        const ActQ8Block64 *xb_0 = X_q8 + size_t(m0 + 0) * nb;
        const ActQ8Block64 *xb_1 = X_q8 + size_t(m0 + 1) * nb;
        const ActQ8Block64 *xb_2 = X_q8 + size_t(m0 + 2) * nb;
        const ActQ8Block64 *xb_3 = X_q8 + size_t(m0 + 3) * nb;

        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 34;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
            if (b + 2 < nb) {
                prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68);
                prefetch_l1(bp2 + 68); prefetch_l1(bp3 + 68);
            }
            uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
            std::memcpy(&s0_u16, bp0 + 32, 2); std::memcpy(&s1_u16, bp1 + 32, 2);
            std::memcpy(&s2_u16, bp2 + 32, 2); std::memcpy(&s3_u16, bp3 + 32, 2);
            __m128 wsc4 = fp16x4_to_f32_avx2(s0_u16, s1_u16, s2_u16, s3_u16);

            __m512i wu0 = avx512_unpack_q4_u8_64(bp0, v_lut512, mask0f);
            __m512i wu1 = avx512_unpack_q4_u8_64(bp1, v_lut512, mask0f);
            __m512i wu2 = avx512_unpack_q4_u8_64(bp2, v_lut512, mask0f);
            __m512i wu3 = avx512_unpack_q4_u8_64(bp3, v_lut512, mask0f);

            const ActQ8Block64 &x0 = xb_0[b];
            {
                __m512i xv = _mm512_loadu_si512(x0.eo64_ptr());
                __m128 sc = _mm_mul_ps(wsc4, _mm_set1_ps(x0.scale));
                a00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu0, xv)), _mm512_broadcastss_ps(sc), a00);
                a10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu1, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0x55)), a10);
                a20 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu2, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xAA)), a20);
                a30 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu3, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xFF)), a30);
            }
            const ActQ8Block64 &x1 = xb_1[b];
            {
                __m512i xv = _mm512_loadu_si512(x1.eo64_ptr());
                __m128 sc = _mm_mul_ps(wsc4, _mm_set1_ps(x1.scale));
                a01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu0, xv)), _mm512_broadcastss_ps(sc), a01);
                a11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu1, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0x55)), a11);
                a21 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu2, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xAA)), a21);
                a31 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu3, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xFF)), a31);
            }
            const ActQ8Block64 &x2 = xb_2[b];
            {
                __m512i xv = _mm512_loadu_si512(x2.eo64_ptr());
                __m128 sc = _mm_mul_ps(wsc4, _mm_set1_ps(x2.scale));
                a02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu0, xv)), _mm512_broadcastss_ps(sc), a02);
                a12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu1, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0x55)), a12);
                a22 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu2, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xAA)), a22);
                a32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu3, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xFF)), a32);
            }
            const ActQ8Block64 &x3 = xb_3[b];
            {
                __m512i xv = _mm512_loadu_si512(x3.eo64_ptr());
                __m128 sc = _mm_mul_ps(wsc4, _mm_set1_ps(x3.scale));
                a03 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu0, xv)), _mm512_broadcastss_ps(sc), a03);
                a13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu1, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0x55)), a13);
                a23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu2, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xAA)), a23);
                a33 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu3, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xFF)), a33);
            }
            __m128 b0123 = _mm_set_ps(x3.bias_sc, x2.bias_sc, x1.bias_sc, x0.bias_sc);
            __m512 b_rep = _mm512_permutexvar_ps(idx_rep4, _mm512_castps128_ps512(b0123));
            bias_all = _mm512_fmadd_ps(_mm512_broadcast_f32x4(wsc4), b_rep, bias_all);
        }

        _mm_storeu_ps(out_m4[m0 + 0], _mm_mul_ps(_mm_fmadd_ps(_mm512_castps512_ps128(bias_all),      v_neg_off, hsum4_m512_ps(a00, a10, a20, a30)), v_corr));
        _mm_storeu_ps(out_m4[m0 + 1], _mm_mul_ps(_mm_fmadd_ps(_mm512_extractf32x4_ps(bias_all, 1),   v_neg_off, hsum4_m512_ps(a01, a11, a21, a31)), v_corr));
        _mm_storeu_ps(out_m4[m0 + 2], _mm_mul_ps(_mm_fmadd_ps(_mm512_extractf32x4_ps(bias_all, 2),   v_neg_off, hsum4_m512_ps(a02, a12, a22, a32)), v_corr));
        _mm_storeu_ps(out_m4[m0 + 3], _mm_mul_ps(_mm_fmadd_ps(_mm512_extractf32x4_ps(bias_all, 3),   v_neg_off, hsum4_m512_ps(a03, a13, a23, a33)), v_corr));
    }
    for (; m0 < mb; ++m0) {
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m128 bias4 = _mm_setzero_ps();
        const ActQ8Block64 *xb_m = X_q8 + size_t(m0) * nb;
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 34;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
            uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
            std::memcpy(&s0_u16, bp0 + 32, 2); std::memcpy(&s1_u16, bp1 + 32, 2);
            std::memcpy(&s2_u16, bp2 + 32, 2); std::memcpy(&s3_u16, bp3 + 32, 2);
            __m128 wsc4 = fp16x4_to_f32_avx2(s0_u16, s1_u16, s2_u16, s3_u16);
            const ActQ8Block64 &xt = xb_m[b];
            __m512i xv = _mm512_loadu_si512(xt.eo64_ptr());
            __m128 sc = _mm_mul_ps(wsc4, _mm_set1_ps(xt.scale));
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, avx512_unpack_q4_u8_64(bp0, v_lut512, mask0f), xv)), _mm512_broadcastss_ps(sc), a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, avx512_unpack_q4_u8_64(bp1, v_lut512, mask0f), xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0x55)), a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, avx512_unpack_q4_u8_64(bp2, v_lut512, mask0f), xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xAA)), a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, avx512_unpack_q4_u8_64(bp3, v_lut512, mask0f), xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xFF)), a3);
            bias4 = _mm_fmadd_ps(wsc4, _mm_set1_ps(xt.bias_sc), bias4);
        }
        _mm_storeu_ps(out_m4[m0], _mm_mul_ps(_mm_fmadd_ps(bias4, v_neg_off, hsum4_m512_ps(a0, a1, a2, a3)), v_corr));
    }
}

// 512-bit AVX-512 VNNI Q8_0_G64 kernels (`w_u8 = w_s8 ^ 0x80` -> ZERO `vpsignb` & ZERO `vpabsb`!)
template <int MB>
inline void dot_q8_0_row_q8_m_avx512(const uint8_t *row_ptr, const ActQ8LinBlock64 *X_q8, int nb, float *out) {
    __m512i x80  = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i z512 = _mm512_setzero_si512();
    __m128 acc4  = _mm_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 66;
        if (b + 2 < nb) prefetch_l1(bp + 132);
        uint16_t sc_u16; std::memcpy(&sc_u16, bp + 64, 2);
        float w_sc = fp16_to_f32(sc_u16);
        __m512i wu = _mm512_xor_si512(_mm512_loadu_si512(bp), x80);

        if constexpr (MB == 1) {
            const ActQ8LinBlock64 &xb = X_q8[b];
            int32_t s = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512(xb.q64_ptr()))) - xb.sum_x * 128;
            acc4 = _mm_fmadd_ss(_mm_set_ss(float(s)), _mm_set_ss(w_sc * xb.scale), acc4);
        } else {
            const ActQ8LinBlock64 &xb0 = X_q8[size_t(0) * nb + b];
            const ActQ8LinBlock64 &xb1 = X_q8[size_t(1) * nb + b];
            __m512i p0 = _mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512(xb0.q64_ptr()));
            __m512i p1 = _mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512(xb1.q64_ptr()));
            __m512i p2 = z512, p3 = z512;
            float s2 = 0.0f, s3 = 0.0f;
            int32_t b2 = 0, b3 = 0;
            if constexpr (MB >= 3) {
                const ActQ8LinBlock64 &xb2 = X_q8[size_t(2) * nb + b];
                p2 = _mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512(xb2.q64_ptr()));
                s2 = xb2.scale; b2 = xb2.sum_x * 128;
            }
            if constexpr (MB >= 4) {
                const ActQ8LinBlock64 &xb3 = X_q8[size_t(3) * nb + b];
                p3 = _mm512_dpbusd_epi32(z512, wu, _mm512_loadu_si512(xb3.q64_ptr()));
                s3 = xb3.scale; b3 = xb3.sum_x * 128;
            }
            __m128i s4 = _mm_sub_epi32(hadd4_epi32_avx512(p0, p1, p2, p3),
                                       _mm_set_epi32(b3, b2, xb1.sum_x * 128, xb0.sum_x * 128));
            acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(_mm_set1_ps(w_sc), _mm_set_ps(s3, s2, xb1.scale, xb0.scale)), acc4);
        }
    }
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, acc4);
    for (int m = 0; m < MB; ++m) out[m] = tmp[m];
}

inline void dot_q8_0_4rows_q8_m1_avx512(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8LinBlock64 *X_q8, int nb, float out[4]
) {
    __m512i x80  = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i z512 = _mm512_setzero_si512();
    __m128 acc4  = _mm_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const ActQ8LinBlock64 &xb = X_q8[b];
        __m512i x512   = _mm512_loadu_si512(xb.q64_ptr());
        __m128i v_bias = _mm_set1_epi32(xb.sum_x * 128);
        const size_t boff = size_t(b) * 66;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132);
            prefetch_l1(bp2 + 132); prefetch_l1(bp3 + 132);
        }
        __m512i p0 = _mm512_dpbusd_epi32(z512, _mm512_xor_si512(_mm512_loadu_si512(bp0), x80), x512);
        __m512i p1 = _mm512_dpbusd_epi32(z512, _mm512_xor_si512(_mm512_loadu_si512(bp1), x80), x512);
        __m512i p2 = _mm512_dpbusd_epi32(z512, _mm512_xor_si512(_mm512_loadu_si512(bp2), x80), x512);
        __m512i p3 = _mm512_dpbusd_epi32(z512, _mm512_xor_si512(_mm512_loadu_si512(bp3), x80), x512);
        uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
        std::memcpy(&s0_u16, bp0 + 64, 2); std::memcpy(&s1_u16, bp1 + 64, 2);
        std::memcpy(&s2_u16, bp2 + 64, 2); std::memcpy(&s3_u16, bp3 + 64, 2);
        __m128 wsc4 = fp16x4_to_f32_avx2(s0_u16, s1_u16, s2_u16, s3_u16);
        __m128i s4  = _mm_sub_epi32(hadd4_epi32_avx512(p0, p1, p2, p3), v_bias);
        acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc4);
    }
    _mm_storeu_ps(out, acc4);
}

// 4-row x MB (`MB in {2,3,4}`) 0-ULP BIT-EXACT AVX-512 VNNI MTP speculative verify kernels!
// Unpacks 4 weight rows ONCE across all `MB` tokens and loads each token's `X` ONCE across all 4 rows (`0` spills, `0.0f` ULP vs M=1!).
template <int MB>
inline void dot_q4_lut16_4rows_q8_m_avx512(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8Block64 *X_q8, int nb, const QuantTables &qt, float out_m4[4][4]
) {
    __m512i v_lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qt.lut16_u8)));
    __m256i mask0f   = _mm256_set1_epi8(0x0F);
    __m512i z512     = _mm512_setzero_si512();
    const int32_t off = qt.lut16_u8_off;
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(), acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const size_t boff = size_t(b) * 34;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68);
            prefetch_l1(bp2 + 68); prefetch_l1(bp3 + 68);
        }
        uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
        std::memcpy(&s0_u16, bp0 + 32, 2); std::memcpy(&s1_u16, bp1 + 32, 2);
        std::memcpy(&s2_u16, bp2 + 32, 2); std::memcpy(&s3_u16, bp3 + 32, 2);
        __m128 wsc4 = fp16x4_to_f32_avx2(s0_u16, s1_u16, s2_u16, s3_u16);

        __m512i wu0 = avx512_unpack_q4_u8_64(bp0, v_lut512, mask0f);
        __m512i wu1 = avx512_unpack_q4_u8_64(bp1, v_lut512, mask0f);
        __m512i wu2 = avx512_unpack_q4_u8_64(bp2, v_lut512, mask0f);
        __m512i wu3 = avx512_unpack_q4_u8_64(bp3, v_lut512, mask0f);

        auto step_tok = [&](int m, __m128 &acc_m) {
            const ActQ8Block64 &xb = X_q8[size_t(m) * nb + b];
            __m512i xv = _mm512_loadu_si512(xb.eo64_ptr());
            __m128i s4 = _mm_sub_epi32(
                hadd4_epi32_avx512(_mm512_dpbusd_epi32(z512, wu0, xv), _mm512_dpbusd_epi32(z512, wu1, xv),
                                   _mm512_dpbusd_epi32(z512, wu2, xv), _mm512_dpbusd_epi32(z512, wu3, xv)),
                _mm_set1_epi32(off * xb.sum_x));
            acc_m = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc_m);
        };
        step_tok(0, acc0);
        step_tok(1, acc1);
        if constexpr (MB >= 3) step_tok(2, acc2);
        if constexpr (MB >= 4) step_tok(3, acc3);
    }
    __m128 vcorr = _mm_set1_ps(qt.lut16_u8_scale_corr);
    _mm_storeu_ps(out_m4[0], _mm_mul_ps(acc0, vcorr));
    _mm_storeu_ps(out_m4[1], _mm_mul_ps(acc1, vcorr));
    if constexpr (MB >= 3) _mm_storeu_ps(out_m4[2], _mm_mul_ps(acc2, vcorr));
    if constexpr (MB >= 4) _mm_storeu_ps(out_m4[3], _mm_mul_ps(acc3, vcorr));
}

template <int MB>
inline void dot_q8_0_4rows_q8_m_avx512(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8LinBlock64 *X_q8, int nb, float out_m4[4][4]
) {
    __m512i x80  = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i z512 = _mm512_setzero_si512();
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(), acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const size_t boff = size_t(b) * 66;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132);
            prefetch_l1(bp2 + 132); prefetch_l1(bp3 + 132);
        }
        uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
        std::memcpy(&s0_u16, bp0 + 64, 2); std::memcpy(&s1_u16, bp1 + 64, 2);
        std::memcpy(&s2_u16, bp2 + 64, 2); std::memcpy(&s3_u16, bp3 + 64, 2);
        __m128 wsc4 = fp16x4_to_f32_avx2(s0_u16, s1_u16, s2_u16, s3_u16);

        __m512i wu0 = _mm512_xor_si512(_mm512_loadu_si512(bp0), x80);
        __m512i wu1 = _mm512_xor_si512(_mm512_loadu_si512(bp1), x80);
        __m512i wu2 = _mm512_xor_si512(_mm512_loadu_si512(bp2), x80);
        __m512i wu3 = _mm512_xor_si512(_mm512_loadu_si512(bp3), x80);

        auto step_tok = [&](int m, __m128 &acc_m) {
            const ActQ8LinBlock64 &xb = X_q8[size_t(m) * nb + b];
            __m512i xv = _mm512_loadu_si512(xb.q64_ptr());
            __m128i s4 = _mm_sub_epi32(
                hadd4_epi32_avx512(_mm512_dpbusd_epi32(z512, wu0, xv), _mm512_dpbusd_epi32(z512, wu1, xv),
                                   _mm512_dpbusd_epi32(z512, wu2, xv), _mm512_dpbusd_epi32(z512, wu3, xv)),
                _mm_set1_epi32(xb.sum_x * 128));
            acc_m = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc_m);
        };
        step_tok(0, acc0);
        step_tok(1, acc1);
        if constexpr (MB >= 3) step_tok(2, acc2);
        if constexpr (MB >= 4) step_tok(3, acc3);
    }
    _mm_storeu_ps(out_m4[0], acc0);
    _mm_storeu_ps(out_m4[1], acc1);
    if constexpr (MB >= 3) _mm_storeu_ps(out_m4[2], acc2);
    if constexpr (MB >= 4) _mm_storeu_ps(out_m4[3], acc3);
}

template <int MB>
inline void dot_q8_0_2rows_q8_m_avx512(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8LinBlock64 *X_q8, int nb, float out0[MB], float out1[MB]
) {
    __m512i x80  = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i z512 = _mm512_setzero_si512();
    __m128 acc0  = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const size_t boff = size_t(b) * 66;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
        if (b + 2 < nb) { prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132); }
        uint16_t s0_u16, s1_u16;
        std::memcpy(&s0_u16, bp0 + 64, 2);
        std::memcpy(&s1_u16, bp1 + 64, 2);
        float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);
        __m512i wu0 = _mm512_xor_si512(_mm512_loadu_si512(bp0), x80);
        __m512i wu1 = _mm512_xor_si512(_mm512_loadu_si512(bp1), x80);

        const ActQ8LinBlock64 &xb0 = X_q8[size_t(0) * nb + b];
        const ActQ8LinBlock64 &xb1 = X_q8[size_t(1) * nb + b];
        __m512i xv0 = _mm512_loadu_si512(xb0.q64_ptr());
        __m512i xv1 = _mm512_loadu_si512(xb1.q64_ptr());
        __m512i p00 = _mm512_dpbusd_epi32(z512, wu0, xv0), p10 = _mm512_dpbusd_epi32(z512, wu1, xv0);
        __m512i p01 = _mm512_dpbusd_epi32(z512, wu0, xv1), p11 = _mm512_dpbusd_epi32(z512, wu1, xv1);
        __m512i p02 = z512, p12 = z512, p03 = z512, p13 = z512;
        float s2 = 0.0f, s3 = 0.0f;
        int32_t b2 = 0, b3 = 0;
        if constexpr (MB >= 3) {
            const ActQ8LinBlock64 &xb2 = X_q8[size_t(2) * nb + b];
            __m512i xv2 = _mm512_loadu_si512(xb2.q64_ptr());
            p02 = _mm512_dpbusd_epi32(z512, wu0, xv2); p12 = _mm512_dpbusd_epi32(z512, wu1, xv2);
            s2 = xb2.scale; b2 = xb2.sum_x * 128;
        }
        if constexpr (MB >= 4) {
            const ActQ8LinBlock64 &xb3 = X_q8[size_t(3) * nb + b];
            __m512i xv3 = _mm512_loadu_si512(xb3.q64_ptr());
            p03 = _mm512_dpbusd_epi32(z512, wu0, xv3); p13 = _mm512_dpbusd_epi32(z512, wu1, xv3);
            s3 = xb3.scale; b3 = xb3.sum_x * 128;
        }
        __m128  xsc4   = _mm_set_ps(s3, s2, xb1.scale, xb0.scale);
        __m128i xbias4 = _mm_set_epi32(b3, b2, xb1.sum_x * 128, xb0.sum_x * 128);
        acc0 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_sub_epi32(hadd4_epi32_avx512(p00, p01, p02, p03), xbias4)), _mm_mul_ps(_mm_set1_ps(wsc0), xsc4), acc0);
        acc1 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_sub_epi32(hadd4_epi32_avx512(p10, p11, p12, p13), xbias4)), _mm_mul_ps(_mm_set1_ps(wsc1), xsc4), acc1);
    }
    alignas(16) float t0[4], t1[4];
    _mm_store_ps(t0, acc0);
    _mm_store_ps(t1, acc1);
    for (int m = 0; m < MB; ++m) { out0[m] = t0[m]; out1[m] = t1[m]; }
}

inline void dot_q8_0_4rows_q8_many_avx512(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8LinBlock64 *X_q8, int mb, int nb, float (*out_m4)[4]
) {
    __m512i x80  = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i z512 = _mm512_setzero_si512();
    const __m512i idx_rep4 = _mm512_set_epi32(3,3,3,3, 2,2,2,2, 1,1,1,1, 0,0,0,0);

    int m0 = 0;
    for (; m0 + 4 <= mb; m0 += 4) {
        __m512 a00 = _mm512_setzero_ps(), a10 = _mm512_setzero_ps(), a20 = _mm512_setzero_ps(), a30 = _mm512_setzero_ps();
        __m512 a01 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
        __m512 a02 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps();
        __m512 a03 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
        __m512 bias_all = _mm512_setzero_ps();

        const ActQ8LinBlock64 *xb_0 = X_q8 + size_t(m0 + 0) * nb;
        const ActQ8LinBlock64 *xb_1 = X_q8 + size_t(m0 + 1) * nb;
        const ActQ8LinBlock64 *xb_2 = X_q8 + size_t(m0 + 2) * nb;
        const ActQ8LinBlock64 *xb_3 = X_q8 + size_t(m0 + 3) * nb;

        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 66;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
            if (b + 2 < nb) {
                prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132);
                prefetch_l1(bp2 + 132); prefetch_l1(bp3 + 132);
            }
            uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
            std::memcpy(&s0_u16, bp0 + 64, 2); std::memcpy(&s1_u16, bp1 + 64, 2);
            std::memcpy(&s2_u16, bp2 + 64, 2); std::memcpy(&s3_u16, bp3 + 64, 2);
            __m128 wsc4 = fp16x4_to_f32_avx2(s0_u16, s1_u16, s2_u16, s3_u16);

            __m512i wu0 = _mm512_xor_si512(_mm512_loadu_si512(bp0), x80);
            __m512i wu1 = _mm512_xor_si512(_mm512_loadu_si512(bp1), x80);
            __m512i wu2 = _mm512_xor_si512(_mm512_loadu_si512(bp2), x80);
            __m512i wu3 = _mm512_xor_si512(_mm512_loadu_si512(bp3), x80);

            const ActQ8LinBlock64 &x0 = xb_0[b];
            {
                __m512i xv = _mm512_loadu_si512(x0.q64_ptr());
                __m128 sc = _mm_mul_ps(wsc4, _mm_set1_ps(x0.scale));
                a00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu0, xv)), _mm512_broadcastss_ps(sc), a00);
                a10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu1, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0x55)), a10);
                a20 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu2, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xAA)), a20);
                a30 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu3, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xFF)), a30);
            }
            const ActQ8LinBlock64 &x1 = xb_1[b];
            {
                __m512i xv = _mm512_loadu_si512(x1.q64_ptr());
                __m128 sc = _mm_mul_ps(wsc4, _mm_set1_ps(x1.scale));
                a01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu0, xv)), _mm512_broadcastss_ps(sc), a01);
                a11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu1, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0x55)), a11);
                a21 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu2, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xAA)), a21);
                a31 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu3, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xFF)), a31);
            }
            const ActQ8LinBlock64 &x2 = xb_2[b];
            {
                __m512i xv = _mm512_loadu_si512(x2.q64_ptr());
                __m128 sc = _mm_mul_ps(wsc4, _mm_set1_ps(x2.scale));
                a02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu0, xv)), _mm512_broadcastss_ps(sc), a02);
                a12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu1, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0x55)), a12);
                a22 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu2, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xAA)), a22);
                a32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu3, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xFF)), a32);
            }
            const ActQ8LinBlock64 &x3 = xb_3[b];
            {
                __m512i xv = _mm512_loadu_si512(x3.q64_ptr());
                __m128 sc = _mm_mul_ps(wsc4, _mm_set1_ps(x3.scale));
                a03 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu0, xv)), _mm512_broadcastss_ps(sc), a03);
                a13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu1, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0x55)), a13);
                a23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu2, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xAA)), a23);
                a33 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, wu3, xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xFF)), a33);
            }
            __m128 b0123 = _mm_set_ps(x3.bias_sc, x2.bias_sc, x1.bias_sc, x0.bias_sc);
            __m512 b_rep = _mm512_permutexvar_ps(idx_rep4, _mm512_castps128_ps512(b0123));
            bias_all = _mm512_fmadd_ps(_mm512_broadcast_f32x4(wsc4), b_rep, bias_all);
        }

        _mm_storeu_ps(out_m4[m0 + 0], _mm_sub_ps(hsum4_m512_ps(a00, a10, a20, a30), _mm512_castps512_ps128(bias_all)));
        _mm_storeu_ps(out_m4[m0 + 1], _mm_sub_ps(hsum4_m512_ps(a01, a11, a21, a31), _mm512_extractf32x4_ps(bias_all, 1)));
        _mm_storeu_ps(out_m4[m0 + 2], _mm_sub_ps(hsum4_m512_ps(a02, a12, a22, a32), _mm512_extractf32x4_ps(bias_all, 2)));
        _mm_storeu_ps(out_m4[m0 + 3], _mm_sub_ps(hsum4_m512_ps(a03, a13, a23, a33), _mm512_extractf32x4_ps(bias_all, 3)));
    }
    for (; m0 < mb; ++m0) {
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m128 bias4 = _mm_setzero_ps();
        const ActQ8LinBlock64 *xb_m = X_q8 + size_t(m0) * nb;
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 66;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
            uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
            std::memcpy(&s0_u16, bp0 + 64, 2); std::memcpy(&s1_u16, bp1 + 64, 2);
            std::memcpy(&s2_u16, bp2 + 64, 2); std::memcpy(&s3_u16, bp3 + 64, 2);
            __m128 wsc4 = fp16x4_to_f32_avx2(s0_u16, s1_u16, s2_u16, s3_u16);
            const ActQ8LinBlock64 &xt = xb_m[b];
            __m512i xv = _mm512_loadu_si512(xt.q64_ptr());
            __m128 sc = _mm_mul_ps(wsc4, _mm_set1_ps(xt.scale));
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, _mm512_xor_si512(_mm512_loadu_si512(bp0), x80), xv)), _mm512_broadcastss_ps(sc), a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, _mm512_xor_si512(_mm512_loadu_si512(bp1), x80), xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0x55)), a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, _mm512_xor_si512(_mm512_loadu_si512(bp2), x80), xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xAA)), a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, _mm512_xor_si512(_mm512_loadu_si512(bp3), x80), xv)), _mm512_broadcastss_ps(_mm_permute_ps(sc, 0xFF)), a3);
            bias4 = _mm_fmadd_ps(wsc4, _mm_set1_ps(xt.bias_sc), bias4);
        }
        _mm_storeu_ps(out_m4[m0], _mm_sub_ps(hsum4_m512_ps(a0, a1, a2, a3), bias4));
    }
}
#endif // CUCKOO_X86_AVX512_VNNI

// 0-ULP BIT-EXACT, zero-spill 256-bit AVX2 / AVX-VNNI Q8_0_G64 dot products (66B / 64 int8 weights + fp16 scale)
// Under AVX-VNNI (`CUCKOO_X86_VNNI`), uses unsigned `w ^ 0x80` + `vpdpbusd` with ZERO `vpsignb` and ZERO `vpabsb`!
template <int MB>
inline void dot_q8_0_row_q8_m_avx2(const uint8_t *row_ptr, const ActQ8LinBlock64 *X_q8, int nb, float *out) {
#if defined(CUCKOO_X86_VNNI)
    __m256i x80   = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256i dummy = _mm256_setzero_si256();
    __m128 acc4   = _mm_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 66;
        if (b + 2 < nb) prefetch_l1(bp + 132);
        uint16_t sc_u16; std::memcpy(&sc_u16, bp + 64, 2);
        float w_sc = fp16_to_f32(sc_u16);
        __m256i wu0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp + 0)),  x80);
        __m256i wu1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp + 32)), x80);

        if constexpr (MB == 1) {
            const ActQ8LinBlock64 &xb = X_q8[b];
            int32_t s = hsum_epi32_avx2(avx2_dot_u8s8_pair_i32(
                wu0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 0)),
                wu1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 32)), dummy)) - xb.sum_x * 128;
            acc4 = _mm_fmadd_ss(_mm_set_ss(float(s)), _mm_set_ss(w_sc * xb.scale), acc4);
        } else {
            auto dot_tok = [&](int m) -> __m256i {
                const ActQ8LinBlock64 &xb = X_q8[size_t(m) * nb + b];
                return avx2_dot_u8s8_pair_i32(
                    wu0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 0)),
                    wu1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 32)), dummy);
            };
            __m256i p0 = dot_tok(0), p1 = dot_tok(1);
            __m256i p2 = _mm256_setzero_si256(), p3 = _mm256_setzero_si256();
            float s2 = 0.0f, s3 = 0.0f;
            int32_t b2 = 0, b3 = 0;
            if constexpr (MB >= 3) { p2 = dot_tok(2); s2 = X_q8[size_t(2) * nb + b].scale; b2 = X_q8[size_t(2) * nb + b].sum_x * 128; }
            if constexpr (MB >= 4) { p3 = dot_tok(3); s3 = X_q8[size_t(3) * nb + b].scale; b3 = X_q8[size_t(3) * nb + b].sum_x * 128; }
            __m128i s4 = _mm_sub_epi32(hadd4_epi32_avx2(p0, p1, p2, p3),
                                       _mm_set_epi32(b3, b2, X_q8[size_t(1) * nb + b].sum_x * 128, X_q8[size_t(0) * nb + b].sum_x * 128));
            __m128 xsc = _mm_set_ps(s3, s2, X_q8[size_t(1) * nb + b].scale, X_q8[size_t(0) * nb + b].scale);
            acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(_mm_set1_ps(w_sc), xsc), acc4);
        }
    }
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, acc4);
    for (int m = 0; m < MB; ++m) out[m] = tmp[m];
#else
    __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc4 = _mm_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 66;
        if (b + 2 < nb) prefetch_l1(bp + 132);
        uint16_t sc_u16; std::memcpy(&sc_u16, bp + 64, 2);
        float w_sc = fp16_to_f32(sc_u16);
        __m256i w0  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp + 0));
        __m256i w1  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp + 32));
        __m256i aw0 = _mm256_abs_epi8(w0);
        __m256i aw1 = _mm256_abs_epi8(w1);

        if constexpr (MB == 1) {
            const ActQ8LinBlock64 &xb = X_q8[b];
            __m256i sx0 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 0)),  w0);
            __m256i sx1 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 32)), w1);
            int32_t s   = hsum_epi32_avx2(avx2_dot_u8s8_pair_i32(aw0, sx0, aw1, sx1, ones16));
            acc4 = _mm_fmadd_ss(_mm_set_ss(float(s)), _mm_set_ss(w_sc * xb.scale), acc4);
        } else {
            auto dot_tok = [&](int m) -> __m256i {
                const ActQ8LinBlock64 &xb = X_q8[size_t(m) * nb + b];
                __m256i sx0 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 0)),  w0);
                __m256i sx1 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 32)), w1);
                return avx2_dot_u8s8_pair_i32(aw0, sx0, aw1, sx1, ones16);
            };
            __m256i p0 = dot_tok(0), p1 = dot_tok(1);
            __m256i p2 = _mm256_setzero_si256(), p3 = _mm256_setzero_si256();
            float s2 = 0.0f, s3 = 0.0f;
            if constexpr (MB >= 3) { p2 = dot_tok(2); s2 = X_q8[size_t(2) * nb + b].scale; }
            if constexpr (MB >= 4) { p3 = dot_tok(3); s3 = X_q8[size_t(3) * nb + b].scale; }
            __m128i s4 = hadd4_epi32_avx2(p0, p1, p2, p3);
            __m128 xsc = _mm_set_ps(s3, s2, X_q8[size_t(1) * nb + b].scale, X_q8[size_t(0) * nb + b].scale);
            acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(_mm_set1_ps(w_sc), xsc), acc4);
        }
    }
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, acc4);
    for (int m = 0; m < MB; ++m) out[m] = tmp[m];
#endif
}

inline void dot_q8_0_4rows_q8_m1_avx2(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8LinBlock64 *X_q8, int nb, float out[4]
) {
#if defined(CUCKOO_X86_VNNI)
    __m256i x80   = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256i dummy = _mm256_setzero_si256();
    __m128 acc4   = _mm_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const ActQ8LinBlock64 &xb = X_q8[b];
        __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 0));
        __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 32));
        __m128i v_bias = _mm_set1_epi32(xb.sum_x * 128);
        const size_t boff = size_t(b) * 66;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132);
            prefetch_l1(bp2 + 132); prefetch_l1(bp3 + 132);
        }
        auto dot_row = [&](const uint8_t *bp) -> __m256i {
            __m256i wu0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp + 0)),  x80);
            __m256i wu1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp + 32)), x80);
            return avx2_dot_u8s8_pair_i32(wu0, x0, wu1, x1, dummy);
        };
        __m256i p0 = dot_row(bp0), p1 = dot_row(bp1), p2 = dot_row(bp2), p3 = dot_row(bp3);
        uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
        std::memcpy(&s0_u16, bp0 + 64, 2); std::memcpy(&s1_u16, bp1 + 64, 2);
        std::memcpy(&s2_u16, bp2 + 64, 2); std::memcpy(&s3_u16, bp3 + 64, 2);
        __m128 wsc4 = fp16x4_to_f32_avx2(s0_u16, s1_u16, s2_u16, s3_u16);
        __m128i s4  = _mm_sub_epi32(hadd4_epi32_avx2(p0, p1, p2, p3), v_bias);
        acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc4);
    }
    _mm_storeu_ps(out, acc4);
#else
    __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc4 = _mm_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const ActQ8LinBlock64 &xb = X_q8[b];
        __m256i x0  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 0));
        __m256i x1  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 32));
        __m256i ax0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.aq + 0));
        __m256i ax1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.aq + 32));
        const size_t boff = size_t(b) * 66;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132);
            prefetch_l1(bp2 + 132); prefetch_l1(bp3 + 132);
        }
        auto dot_row = [&](const uint8_t *bp) -> __m256i {
            __m256i sw0 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp + 0)),  x0);
            __m256i sw1 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp + 32)), x1);
            return avx2_dot_u8s8_pair_i32(ax0, sw0, ax1, sw1, ones16);
        };
        __m256i p0 = dot_row(bp0), p1 = dot_row(bp1), p2 = dot_row(bp2), p3 = dot_row(bp3);
        uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
        std::memcpy(&s0_u16, bp0 + 64, 2); std::memcpy(&s1_u16, bp1 + 64, 2);
        std::memcpy(&s2_u16, bp2 + 64, 2); std::memcpy(&s3_u16, bp3 + 64, 2);
        __m128 wsc4 = fp16x4_to_f32_avx2(s0_u16, s1_u16, s2_u16, s3_u16);
        __m128i s4  = hadd4_epi32_avx2(p0, p1, p2, p3);
        acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc4);
    }
    _mm_storeu_ps(out, acc4);
#endif
}

template <int MB>
inline void dot_q8_0_2rows_q8_m_avx2(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8LinBlock64 *X_q8, int nb, float out0[MB], float out1[MB]
) {
    dot_q8_0_row_q8_m_avx2<MB>(rp0, X_q8, nb, out0);
    dot_q8_0_row_q8_m_avx2<MB>(rp1, X_q8, nb, out1);
}

// 2-row x mb (`1 <= mb <= 32`) ZERO-HADD4, ZERO-SPILL 256-bit AVX2 / AVX-VNNI Q8_0_G64 prefill kernel (`M >= 5`)!
// Shares `X_q8` loads across 2 rows and accumulates in 4 __m256 float vectors with ZERO `vphaddd` inside `b = 0..nb-1`!
inline void dot_q8_0_2rows_q8_many_avx2(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8LinBlock64 *X_q8, int mb, int nb,
    float (*out_m4)[4], int col_off
) {
#if defined(CUCKOO_X86_VNNI)
    __m256i x80   = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256i dummy = _mm256_setzero_si256();
    int m0 = 0;
    for (; m0 + 2 <= mb; m0 += 2) {
        __m256 a00 = _mm256_setzero_ps(), a10 = _mm256_setzero_ps();
        __m256 a01 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        __m128 bias4 = _mm_setzero_ps();
        const ActQ8LinBlock64 *x_base0 = X_q8 + size_t(m0 + 0) * nb;
        const ActQ8LinBlock64 *x_base1 = X_q8 + size_t(m0 + 1) * nb;
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 66;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132); }
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 64, 2);
            std::memcpy(&s1_u16, bp1 + 64, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);
            __m256i wu00 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp0 +  0)), x80);
            __m256i wu01 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp0 + 32)), x80);
            __m256i wu10 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp1 +  0)), x80);
            __m256i wu11 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp1 + 32)), x80);

            const ActQ8LinBlock64 &x0 = x_base0[b];
            __m256i q00 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x0.q +  0));
            __m256i q01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x0.q + 32));
            a00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(avx2_dot_u8s8_pair_i32(wu00, q00, wu01, q01, dummy)), _mm256_set1_ps(wsc0 * x0.scale), a00);
            a10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(avx2_dot_u8s8_pair_i32(wu10, q00, wu11, q01, dummy)), _mm256_set1_ps(wsc1 * x0.scale), a10);

            const ActQ8LinBlock64 &x1 = x_base1[b];
            __m256i q10 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x1.q +  0));
            __m256i q11 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x1.q + 32));
            a01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(avx2_dot_u8s8_pair_i32(wu00, q10, wu01, q11, dummy)), _mm256_set1_ps(wsc0 * x1.scale), a01);
            a11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(avx2_dot_u8s8_pair_i32(wu10, q10, wu11, q11, dummy)), _mm256_set1_ps(wsc1 * x1.scale), a11);

            bias4 = _mm_fmadd_ps(_mm_set_ps(wsc1, wsc0, wsc1, wsc0), _mm_set_ps(x1.bias_sc, x1.bias_sc, x0.bias_sc, x0.bias_sc), bias4);
        }
        alignas(16) float tmp[4];
        _mm_store_ps(tmp, _mm_sub_ps(hsum4_m256_ps(a00, a10, a01, a11), bias4));
        out_m4[m0 + 0][col_off + 0] = tmp[0]; out_m4[m0 + 0][col_off + 1] = tmp[1];
        out_m4[m0 + 1][col_off + 0] = tmp[2]; out_m4[m0 + 1][col_off + 1] = tmp[3];
    }
    if (m0 < mb) {
        dot_q8_0_row_q8_m_avx2<1>(rp0, X_q8 + size_t(m0) * nb, nb, &out_m4[m0][col_off + 0]);
        dot_q8_0_row_q8_m_avx2<1>(rp1, X_q8 + size_t(m0) * nb, nb, &out_m4[m0][col_off + 1]);
    }
#else
    __m256i ones16 = _mm256_set1_epi16(1);
    int m0 = 0;
    for (; m0 + 2 <= mb; m0 += 2) {
        __m256 a00 = _mm256_setzero_ps(), a10 = _mm256_setzero_ps();
        __m256 a01 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        const ActQ8LinBlock64 *x_base0 = X_q8 + size_t(m0 + 0) * nb;
        const ActQ8LinBlock64 *x_base1 = X_q8 + size_t(m0 + 1) * nb;
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 66;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132); }
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 64, 2);
            std::memcpy(&s1_u16, bp1 + 64, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);

            __m256i w00  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp0 +  0));
            __m256i w01  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp0 + 32));
            __m256i aw00 = _mm256_abs_epi8(w00), aw01 = _mm256_abs_epi8(w01);
            __m256i w10  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp1 +  0));
            __m256i w11  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp1 + 32));
            __m256i aw10 = _mm256_abs_epi8(w10), aw11 = _mm256_abs_epi8(w11);

            const ActQ8LinBlock64 &x0 = x_base0[b];
            __m256i q00 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x0.q +  0));
            __m256i q01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x0.q + 32));
            a00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(avx2_dot_u8s8_pair_i32(aw00, _mm256_sign_epi8(q00, w00), aw01, _mm256_sign_epi8(q01, w01), ones16)), _mm256_set1_ps(wsc0 * x0.scale), a00);
            a10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(avx2_dot_u8s8_pair_i32(aw10, _mm256_sign_epi8(q00, w10), aw11, _mm256_sign_epi8(q01, w11), ones16)), _mm256_set1_ps(wsc1 * x0.scale), a10);

            const ActQ8LinBlock64 &x1 = x_base1[b];
            __m256i q10 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x1.q +  0));
            __m256i q11 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x1.q + 32));
            a01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(avx2_dot_u8s8_pair_i32(aw00, _mm256_sign_epi8(q10, w00), aw01, _mm256_sign_epi8(q11, w01), ones16)), _mm256_set1_ps(wsc0 * x1.scale), a01);
            a11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(avx2_dot_u8s8_pair_i32(aw10, _mm256_sign_epi8(q10, w10), aw11, _mm256_sign_epi8(q11, w11), ones16)), _mm256_set1_ps(wsc1 * x1.scale), a11);
        }
        alignas(16) float tmp[4];
        _mm_store_ps(tmp, hsum4_m256_ps(a00, a10, a01, a11));
        out_m4[m0 + 0][col_off + 0] = tmp[0]; out_m4[m0 + 0][col_off + 1] = tmp[1];
        out_m4[m0 + 1][col_off + 0] = tmp[2]; out_m4[m0 + 1][col_off + 1] = tmp[3];
    }
    if (m0 < mb) {
        dot_q8_0_row_q8_m_avx2<1>(rp0, X_q8 + size_t(m0) * nb, nb, &out_m4[m0][col_off + 0]);
        dot_q8_0_row_q8_m_avx2<1>(rp1, X_q8 + size_t(m0) * nb, nb, &out_m4[m0][col_off + 1]);
    }
#endif
}

// Fast AVX2 column SAXPY using `_mm256_shuffle_epi8` (zero scalar LUT indexing!)
template <int MB>
inline void saxpy_q4_lut16_col_fast_m_avx2(const uint8_t *col_ptr, const float *x_vals, float *Y, int stride_R, int b0, int b1, const int8_t *lut16_i8) {
    __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(lut16_i8));
    __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    constexpr float INV_127 = 1.0f / 127.0f;

    for (int b = b0; b < b1; ++b) {
        const uint8_t *bp = col_ptr + size_t(b) * 34;
        uint16_t sc_u16;
        std::memcpy(&sc_u16, bp + 32, 2);
        float sc = fp16_to_f32(sc_u16) * INV_127;
        __m256 va[MB];
        for (int m = 0; m < MB; ++m) va[m] = _mm256_set1_ps(x_vals[m] * sc);

        __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp));
        __m256i we  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw, mask0f));
        __m256i wo  = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
        // Interleave back to original [w0, w1, ..., w63] in 4 x 16-byte chunks
        __m128i e_lo = _mm256_castsi256_si128(we), e_hi = _mm256_extracti128_si256(we, 1);
        __m128i o_lo = _mm256_castsi256_si128(wo), o_hi = _mm256_extracti128_si256(wo, 1);
        __m128i w16[4] = {
            _mm_unpacklo_epi8(e_lo, o_lo),
            _mm_unpackhi_epi8(e_lo, o_lo),
            _mm_unpacklo_epi8(e_hi, o_hi),
            _mm_unpackhi_epi8(e_hi, o_hi)
        };
        for (int q = 0; q < 4; ++q) {
            __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w16[q]));
            __m256 wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w16[q], 8)));
            for (int m = 0; m < MB; ++m) {
                float *yb = Y + size_t(m) * stride_R + b * 64 + q * 16;
                _mm256_storeu_ps(yb + 0, _mm256_fmadd_ps(va[m], wf0, _mm256_loadu_ps(yb + 0)));
                _mm256_storeu_ps(yb + 8, _mm256_fmadd_ps(va[m], wf1, _mm256_loadu_ps(yb + 8)));
            }
        }
    }
}
#endif

#if defined(CUCKOO_SIMD_NEON)
// Ultra-fast ARM64 NEON 1-cycle LUT16 dot product (`vqtbl1q_s8` + `vdotq_s32` -> 14 instructions / 64 weights!)
template <int MB>
inline void dot_q4_lut16_row_q8_m_neon(const uint8_t *row_ptr, const ActQ8Block64 *X_q8, int nb, const int8_t *lut16_i8, float *out) {
    int8x16_t tbl = vld1q_s8(lut16_i8);
    uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    float acc_f[MB] = {};

    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 34;
        if (b + 2 < nb) prefetch_l1(bp + 68);
        uint16_t sc_u16;
        std::memcpy(&sc_u16, bp + 32, 2);
        float w_sc = fp16_to_f32(sc_u16);

        uint8x16_t raw0 = vld1q_u8(bp + 0);
        uint8x16_t raw1 = vld1q_u8(bp + 16);
        int8x16_t we0 = vqtbl1q_s8(tbl, vandq_u8(raw0, mask0f));
        int8x16_t wo0 = vqtbl1q_s8(tbl, vshrq_n_u8(raw0, 4));
        int8x16_t we1 = vqtbl1q_s8(tbl, vandq_u8(raw1, mask0f));
        int8x16_t wo1 = vqtbl1q_s8(tbl, vshrq_n_u8(raw1, 4));

        for (int m = 0; m < MB; ++m) {
            const ActQ8Block64 &xb = X_q8[size_t(m) * nb + b];
            int32x4_t s = vdupq_n_s32(0);
            s = neon_dot_s8(s, we0, vld1q_s8(xb.even + 0));
            s = neon_dot_s8(s, wo0, vld1q_s8(xb.odd  + 0));
            s = neon_dot_s8(s, we1, vld1q_s8(xb.even + 16));
            s = neon_dot_s8(s, wo1, vld1q_s8(xb.odd  + 16));
            acc_f[m] += float(vaddvq_s32(s)) * (w_sc * xb.scale);
        }
    }
    for (int m = 0; m < MB; ++m) out[m] = acc_f[m];
}

// 4-row unrolled ARM64 NEON Q4_LUT16_G64 (M=1 decode & lm_head): loads activation ONCE per 4 weight rows,
// reduces all 4 rows in ONE vectorized vpaddq_s32 + vfmaq_f32!
inline void dot_q4_lut16_4rows_q8_m1_neon(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8Block64 *X_q8, int nb, const int8_t *lut16_i8, float out[4]
) {
    int8x16_t tbl = vld1q_s8(lut16_i8);
    uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    float32x4_t acc4 = vdupq_n_f32(0.0f);

    for (int b = 0; b < nb; ++b) {
        const ActQ8Block64 &xb = X_q8[b];
        int8x16_t xe0 = vld1q_s8(xb.even + 0);
        int8x16_t xo0 = vld1q_s8(xb.odd  + 0);
        int8x16_t xe1 = vld1q_s8(xb.even + 16);
        int8x16_t xo1 = vld1q_s8(xb.odd  + 16);
        float xsc = xb.scale;

        const size_t boff = size_t(b) * 34;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68);
            prefetch_l1(bp2 + 68); prefetch_l1(bp3 + 68);
        }

        auto row_s32 = [&](const uint8_t *bp, float &wsc) -> int32x4_t {
            uint16_t sc_u16; std::memcpy(&sc_u16, bp + 32, 2);
            wsc = fp16_to_f32(sc_u16);
            uint8x16_t r0 = vld1q_u8(bp + 0);
            uint8x16_t r1 = vld1q_u8(bp + 16);
            int32x4_t s = vdupq_n_s32(0);
            s = neon_dot_s8(s, vqtbl1q_s8(tbl, vandq_u8(r0, mask0f)), xe0);
            s = neon_dot_s8(s, vqtbl1q_s8(tbl, vshrq_n_u8(r0, 4)),    xo0);
            s = neon_dot_s8(s, vqtbl1q_s8(tbl, vandq_u8(r1, mask0f)), xe1);
            s = neon_dot_s8(s, vqtbl1q_s8(tbl, vshrq_n_u8(r1, 4)),    xo1);
            return s;
        };
        float sc_arr[4];
        int32x4_t s0 = row_s32(bp0, sc_arr[0]);
        int32x4_t s1 = row_s32(bp1, sc_arr[1]);
        int32x4_t s2 = row_s32(bp2, sc_arr[2]);
        int32x4_t s3 = row_s32(bp3, sc_arr[3]);
        int32x4_t sums4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        float32x4_t sc4 = vmulq_n_f32(vld1q_f32(sc_arr), xsc);
        acc4 = vfmaq_f32(acc4, vcvtq_f32_s32(sums4), sc4);
    }
    vst1q_f32(out, acc4);
}

// 2-row x MB ARM64 NEON Q4_LUT16_G64 (batched MTP verify M=2..4 & prefill):
// Shares X_q8 loads across 2 weight rows + uses vectorized vpaddq_s32/vfmaq_f32 when MB==4!
template <int MB>
inline void dot_q4_lut16_2rows_q8_m_neon(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8Block64 *X_q8, int nb, const int8_t *lut16_i8, float out0[MB], float out1[MB]
) {
    int8x16_t tbl = vld1q_s8(lut16_i8);
    uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    if constexpr (MB == 4) {
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 34;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68); }
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 32, 2);
            std::memcpy(&s1_u16, bp1 + 32, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);

            uint8x16_t r00 = vld1q_u8(bp0 + 0), r01 = vld1q_u8(bp0 + 16);
            int8x16_t we00 = vqtbl1q_s8(tbl, vandq_u8(r00, mask0f));
            int8x16_t wo00 = vqtbl1q_s8(tbl, vshrq_n_u8(r00, 4));
            int8x16_t we01 = vqtbl1q_s8(tbl, vandq_u8(r01, mask0f));
            int8x16_t wo01 = vqtbl1q_s8(tbl, vshrq_n_u8(r01, 4));

            uint8x16_t r10 = vld1q_u8(bp1 + 0), r11 = vld1q_u8(bp1 + 16);
            int8x16_t we10 = vqtbl1q_s8(tbl, vandq_u8(r10, mask0f));
            int8x16_t wo10 = vqtbl1q_s8(tbl, vshrq_n_u8(r10, 4));
            int8x16_t we11 = vqtbl1q_s8(tbl, vandq_u8(r11, mask0f));
            int8x16_t wo11 = vqtbl1q_s8(tbl, vshrq_n_u8(r11, 4));

            int32x4_t p0[4], p1[4];
            float xsc_arr[4];
            for (int m = 0; m < 4; ++m) {
                const ActQ8Block64 &xb = X_q8[size_t(m) * nb + b];
                xsc_arr[m] = xb.scale;
                int8x16_t xe0 = vld1q_s8(xb.even + 0),  xo0 = vld1q_s8(xb.odd  + 0);
                int8x16_t xe1 = vld1q_s8(xb.even + 16), xo1 = vld1q_s8(xb.odd  + 16);
                int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0);
                t0 = neon_dot_s8(t0, we00, xe0); t1 = neon_dot_s8(t1, we10, xe0);
                t0 = neon_dot_s8(t0, wo00, xo0); t1 = neon_dot_s8(t1, wo10, xo0);
                t0 = neon_dot_s8(t0, we01, xe1); t1 = neon_dot_s8(t1, we11, xe1);
                t0 = neon_dot_s8(t0, wo01, xo1); t1 = neon_dot_s8(t1, wo11, xo1);
                p0[m] = t0; p1[m] = t1;
            }
            float32x4_t xsc4 = vld1q_f32(xsc_arr);
            int32x4_t sum0 = vpaddq_s32(vpaddq_s32(p0[0], p0[1]), vpaddq_s32(p0[2], p0[3]));
            int32x4_t sum1 = vpaddq_s32(vpaddq_s32(p1[0], p1[1]), vpaddq_s32(p1[2], p1[3]));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sum0), vmulq_n_f32(xsc4, wsc0));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(sum1), vmulq_n_f32(xsc4, wsc1));
        }
        vst1q_f32(out0, acc0);
        vst1q_f32(out1, acc1);
    } else {
        float acc0[MB] = {}, acc1[MB] = {};
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 34;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68); }
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 32, 2);
            std::memcpy(&s1_u16, bp1 + 32, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);
            uint8x16_t r00 = vld1q_u8(bp0 + 0), r01 = vld1q_u8(bp0 + 16);
            int8x16_t we00 = vqtbl1q_s8(tbl, vandq_u8(r00, mask0f)), wo00 = vqtbl1q_s8(tbl, vshrq_n_u8(r00, 4));
            int8x16_t we01 = vqtbl1q_s8(tbl, vandq_u8(r01, mask0f)), wo01 = vqtbl1q_s8(tbl, vshrq_n_u8(r01, 4));
            uint8x16_t r10 = vld1q_u8(bp1 + 0), r11 = vld1q_u8(bp1 + 16);
            int8x16_t we10 = vqtbl1q_s8(tbl, vandq_u8(r10, mask0f)), wo10 = vqtbl1q_s8(tbl, vshrq_n_u8(r10, 4));
            int8x16_t we11 = vqtbl1q_s8(tbl, vandq_u8(r11, mask0f)), wo11 = vqtbl1q_s8(tbl, vshrq_n_u8(r11, 4));
            for (int m = 0; m < MB; ++m) {
                const ActQ8Block64 &xb = X_q8[size_t(m) * nb + b];
                int8x16_t xe0 = vld1q_s8(xb.even + 0),  xo0 = vld1q_s8(xb.odd  + 0);
                int8x16_t xe1 = vld1q_s8(xb.even + 16), xo1 = vld1q_s8(xb.odd  + 16);
                int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0);
                t0 = neon_dot_s8(t0, we00, xe0); t1 = neon_dot_s8(t1, we10, xe0);
                t0 = neon_dot_s8(t0, wo00, xo0); t1 = neon_dot_s8(t1, wo10, xo0);
                t0 = neon_dot_s8(t0, we01, xe1); t1 = neon_dot_s8(t1, we11, xe1);
                t0 = neon_dot_s8(t0, wo01, xo1); t1 = neon_dot_s8(t1, wo11, xo1);
                acc0[m] += float(vaddvq_s32(t0)) * (wsc0 * xb.scale);
                acc1[m] += float(vaddvq_s32(t1)) * (wsc1 * xb.scale);
            }
        }
        for (int m = 0; m < MB; ++m) { out0[m] = acc0[m]; out1[m] = acc1[m]; }
    }
}

// Ultra-fast ARM64 NEON Q8_0_G64 dot product (zero LUT lookups, pure hardware vdotq_s32!)
template <int MB>
inline void dot_q8_0_row_q8_m_neon(const uint8_t *row_ptr, const ActQ8LinBlock64 *X_q8, int nb, float *out) {
    float acc_f[MB] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = row_ptr + size_t(b) * 66;
        if (b + 2 < nb) prefetch_l1(bp + 132);
        uint16_t sc_u16; std::memcpy(&sc_u16, bp + 64, 2);
        float w_sc = fp16_to_f32(sc_u16);
        const int8_t *wp = reinterpret_cast<const int8_t *>(bp);
        int8x16_t w0 = vld1q_s8(wp +  0), w1 = vld1q_s8(wp + 16);
        int8x16_t w2 = vld1q_s8(wp + 32), w3 = vld1q_s8(wp + 48);
        for (int m = 0; m < MB; ++m) {
            const ActQ8LinBlock64 &xb = X_q8[size_t(m) * nb + b];
            int32x4_t s = vdupq_n_s32(0);
            s = neon_dot_s8(s, w0, vld1q_s8(xb.q +  0));
            s = neon_dot_s8(s, w1, vld1q_s8(xb.q + 16));
            s = neon_dot_s8(s, w2, vld1q_s8(xb.q + 32));
            s = neon_dot_s8(s, w3, vld1q_s8(xb.q + 48));
            acc_f[m] += float(vaddvq_s32(s)) * (w_sc * xb.scale);
        }
    }
    for (int m = 0; m < MB; ++m) out[m] = acc_f[m];
}

inline void dot_q8_0_4rows_q8_m1_neon(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8LinBlock64 *X_q8, int nb, float out[4]
) {
    float32x4_t acc4 = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const ActQ8LinBlock64 &xb = X_q8[b];
        int8x16_t x0 = vld1q_s8(xb.q +  0), x1 = vld1q_s8(xb.q + 16);
        int8x16_t x2 = vld1q_s8(xb.q + 32), x3 = vld1q_s8(xb.q + 48);
        float xsc = xb.scale;
        const size_t boff = size_t(b) * 66;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132);
            prefetch_l1(bp2 + 132); prefetch_l1(bp3 + 132);
        }
        auto row_s32 = [&](const uint8_t *bp, float &wsc) -> int32x4_t {
            uint16_t sc_u16; std::memcpy(&sc_u16, bp + 64, 2);
            wsc = fp16_to_f32(sc_u16);
            const int8_t *wp = reinterpret_cast<const int8_t *>(bp);
            int32x4_t s = vdupq_n_s32(0);
            s = neon_dot_s8(s, vld1q_s8(wp +  0), x0);
            s = neon_dot_s8(s, vld1q_s8(wp + 16), x1);
            s = neon_dot_s8(s, vld1q_s8(wp + 32), x2);
            s = neon_dot_s8(s, vld1q_s8(wp + 48), x3);
            return s;
        };
        float sc_arr[4];
        int32x4_t s0 = row_s32(bp0, sc_arr[0]);
        int32x4_t s1 = row_s32(bp1, sc_arr[1]);
        int32x4_t s2 = row_s32(bp2, sc_arr[2]);
        int32x4_t s3 = row_s32(bp3, sc_arr[3]);
        int32x4_t sums4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        acc4 = vfmaq_f32(acc4, vcvtq_f32_s32(sums4), vmulq_n_f32(vld1q_f32(sc_arr), xsc));
    }
    vst1q_f32(out, acc4);
}

template <int MB>
inline void dot_q8_0_2rows_q8_m_neon(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8LinBlock64 *X_q8, int nb, float out0[MB], float out1[MB]
) {
    if constexpr (MB == 4) {
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 66;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132); }
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 64, 2);
            std::memcpy(&s1_u16, bp1 + 64, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);
            const int8_t *w0p = reinterpret_cast<const int8_t *>(bp0);
            const int8_t *w1p = reinterpret_cast<const int8_t *>(bp1);
            int8x16_t w00 = vld1q_s8(w0p +  0), w01 = vld1q_s8(w0p + 16), w02 = vld1q_s8(w0p + 32), w03 = vld1q_s8(w0p + 48);
            int8x16_t w10 = vld1q_s8(w1p +  0), w11 = vld1q_s8(w1p + 16), w12 = vld1q_s8(w1p + 32), w13 = vld1q_s8(w1p + 48);
            int32x4_t p0[4], p1[4];
            float xsc_arr[4];
            for (int m = 0; m < 4; ++m) {
                const ActQ8LinBlock64 &xb = X_q8[size_t(m) * nb + b];
                xsc_arr[m] = xb.scale;
                int8x16_t x0 = vld1q_s8(xb.q +  0), x1 = vld1q_s8(xb.q + 16);
                int8x16_t x2 = vld1q_s8(xb.q + 32), x3 = vld1q_s8(xb.q + 48);
                int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0);
                t0 = neon_dot_s8(t0, w00, x0); t1 = neon_dot_s8(t1, w10, x0);
                t0 = neon_dot_s8(t0, w01, x1); t1 = neon_dot_s8(t1, w11, x1);
                t0 = neon_dot_s8(t0, w02, x2); t1 = neon_dot_s8(t1, w12, x2);
                t0 = neon_dot_s8(t0, w03, x3); t1 = neon_dot_s8(t1, w13, x3);
                p0[m] = t0; p1[m] = t1;
            }
            float32x4_t xsc4 = vld1q_f32(xsc_arr);
            int32x4_t sum0 = vpaddq_s32(vpaddq_s32(p0[0], p0[1]), vpaddq_s32(p0[2], p0[3]));
            int32x4_t sum1 = vpaddq_s32(vpaddq_s32(p1[0], p1[1]), vpaddq_s32(p1[2], p1[3]));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sum0), vmulq_n_f32(xsc4, wsc0));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(sum1), vmulq_n_f32(xsc4, wsc1));
        }
        vst1q_f32(out0, acc0);
        vst1q_f32(out1, acc1);
    } else {
        float acc0[MB] = {}, acc1[MB] = {};
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 66;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff;
            if (b + 2 < nb) { prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132); }
            uint16_t s0_u16, s1_u16;
            std::memcpy(&s0_u16, bp0 + 64, 2);
            std::memcpy(&s1_u16, bp1 + 64, 2);
            float wsc0 = fp16_to_f32(s0_u16), wsc1 = fp16_to_f32(s1_u16);
            const int8_t *w0p = reinterpret_cast<const int8_t *>(bp0);
            const int8_t *w1p = reinterpret_cast<const int8_t *>(bp1);
            int8x16_t w00 = vld1q_s8(w0p +  0), w01 = vld1q_s8(w0p + 16), w02 = vld1q_s8(w0p + 32), w03 = vld1q_s8(w0p + 48);
            int8x16_t w10 = vld1q_s8(w1p +  0), w11 = vld1q_s8(w1p + 16), w12 = vld1q_s8(w1p + 32), w13 = vld1q_s8(w1p + 48);
            for (int m = 0; m < MB; ++m) {
                const ActQ8LinBlock64 &xb = X_q8[size_t(m) * nb + b];
                int8x16_t x0 = vld1q_s8(xb.q +  0), x1 = vld1q_s8(xb.q + 16);
                int8x16_t x2 = vld1q_s8(xb.q + 32), x3 = vld1q_s8(xb.q + 48);
                int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0);
                t0 = neon_dot_s8(t0, w00, x0); t1 = neon_dot_s8(t1, w10, x0);
                t0 = neon_dot_s8(t0, w01, x1); t1 = neon_dot_s8(t1, w11, x1);
                t0 = neon_dot_s8(t0, w02, x2); t1 = neon_dot_s8(t1, w12, x2);
                t0 = neon_dot_s8(t0, w03, x3); t1 = neon_dot_s8(t1, w13, x3);
                acc0[m] += float(vaddvq_s32(t0)) * (wsc0 * xb.scale);
                acc1[m] += float(vaddvq_s32(t1)) * (wsc1 * xb.scale);
            }
        }
        for (int m = 0; m < MB; ++m) { out0[m] = acc0[m]; out1[m] = acc1[m]; }
    }
}

// Ultra-fast ARM64 NEON column SAXPY using `vqtbl1q_s8` + `vzip` (zero scalar LUT indexing!)
template <int MB>
inline void saxpy_q4_lut16_col_fast_m_neon(const uint8_t *col_ptr, const float *x_vals, float *Y, int stride_R, int b0, int b1, const int8_t *lut16_i8) {
    int8x16_t tbl = vld1q_s8(lut16_i8);
    uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    constexpr float INV_127 = 1.0f / 127.0f;

    for (int b = b0; b < b1; ++b) {
        const uint8_t *bp = col_ptr + size_t(b) * 34;
        uint16_t sc_u16;
        std::memcpy(&sc_u16, bp + 32, 2);
        float sc = fp16_to_f32(sc_u16) * INV_127;
        float32x4_t va[MB];
        for (int m = 0; m < MB; ++m) va[m] = vdupq_n_f32(x_vals[m] * sc);

        uint8x16_t raw0 = vld1q_u8(bp + 0);
        uint8x16_t raw1 = vld1q_u8(bp + 16);
        int8x16_t we0 = vqtbl1q_s8(tbl, vandq_u8(raw0, mask0f));
        int8x16_t wo0 = vqtbl1q_s8(tbl, vshrq_n_u8(raw0, 4));
        int8x16_t we1 = vqtbl1q_s8(tbl, vandq_u8(raw1, mask0f));
        int8x16_t wo1 = vqtbl1q_s8(tbl, vshrq_n_u8(raw1, 4));
        int8x16_t w16[4] = {
            vzip1q_s8(we0, wo0), vzip2q_s8(we0, wo0),
            vzip1q_s8(we1, wo1), vzip2q_s8(we1, wo1)
        };
        for (int q = 0; q < 4; ++q) {
            int16x8_t lo16 = vmovl_s8(vget_low_s8(w16[q]));
            int16x8_t hi16 = vmovl_s8(vget_high_s8(w16[q]));
            float32x4_t wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
            float32x4_t wf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
            float32x4_t wf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
            float32x4_t wf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
            for (int m = 0; m < MB; ++m) {
                float *yb = Y + size_t(m) * stride_R + b * 64 + q * 16;
                vst1q_f32(yb +  0, vfmaq_f32(vld1q_f32(yb +  0), va[m], wf0));
                vst1q_f32(yb +  4, vfmaq_f32(vld1q_f32(yb +  4), va[m], wf1));
                vst1q_f32(yb +  8, vfmaq_f32(vld1q_f32(yb +  8), va[m], wf2));
                vst1q_f32(yb + 12, vfmaq_f32(vld1q_f32(yb + 12), va[m], wf3));
            }
        }
    }
}
#endif

template <int MB>
inline void dispatch_dot_row_m(TensorDType dt, const uint8_t *rp, const float *X, int C, int nb, const QuantTables &qt, float *out) {
    if (dt == TensorDType::F32) {
        const float *w = reinterpret_cast<const float *>(rp);
        for (int m = 0; m < MB; ++m) {
            const float *xm = X + size_t(m) * C;
            float s = 0.0f;
            for (int c = 0; c < C; ++c) s += w[c] * xm[c];
            out[m] = s;
        }
    } else if (dt == TensorDType::F16) {
        const uint16_t *w = reinterpret_cast<const uint16_t *>(rp);
        for (int m = 0; m < MB; ++m) {
            const float *xm = X + size_t(m) * C;
            float s = 0.0f;
            for (int c = 0; c < C; ++c) s += fp16_to_f32(w[c]) * xm[c];
            out[m] = s;
        }
    } else if (dt == TensorDType::Q4_LUT16_G64) {
#if defined(CUCKOO_SIMD_AVX2)
        dot_q4_lut16_row_m_avx2<MB>(rp, X, C, nb, qt.lut16, out);
#elif defined(CUCKOO_SIMD_NEON)
        dot_q4_lut16_row_m_neon<MB>(rp, X, C, nb, qt.lut16, out);
#else
        dot_q4_lut16_row_m_scalar<MB>(rp, X, C, nb, qt.lut16, out);
#endif
    } else if (dt == TensorDType::Q8_0_G64) {
        dot_q8_0_row_m_scalar<MB>(rp, X, C, nb, out);
    } else {
#if defined(CUCKOO_SIMD_AVX2)
        dot_q3_vq256_row_m_avx2<MB>(rp, X, C, nb, qt.vq256, out);
#elif defined(CUCKOO_SIMD_NEON)
        dot_q3_vq256_row_m_neon<MB>(rp, X, C, nb, qt.vq256, out);
#else
        dot_q3_vq256_row_m_scalar<MB>(rp, X, C, nb, qt.vq256, out);
#endif
    }
}

template <int MB>
inline void dispatch_dot_q4_q8_row_m(const uint8_t *rp, const ActQ8Block64 *Xq, int nb, const QuantTables &qt, float *out) {
#if defined(CUCKOO_X86_AVX512_VNNI)
    dot_q4_lut16_row_q8_m_avx512<MB>(rp, Xq, nb, qt, out);
#elif defined(CUCKOO_SIMD_AVX2)
    dot_q4_lut16_row_q8_m_avx2<MB>(rp, Xq, nb, qt, out);
#elif defined(CUCKOO_SIMD_NEON)
    dot_q4_lut16_row_q8_m_neon<MB>(rp, Xq, nb, qt.lut16_i8, out);
#else
    (void)rp; (void)Xq; (void)nb; (void)qt; (void)out;
#endif
}

inline void dispatch_dot_q4_q8_4rows_m1(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8Block64 *Xq, int nb, const QuantTables &qt, float out[4]
) {
#if defined(CUCKOO_X86_AVX512_VNNI)
    dot_q4_lut16_4rows_q8_m1_avx512(rp0, rp1, rp2, rp3, Xq, nb, qt, out);
#elif defined(CUCKOO_SIMD_AVX2)
    dot_q4_lut16_4rows_q8_m1_avx2(rp0, rp1, rp2, rp3, Xq, nb, qt, out);
#elif defined(CUCKOO_SIMD_NEON)
    dot_q4_lut16_4rows_q8_m1_neon(rp0, rp1, rp2, rp3, Xq, nb, qt.lut16_i8, out);
#else
    (void)rp0; (void)rp1; (void)rp2; (void)rp3; (void)Xq; (void)nb; (void)qt; (void)out;
#endif
}

// 4-row x MB (`1 <= mb <= 32`) Q4_LUT16_G64: unpacks each weight block ONCE from DRAM across all `mb` tokens!
inline void dispatch_dot_q4_q8_4rows_many(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8Block64 *X_q8, int mb, int nb, const QuantTables &qt, float (*out_m4)[4]
) {
#if defined(CUCKOO_X86_AVX512_VNNI)
    dot_q4_lut16_4rows_q8_many_avx512(rp0, rp1, rp2, rp3, X_q8, mb, nb, qt, out_m4);
#elif defined(CUCKOO_SIMD_AVX2)
    dot_q4_lut16_2rows_q8_many_avx2(rp0, rp1, X_q8, mb, nb, qt, out_m4, 0);
    dot_q4_lut16_2rows_q8_many_avx2(rp2, rp3, X_q8, mb, nb, qt, out_m4, 2);
#elif defined(CUCKOO_SIMD_NEON)
    int8x16_t tbl = vld1q_s8(qt.lut16_i8);
    uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    if (mb >= 2 && mb <= 5) {
        // Zero-spill register-resident 4x{2,3,4,5} fast path for adaptive MTP decode (uses <= 32 NEON vector registers)!
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f), acc4 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 34;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
            if (b + 2 < nb) {
                prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68);
                prefetch_l1(bp2 + 68); prefetch_l1(bp3 + 68);
            }
            uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
            std::memcpy(&s0_u16, bp0 + 32, 2); std::memcpy(&s1_u16, bp1 + 32, 2);
            std::memcpy(&s2_u16, bp2 + 32, 2); std::memcpy(&s3_u16, bp3 + 32, 2);
            float wsc_arr[4] = { fp16_to_f32(s0_u16), fp16_to_f32(s1_u16), fp16_to_f32(s2_u16), fp16_to_f32(s3_u16) };
            float32x4_t wsc4 = vld1q_f32(wsc_arr);

            uint8x16_t r00 = vld1q_u8(bp0 + 0), r01 = vld1q_u8(bp0 + 16);
            int8x16_t we00 = vqtbl1q_s8(tbl, vandq_u8(r00, mask0f)), wo00 = vqtbl1q_s8(tbl, vshrq_n_u8(r00, 4));
            int8x16_t we01 = vqtbl1q_s8(tbl, vandq_u8(r01, mask0f)), wo01 = vqtbl1q_s8(tbl, vshrq_n_u8(r01, 4));
            uint8x16_t r10 = vld1q_u8(bp1 + 0), r11 = vld1q_u8(bp1 + 16);
            int8x16_t we10 = vqtbl1q_s8(tbl, vandq_u8(r10, mask0f)), wo10 = vqtbl1q_s8(tbl, vshrq_n_u8(r10, 4));
            int8x16_t we11 = vqtbl1q_s8(tbl, vandq_u8(r11, mask0f)), wo11 = vqtbl1q_s8(tbl, vshrq_n_u8(r11, 4));
            uint8x16_t r20 = vld1q_u8(bp2 + 0), r21 = vld1q_u8(bp2 + 16);
            int8x16_t we20 = vqtbl1q_s8(tbl, vandq_u8(r20, mask0f)), wo20 = vqtbl1q_s8(tbl, vshrq_n_u8(r20, 4));
            int8x16_t we21 = vqtbl1q_s8(tbl, vandq_u8(r21, mask0f)), wo21 = vqtbl1q_s8(tbl, vshrq_n_u8(r21, 4));
            uint8x16_t r30 = vld1q_u8(bp3 + 0), r31 = vld1q_u8(bp3 + 16);
            int8x16_t we30 = vqtbl1q_s8(tbl, vandq_u8(r30, mask0f)), wo30 = vqtbl1q_s8(tbl, vshrq_n_u8(r30, 4));
            int8x16_t we31 = vqtbl1q_s8(tbl, vandq_u8(r31, mask0f)), wo31 = vqtbl1q_s8(tbl, vshrq_n_u8(r31, 4));

            auto step_m = [&](int m, float32x4_t &acc_m) {
                const ActQ8Block64 &xb = X_q8[size_t(m) * nb + b];
                int8x16_t xe0 = vld1q_s8(xb.even +  0), xo0 = vld1q_s8(xb.odd +  0);
                int8x16_t xe1 = vld1q_s8(xb.even + 16), xo1 = vld1q_s8(xb.odd + 16);
                int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0), t2 = vdupq_n_s32(0), t3 = vdupq_n_s32(0);
                t0 = neon_dot_s8(t0, we00, xe0); t1 = neon_dot_s8(t1, we10, xe0);
                t2 = neon_dot_s8(t2, we20, xe0); t3 = neon_dot_s8(t3, we30, xe0);
                t0 = neon_dot_s8(t0, wo00, xo0); t1 = neon_dot_s8(t1, wo10, xo0);
                t2 = neon_dot_s8(t2, wo20, xo0); t3 = neon_dot_s8(t3, wo30, xo0);
                t0 = neon_dot_s8(t0, we01, xe1); t1 = neon_dot_s8(t1, we11, xe1);
                t2 = neon_dot_s8(t2, we21, xe1); t3 = neon_dot_s8(t3, we31, xe1);
                t0 = neon_dot_s8(t0, wo01, xo1); t1 = neon_dot_s8(t1, wo11, xo1);
                t2 = neon_dot_s8(t2, wo21, xo1); t3 = neon_dot_s8(t3, wo31, xo1);
                int32x4_t sums4 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
                acc_m = vfmaq_f32(acc_m, vcvtq_f32_s32(sums4), vmulq_n_f32(wsc4, xb.scale));
            };
            step_m(0, acc0);
            step_m(1, acc1);
            if (mb >= 3) step_m(2, acc2);
            if (mb >= 4) step_m(3, acc3);
            if (mb >= 5) step_m(4, acc4);
        }
        vst1q_f32(out_m4[0], acc0);
        vst1q_f32(out_m4[1], acc1);
        if (mb >= 3) vst1q_f32(out_m4[2], acc2);
        if (mb >= 4) vst1q_f32(out_m4[3], acc3);
        if (mb >= 5) vst1q_f32(out_m4[4], acc4);
        return;
    }
    for (int m = 0; m < mb; ++m) vst1q_f32(out_m4[m], vdupq_n_f32(0.0f));
    for (int b = 0; b < nb; ++b) {
        const size_t boff = size_t(b) * 34;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 68); prefetch_l1(bp1 + 68);
            prefetch_l1(bp2 + 68); prefetch_l1(bp3 + 68);
        }
        uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
        std::memcpy(&s0_u16, bp0 + 32, 2); std::memcpy(&s1_u16, bp1 + 32, 2);
        std::memcpy(&s2_u16, bp2 + 32, 2); std::memcpy(&s3_u16, bp3 + 32, 2);
        float wsc_arr[4] = { fp16_to_f32(s0_u16), fp16_to_f32(s1_u16), fp16_to_f32(s2_u16), fp16_to_f32(s3_u16) };
        float32x4_t wsc4 = vld1q_f32(wsc_arr);

        uint8x16_t r00 = vld1q_u8(bp0 + 0), r01 = vld1q_u8(bp0 + 16);
        int8x16_t we00 = vqtbl1q_s8(tbl, vandq_u8(r00, mask0f)), wo00 = vqtbl1q_s8(tbl, vshrq_n_u8(r00, 4));
        int8x16_t we01 = vqtbl1q_s8(tbl, vandq_u8(r01, mask0f)), wo01 = vqtbl1q_s8(tbl, vshrq_n_u8(r01, 4));
        uint8x16_t r10 = vld1q_u8(bp1 + 0), r11 = vld1q_u8(bp1 + 16);
        int8x16_t we10 = vqtbl1q_s8(tbl, vandq_u8(r10, mask0f)), wo10 = vqtbl1q_s8(tbl, vshrq_n_u8(r10, 4));
        int8x16_t we11 = vqtbl1q_s8(tbl, vandq_u8(r11, mask0f)), wo11 = vqtbl1q_s8(tbl, vshrq_n_u8(r11, 4));
        uint8x16_t r20 = vld1q_u8(bp2 + 0), r21 = vld1q_u8(bp2 + 16);
        int8x16_t we20 = vqtbl1q_s8(tbl, vandq_u8(r20, mask0f)), wo20 = vqtbl1q_s8(tbl, vshrq_n_u8(r20, 4));
        int8x16_t we21 = vqtbl1q_s8(tbl, vandq_u8(r21, mask0f)), wo21 = vqtbl1q_s8(tbl, vshrq_n_u8(r21, 4));
        uint8x16_t r30 = vld1q_u8(bp3 + 0), r31 = vld1q_u8(bp3 + 16);
        int8x16_t we30 = vqtbl1q_s8(tbl, vandq_u8(r30, mask0f)), wo30 = vqtbl1q_s8(tbl, vshrq_n_u8(r30, 4));
        int8x16_t we31 = vqtbl1q_s8(tbl, vandq_u8(r31, mask0f)), wo31 = vqtbl1q_s8(tbl, vshrq_n_u8(r31, 4));

        for (int m = 0; m < mb; ++m) {
            const ActQ8Block64 &xb = X_q8[size_t(m) * nb + b];
            int8x16_t xe0 = vld1q_s8(xb.even +  0), xo0 = vld1q_s8(xb.odd +  0);
            int8x16_t xe1 = vld1q_s8(xb.even + 16), xo1 = vld1q_s8(xb.odd + 16);
            int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0), t2 = vdupq_n_s32(0), t3 = vdupq_n_s32(0);
            t0 = neon_dot_s8(t0, we00, xe0); t1 = neon_dot_s8(t1, we10, xe0);
            t2 = neon_dot_s8(t2, we20, xe0); t3 = neon_dot_s8(t3, we30, xe0);
            t0 = neon_dot_s8(t0, wo00, xo0); t1 = neon_dot_s8(t1, wo10, xo0);
            t2 = neon_dot_s8(t2, wo20, xo0); t3 = neon_dot_s8(t3, wo30, xo0);
            t0 = neon_dot_s8(t0, we01, xe1); t1 = neon_dot_s8(t1, we11, xe1);
            t2 = neon_dot_s8(t2, we21, xe1); t3 = neon_dot_s8(t3, we31, xe1);
            t0 = neon_dot_s8(t0, wo01, xo1); t1 = neon_dot_s8(t1, wo11, xo1);
            t2 = neon_dot_s8(t2, wo21, xo1); t3 = neon_dot_s8(t3, wo31, xo1);
            int32x4_t sums4 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
            vst1q_f32(out_m4[m], vfmaq_f32(vld1q_f32(out_m4[m]), vcvtq_f32_s32(sums4), vmulq_n_f32(wsc4, xb.scale)));
        }
    }
#else
    (void)rp0; (void)rp1; (void)rp2; (void)rp3; (void)X_q8; (void)mb; (void)nb; (void)qt; (void)out_m4;
#endif
}

template <int MB>
inline void dispatch_dot_q4_q8_4rows_m(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8Block64 *Xq, int nb, const QuantTables &qt, float out_m4[4][4]
) {
#if defined(CUCKOO_X86_AVX512_VNNI)
    dot_q4_lut16_4rows_q8_m_avx512<MB>(rp0, rp1, rp2, rp3, Xq, nb, qt, out_m4);
#elif defined(CUCKOO_SIMD_AVX2)
    float r0[MB], r1[MB], r2[MB], r3[MB];
    dot_q4_lut16_2rows_q8_m_avx2<MB>(rp0, rp1, Xq, nb, qt, r0, r1);
    dot_q4_lut16_2rows_q8_m_avx2<MB>(rp2, rp3, Xq, nb, qt, r2, r3);
    for (int k = 0; k < MB; ++k) {
        out_m4[k][0] = r0[k]; out_m4[k][1] = r1[k];
        out_m4[k][2] = r2[k]; out_m4[k][3] = r3[k];
    }
#elif defined(CUCKOO_SIMD_NEON)
    dispatch_dot_q4_q8_4rows_many(rp0, rp1, rp2, rp3, Xq, MB, nb, qt, out_m4);
#else
    (void)rp0; (void)rp1; (void)rp2; (void)rp3; (void)Xq; (void)nb; (void)qt; (void)out_m4;
#endif
}

template <int MB>
inline void dispatch_dot_q4_q8_2rows_m(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8Block64 *Xq, int nb, const QuantTables &qt, float out0[MB], float out1[MB]
) {
#if defined(CUCKOO_X86_AVX512_VNNI)
    dot_q4_lut16_2rows_q8_m_avx512<MB>(rp0, rp1, Xq, nb, qt, out0, out1);
#elif defined(CUCKOO_SIMD_AVX2)
    dot_q4_lut16_2rows_q8_m_avx2<MB>(rp0, rp1, Xq, nb, qt, out0, out1);
#elif defined(CUCKOO_SIMD_NEON)
    dot_q4_lut16_2rows_q8_m_neon<MB>(rp0, rp1, Xq, nb, qt.lut16_i8, out0, out1);
#else
    (void)rp0; (void)rp1; (void)Xq; (void)nb; (void)qt; (void)out0; (void)out1;
#endif
}

template <int MB>
inline void dispatch_dot_q8_0_row_m(const uint8_t *rp, const ActQ8LinBlock64 *Xq, int nb, float *out) {
#if defined(CUCKOO_X86_AVX512_VNNI)
    dot_q8_0_row_q8_m_avx512<MB>(rp, Xq, nb, out);
#elif defined(CUCKOO_SIMD_AVX2)
    dot_q8_0_row_q8_m_avx2<MB>(rp, Xq, nb, out);
#elif defined(CUCKOO_SIMD_NEON)
    dot_q8_0_row_q8_m_neon<MB>(rp, Xq, nb, out);
#else
    (void)rp; (void)Xq; (void)nb; (void)out;
#endif
}

inline void dispatch_dot_q8_0_4rows_m1(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8LinBlock64 *Xq, int nb, float out[4]
) {
#if defined(CUCKOO_X86_AVX512_VNNI)
    dot_q8_0_4rows_q8_m1_avx512(rp0, rp1, rp2, rp3, Xq, nb, out);
#elif defined(CUCKOO_SIMD_AVX2)
    dot_q8_0_4rows_q8_m1_avx2(rp0, rp1, rp2, rp3, Xq, nb, out);
#elif defined(CUCKOO_SIMD_NEON)
    dot_q8_0_4rows_q8_m1_neon(rp0, rp1, rp2, rp3, Xq, nb, out);
#else
    (void)rp0; (void)rp1; (void)rp2; (void)rp3; (void)Xq; (void)nb; (void)out;
#endif
}

// 4-row x MB (`1 <= mb <= 32`) Q8_0_G64: loads each weight block ONCE from DRAM across all `mb` tokens!
inline void dispatch_dot_q8_0_4rows_many(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8LinBlock64 *X_q8, int mb, int nb, float (*out_m4)[4]
) {
#if defined(CUCKOO_X86_AVX512_VNNI)
    dot_q8_0_4rows_q8_many_avx512(rp0, rp1, rp2, rp3, X_q8, mb, nb, out_m4);
#elif defined(CUCKOO_SIMD_AVX2)
    dot_q8_0_2rows_q8_many_avx2(rp0, rp1, X_q8, mb, nb, out_m4, 0);
    dot_q8_0_2rows_q8_many_avx2(rp2, rp3, X_q8, mb, nb, out_m4, 2);
#elif defined(CUCKOO_SIMD_NEON)
    if (mb >= 2 && mb <= 5) {
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f), acc4 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; ++b) {
            const size_t boff = size_t(b) * 66;
            const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
            if (b + 2 < nb) {
                prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132);
                prefetch_l1(bp2 + 132); prefetch_l1(bp3 + 132);
            }
            uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
            std::memcpy(&s0_u16, bp0 + 64, 2); std::memcpy(&s1_u16, bp1 + 64, 2);
            std::memcpy(&s2_u16, bp2 + 64, 2); std::memcpy(&s3_u16, bp3 + 64, 2);
            float wsc_arr[4] = { fp16_to_f32(s0_u16), fp16_to_f32(s1_u16), fp16_to_f32(s2_u16), fp16_to_f32(s3_u16) };
            float32x4_t wsc4 = vld1q_f32(wsc_arr);
            const int8_t *p0 = reinterpret_cast<const int8_t *>(bp0), *p1 = reinterpret_cast<const int8_t *>(bp1);
            const int8_t *p2 = reinterpret_cast<const int8_t *>(bp2), *p3 = reinterpret_cast<const int8_t *>(bp3);
            int8x16_t w00 = vld1q_s8(p0 +  0), w01 = vld1q_s8(p0 + 16), w02 = vld1q_s8(p0 + 32), w03 = vld1q_s8(p0 + 48);
            int8x16_t w10 = vld1q_s8(p1 +  0), w11 = vld1q_s8(p1 + 16), w12 = vld1q_s8(p1 + 32), w13 = vld1q_s8(p1 + 48);
            int8x16_t w20 = vld1q_s8(p2 +  0), w21 = vld1q_s8(p2 + 16), w22 = vld1q_s8(p2 + 32), w23 = vld1q_s8(p2 + 48);
            int8x16_t w30 = vld1q_s8(p3 +  0), w31 = vld1q_s8(p3 + 16), w32 = vld1q_s8(p3 + 32), w33 = vld1q_s8(p3 + 48);

            auto step_m = [&](int m, float32x4_t &acc_m) {
                const ActQ8LinBlock64 &xb = X_q8[size_t(m) * nb + b];
                int8x16_t x0 = vld1q_s8(xb.q +  0), x1 = vld1q_s8(xb.q + 16);
                int8x16_t x2 = vld1q_s8(xb.q + 32), x3 = vld1q_s8(xb.q + 48);
                int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0), t2 = vdupq_n_s32(0), t3 = vdupq_n_s32(0);
                t0 = neon_dot_s8(t0, w00, x0); t1 = neon_dot_s8(t1, w10, x0); t2 = neon_dot_s8(t2, w20, x0); t3 = neon_dot_s8(t3, w30, x0);
                t0 = neon_dot_s8(t0, w01, x1); t1 = neon_dot_s8(t1, w11, x1); t2 = neon_dot_s8(t2, w21, x1); t3 = neon_dot_s8(t3, w31, x1);
                t0 = neon_dot_s8(t0, w02, x2); t1 = neon_dot_s8(t1, w12, x2); t2 = neon_dot_s8(t2, w22, x2); t3 = neon_dot_s8(t3, w32, x2);
                t0 = neon_dot_s8(t0, w03, x3); t1 = neon_dot_s8(t1, w13, x3); t2 = neon_dot_s8(t2, w23, x3); t3 = neon_dot_s8(t3, w33, x3);
                int32x4_t sums4 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
                acc_m = vfmaq_f32(acc_m, vcvtq_f32_s32(sums4), vmulq_n_f32(wsc4, xb.scale));
            };
            step_m(0, acc0);
            step_m(1, acc1);
            if (mb >= 3) step_m(2, acc2);
            if (mb >= 4) step_m(3, acc3);
            if (mb >= 5) step_m(4, acc4);
        }
        vst1q_f32(out_m4[0], acc0);
        vst1q_f32(out_m4[1], acc1);
        if (mb >= 3) vst1q_f32(out_m4[2], acc2);
        if (mb >= 4) vst1q_f32(out_m4[3], acc3);
        if (mb >= 5) vst1q_f32(out_m4[4], acc4);
        return;
    }
    for (int m = 0; m < mb; ++m) vst1q_f32(out_m4[m], vdupq_n_f32(0.0f));
    for (int b = 0; b < nb; ++b) {
        const size_t boff = size_t(b) * 66;
        const uint8_t *bp0 = rp0 + boff, *bp1 = rp1 + boff, *bp2 = rp2 + boff, *bp3 = rp3 + boff;
        if (b + 2 < nb) {
            prefetch_l1(bp0 + 132); prefetch_l1(bp1 + 132);
            prefetch_l1(bp2 + 132); prefetch_l1(bp3 + 132);
        }
        uint16_t s0_u16, s1_u16, s2_u16, s3_u16;
        std::memcpy(&s0_u16, bp0 + 64, 2); std::memcpy(&s1_u16, bp1 + 64, 2);
        std::memcpy(&s2_u16, bp2 + 64, 2); std::memcpy(&s3_u16, bp3 + 64, 2);
        float wsc_arr[4] = { fp16_to_f32(s0_u16), fp16_to_f32(s1_u16), fp16_to_f32(s2_u16), fp16_to_f32(s3_u16) };
        float32x4_t wsc4 = vld1q_f32(wsc_arr);
        const int8_t *p0 = reinterpret_cast<const int8_t *>(bp0), *p1 = reinterpret_cast<const int8_t *>(bp1);
        const int8_t *p2 = reinterpret_cast<const int8_t *>(bp2), *p3 = reinterpret_cast<const int8_t *>(bp3);
        int8x16_t w00 = vld1q_s8(p0 +  0), w01 = vld1q_s8(p0 + 16), w02 = vld1q_s8(p0 + 32), w03 = vld1q_s8(p0 + 48);
        int8x16_t w10 = vld1q_s8(p1 +  0), w11 = vld1q_s8(p1 + 16), w12 = vld1q_s8(p1 + 32), w13 = vld1q_s8(p1 + 48);
        int8x16_t w20 = vld1q_s8(p2 +  0), w21 = vld1q_s8(p2 + 16), w22 = vld1q_s8(p2 + 32), w23 = vld1q_s8(p2 + 48);
        int8x16_t w30 = vld1q_s8(p3 +  0), w31 = vld1q_s8(p3 + 16), w32 = vld1q_s8(p3 + 32), w33 = vld1q_s8(p3 + 48);
        for (int m = 0; m < mb; ++m) {
            const ActQ8LinBlock64 &xb = X_q8[size_t(m) * nb + b];
            int8x16_t x0 = vld1q_s8(xb.q +  0), x1 = vld1q_s8(xb.q + 16);
            int8x16_t x2 = vld1q_s8(xb.q + 32), x3 = vld1q_s8(xb.q + 48);
            int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0), t2 = vdupq_n_s32(0), t3 = vdupq_n_s32(0);
            t0 = neon_dot_s8(t0, w00, x0); t1 = neon_dot_s8(t1, w10, x0); t2 = neon_dot_s8(t2, w20, x0); t3 = neon_dot_s8(t3, w30, x0);
            t0 = neon_dot_s8(t0, w01, x1); t1 = neon_dot_s8(t1, w11, x1); t2 = neon_dot_s8(t2, w21, x1); t3 = neon_dot_s8(t3, w31, x1);
            t0 = neon_dot_s8(t0, w02, x2); t1 = neon_dot_s8(t1, w12, x2); t2 = neon_dot_s8(t2, w22, x2); t3 = neon_dot_s8(t3, w32, x2);
            t0 = neon_dot_s8(t0, w03, x3); t1 = neon_dot_s8(t1, w13, x3); t2 = neon_dot_s8(t2, w23, x3); t3 = neon_dot_s8(t3, w33, x3);
            int32x4_t sums4 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
            vst1q_f32(out_m4[m], vfmaq_f32(vld1q_f32(out_m4[m]), vcvtq_f32_s32(sums4), vmulq_n_f32(wsc4, xb.scale)));
        }
    }
#else
    (void)rp0; (void)rp1; (void)rp2; (void)rp3; (void)X_q8; (void)mb; (void)nb; (void)out_m4;
#endif
}

template <int MB>
inline void dispatch_dot_q8_0_4rows_m(
    const uint8_t *rp0, const uint8_t *rp1, const uint8_t *rp2, const uint8_t *rp3,
    const ActQ8LinBlock64 *Xq, int nb, float out_m4[4][4]
) {
#if defined(CUCKOO_X86_AVX512_VNNI)
    dot_q8_0_4rows_q8_m_avx512<MB>(rp0, rp1, rp2, rp3, Xq, nb, out_m4);
#elif defined(CUCKOO_SIMD_AVX2)
    float r0[MB], r1[MB], r2[MB], r3[MB];
    dot_q8_0_2rows_q8_m_avx2<MB>(rp0, rp1, Xq, nb, r0, r1);
    dot_q8_0_2rows_q8_m_avx2<MB>(rp2, rp3, Xq, nb, r2, r3);
    for (int k = 0; k < MB; ++k) {
        out_m4[k][0] = r0[k]; out_m4[k][1] = r1[k];
        out_m4[k][2] = r2[k]; out_m4[k][3] = r3[k];
    }
#elif defined(CUCKOO_SIMD_NEON)
    dispatch_dot_q8_0_4rows_many(rp0, rp1, rp2, rp3, Xq, MB, nb, out_m4);
#else
    (void)rp0; (void)rp1; (void)rp2; (void)rp3; (void)Xq; (void)nb; (void)out_m4;
#endif
}

template <int MB>
inline void dispatch_dot_q8_0_2rows_m(
    const uint8_t *rp0, const uint8_t *rp1,
    const ActQ8LinBlock64 *Xq, int nb, float out0[MB], float out1[MB]
) {
#if defined(CUCKOO_SIMD_AVX2)
    dot_q8_0_2rows_q8_m_avx2<MB>(rp0, rp1, Xq, nb, out0, out1);
#elif defined(CUCKOO_SIMD_NEON)
    dot_q8_0_2rows_q8_m_neon<MB>(rp0, rp1, Xq, nb, out0, out1);
#else
    (void)rp0; (void)rp1; (void)Xq; (void)nb; (void)out0; (void)out1;
#endif
}

template <int MB>
inline void dispatch_saxpy_col_m(TensorDType dt, const uint8_t *cp, const float *xv, float *Y, int R, int b0, int b1, const QuantTables &qt) {
    if (dt == TensorDType::Q4_LUT16_G64) {
#if defined(CUCKOO_SIMD_AVX2)
        saxpy_q4_lut16_col_fast_m_avx2<MB>(cp, xv, Y, R, b0, b1, qt.lut16_i8);
#elif defined(CUCKOO_SIMD_NEON)
        saxpy_q4_lut16_col_fast_m_neon<MB>(cp, xv, Y, R, b0, b1, qt.lut16_i8);
#else
        saxpy_q4_lut16_col_m_scalar<MB>(cp, xv, Y, R, b0, b1, qt.lut16);
#endif
    } else {
#if defined(CUCKOO_SIMD_AVX2)
        saxpy_q3_vq256_col_m_avx2<MB>(cp, xv, Y, R, b0, b1, qt.vq256);
#elif defined(CUCKOO_SIMD_NEON)
        saxpy_q3_vq256_col_m_neon<MB>(cp, xv, Y, R, b0, b1, qt.vq256);
#else
        saxpy_q3_vq256_col_m_scalar<MB>(cp, xv, Y, R, b0, b1, qt.vq256);
#endif
    }
}

// ---- Unified multi-threaded matvec / batched-matvec (supports M=1 decode AND M=2..8 MTP verify!) ----
// Computes Y[m, r] = sum_c W[r, c] * X[m, c]  (or adds into Y if `accumulate=true`).
#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
// Q8-exact Apple AMX-accelerated GEMM for M >= 16:
// L2-resident R_SUB=128 tiling inside ThreadPool with BLAS_THREADING_SINGLE_THREADED (zero GCD thread contention!)
// and NEON vqtbl1q_s8 / vzip vector unpack so cblas_sgemm matches M=1 SDOT to < 1e-5f at 2x-3x higher prefill throughput!
inline void unpack_act_q8_eo_f32(
    const ActQ8Block64 *Xq,
    int M,
    int C,
    float *xp,
    ThreadPool &pool
) {
    const int nb = C / 64;
    pool.parallel_for(M, [&](int m0, int m1, int) {
        for (int m = m0; m < m1; ++m) {
            float *xm = xp + size_t(m) * size_t(C);
            const ActQ8Block64 *xqm = Xq + size_t(m) * size_t(nb);
            for (int b = 0; b < nb; ++b) {
                const float sc = xqm[b].scale * 127.0f;
                float *dst = xm + size_t(b) * 64;
#if defined(CUCKOO_SIMD_NEON)
                float32x4_t vsc = vdupq_n_f32(sc);
                int8x16_t ev0 = vld1q_s8(xqm[b].even +  0), od0 = vld1q_s8(xqm[b].odd +  0);
                int8x16_t ev1 = vld1q_s8(xqm[b].even + 16), od1 = vld1q_s8(xqm[b].odd + 16);
                int8x16_t z[4] = {
                    vzip1q_s8(ev0, od0), vzip2q_s8(ev0, od0),
                    vzip1q_s8(ev1, od1), vzip2q_s8(ev1, od1)
                };
                for (int q = 0; q < 4; ++q) {
                    int16x8_t lo16 = vmovl_s8(vget_low_s8(z[q]));
                    int16x8_t hi16 = vmovl_s8(vget_high_s8(z[q]));
                    float *dq = dst + q * 16;
                    vst1q_f32(dq +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vsc));
                    vst1q_f32(dq +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vsc));
                    vst1q_f32(dq +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vsc));
                    vst1q_f32(dq + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vsc));
                }
#else
                for (int k = 0; k < 32; ++k) {
                    dst[2 * k]     = float(xqm[b].even[k]) * sc;
                    dst[2 * k + 1] = float(xqm[b].odd[k])  * sc;
                }
#endif
            }
        }
    });
}

inline void gemm_q4_accelerate_q8exact(
    const TensorView &W,
    const ActQ8Block64 *Xq,
    float *Y,
    int M,
    const QuantTables &qt,
    ThreadPool &pool,
    bool accumulate,
    const float *xp_pre = nullptr
) {
    const int R = W.rows;
    const int C = W.cols;
    const int nb = C / 64;
    const size_t row_bytes = size_t(nb) * 34;
    const float *xp = xp_pre;
    thread_local std::vector<float> x_f32;
    if (!xp) {
        if (x_f32.size() < size_t(M) * size_t(C)) x_f32.resize(size_t(M) * size_t(C));
        unpack_act_q8_eo_f32(Xq, M, C, x_f32.data(), pool);
        xp = x_f32.data();
    }
    constexpr int R_SUB = 128; // 512B output stride (4x 128B Apple cache lines), ~1.3-4.7 MiB L2-resident tile
    const int n_tiles = (R + R_SUB - 1) / R_SUB;
    constexpr float INV_127 = 1.0f / 127.0f;
    pool.parallel_for(n_tiles, [&](int t0, int t1, int) {
        set_blas_threading_tls(false);
        thread_local std::vector<float> w_sub;
        const size_t need = size_t(R_SUB) * size_t(C);
        if (w_sub.size() < need) w_sub.resize(need);
        float *wt = w_sub.data();
#if defined(CUCKOO_SIMD_NEON)
        int8x16_t tbl = vld1q_s8(qt.lut16_i8);
        uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
#endif
        for (int t = t0; t < t1; ++t) {
            const int rb = t * R_SUB;
            const int rn = std::min(R_SUB, R - rb);
            for (int ri = 0; ri < rn; ++ri) {
                const uint8_t *rp = W.ptr + size_t(rb + ri) * row_bytes;
                float *dr = wt + size_t(ri) * size_t(C);
                for (int b = 0; b < nb; ++b) {
                    const uint8_t *bp = rp + size_t(b) * 34;
                    uint16_t s16;
                    std::memcpy(&s16, bp + 32, 2);
                    const float sc = fp16_to_f32(s16) * INV_127;
                    float *ob = dr + size_t(b) * 64;
#if defined(CUCKOO_SIMD_NEON)
                    float32x4_t vsc = vdupq_n_f32(sc);
                    uint8x16_t raw0 = vld1q_u8(bp +  0);
                    uint8x16_t raw1 = vld1q_u8(bp + 16);
                    int8x16_t we0 = vqtbl1q_s8(tbl, vandq_u8(raw0, mask0f));
                    int8x16_t wo0 = vqtbl1q_s8(tbl, vshrq_n_u8(raw0, 4));
                    int8x16_t we1 = vqtbl1q_s8(tbl, vandq_u8(raw1, mask0f));
                    int8x16_t wo1 = vqtbl1q_s8(tbl, vshrq_n_u8(raw1, 4));
                    int8x16_t w16[4] = {
                        vzip1q_s8(we0, wo0), vzip2q_s8(we0, wo0),
                        vzip1q_s8(we1, wo1), vzip2q_s8(we1, wo1)
                    };
                    for (int q = 0; q < 4; ++q) {
                        int16x8_t lo16 = vmovl_s8(vget_low_s8(w16[q]));
                        int16x8_t hi16 = vmovl_s8(vget_high_s8(w16[q]));
                        float *oq = ob + q * 16;
                        vst1q_f32(oq +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vsc));
                        vst1q_f32(oq +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vsc));
                        vst1q_f32(oq +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vsc));
                        vst1q_f32(oq + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vsc));
                    }
#else
                    alignas(64) float lsc[16];
                    for (int j = 0; j < 16; ++j) lsc[j] = float(qt.lut16_i8[j]) * sc;
                    for (int k = 0; k < 32; ++k) {
                        uint8_t byte = bp[k];
                        ob[2 * k]     = lsc[byte & 0x0Fu];
                        ob[2 * k + 1] = lsc[byte >> 4];
                    }
#endif
                }
            }
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasTrans,
                M, rn, C,
                1.0f, xp, C, wt, C,
                accumulate ? 1.0f : 0.0f, Y + rb, R
            );
        }
    });
}

inline void gemm_q8_accelerate_q8exact(
    const TensorView &W,
    const ActQ8LinBlock64 *Xq,
    float *Y,
    int M,
    ThreadPool &pool,
    bool accumulate
) {
    const int R = W.rows;
    const int C = W.cols;
    const int nb = C / 64;
    const size_t row_bytes = size_t(nb) * 66;
    thread_local std::vector<float> x_f32;
    if (x_f32.size() < size_t(M) * size_t(C)) x_f32.resize(size_t(M) * size_t(C));
    float *xp = x_f32.data();
    pool.parallel_for(M, [&](int m0, int m1, int) {
        for (int m = m0; m < m1; ++m) {
            float *xm = xp + size_t(m) * size_t(C);
            const ActQ8LinBlock64 *xqm = Xq + size_t(m) * size_t(nb);
            for (int b = 0; b < nb; ++b) {
                const float sc = xqm[b].scale;
                float *dst = xm + size_t(b) * 64;
#if defined(CUCKOO_SIMD_NEON)
                float32x4_t vsc = vdupq_n_f32(sc);
                for (int q = 0; q < 64; q += 16) {
                    int8x16_t v16 = vld1q_s8(xqm[b].q + q);
                    int16x8_t lo16 = vmovl_s8(vget_low_s8(v16));
                    int16x8_t hi16 = vmovl_s8(vget_high_s8(v16));
                    vst1q_f32(dst + q +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vsc));
                    vst1q_f32(dst + q +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vsc));
                    vst1q_f32(dst + q +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vsc));
                    vst1q_f32(dst + q + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vsc));
                }
#else
                for (int i = 0; i < 64; ++i) dst[i] = float(xqm[b].q[i]) * sc;
#endif
            }
        }
    });
    constexpr int R_SUB = 128;
    const int n_tiles = (R + R_SUB - 1) / R_SUB;
    pool.parallel_for(n_tiles, [&](int t0, int t1, int) {
        set_blas_threading_tls(false);
        thread_local std::vector<float> w_sub;
        const size_t need = size_t(R_SUB) * size_t(C);
        if (w_sub.size() < need) w_sub.resize(need);
        float *wt = w_sub.data();
        for (int t = t0; t < t1; ++t) {
            const int rb = t * R_SUB;
            const int rn = std::min(R_SUB, R - rb);
            for (int ri = 0; ri < rn; ++ri) {
                const uint8_t *rp = W.ptr + size_t(rb + ri) * row_bytes;
                float *dr = wt + size_t(ri) * size_t(C);
                for (int b = 0; b < nb; ++b) {
                    const uint8_t *bp = rp + size_t(b) * 66;
                    const int8_t *wq = reinterpret_cast<const int8_t *>(bp);
                    uint16_t s16;
                    std::memcpy(&s16, bp + 64, 2);
                    const float sc = fp16_to_f32(s16);
                    float *ob = dr + size_t(b) * 64;
#if defined(CUCKOO_SIMD_NEON)
                    float32x4_t vsc = vdupq_n_f32(sc);
                    for (int q = 0; q < 64; q += 16) {
                        int8x16_t v16 = vld1q_s8(wq + q);
                        int16x8_t lo16 = vmovl_s8(vget_low_s8(v16));
                        int16x8_t hi16 = vmovl_s8(vget_high_s8(v16));
                        vst1q_f32(ob + q +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vsc));
                        vst1q_f32(ob + q +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vsc));
                        vst1q_f32(ob + q +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vsc));
                        vst1q_f32(ob + q + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vsc));
                    }
#else
                    for (int i = 0; i < 64; ++i) ob[i] = float(wq[i]) * sc;
#endif
                }
            }
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasTrans,
                M, rn, C,
                1.0f, xp, C, wt, C,
                accumulate ? 1.0f : 0.0f, Y + rb, R
            );
        }
    });
}
#endif

// Orthogonal normalized 64-point Fast Walsh-Hadamard Transform (`H_64 / 8`):
// Used on `9216`-dim SwiGLU activations before `w_down` when `arch.w_down_fwht64 == true`.
inline void fwht64_inplace(float *x) {
#if defined(CUCKOO_SIMD_AVX2)
    for (int i = 0; i < 64; i += 2) {
        float a = x[i], b = x[i + 1];
        x[i] = a + b; x[i + 1] = a - b;
    }
    for (int i = 0; i < 64; i += 4) {
        float a0 = x[i], a1 = x[i + 1], b0 = x[i + 2], b1 = x[i + 3];
        x[i] = a0 + b0; x[i + 1] = a1 + b1;
        x[i + 2] = a0 - b0; x[i + 3] = a1 - b1;
    }
    for (int i = 0; i < 64; i += 8) {
        __m128 a = _mm_loadu_ps(x + i), b = _mm_loadu_ps(x + i + 4);
        _mm_storeu_ps(x + i, _mm_add_ps(a, b));
        _mm_storeu_ps(x + i + 4, _mm_sub_ps(a, b));
    }
    for (int step = 8; step <= 32; step <<= 1) {
        for (int i = 0; i < 64; i += 2 * step) {
            for (int j = 0; j < step; j += 8) {
                __m256 a = _mm256_loadu_ps(x + i + j);
                __m256 b = _mm256_loadu_ps(x + i + j + step);
                _mm256_storeu_ps(x + i + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(x + i + j + step, _mm256_sub_ps(a, b));
            }
        }
    }
    __m256 vsc = _mm256_set1_ps(0.125f);
    for (int i = 0; i < 64; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vsc));
    }
#elif defined(CUCKOO_SIMD_NEON)
    for (int i = 0; i < 64; i += 2) {
        float a = x[i], b = x[i + 1];
        x[i] = a + b; x[i + 1] = a - b;
    }
    for (int i = 0; i < 64; i += 4) {
        float a0 = x[i], a1 = x[i + 1], b0 = x[i + 2], b1 = x[i + 3];
        x[i] = a0 + b0; x[i + 1] = a1 + b1;
        x[i + 2] = a0 - b0; x[i + 3] = a1 - b1;
    }
    for (int step = 4; step <= 32; step <<= 1) {
        for (int i = 0; i < 64; i += 2 * step) {
            for (int j = 0; j < step; j += 4) {
                float32x4_t a = vld1q_f32(x + i + j);
                float32x4_t b = vld1q_f32(x + i + j + step);
                vst1q_f32(x + i + j, vaddq_f32(a, b));
                vst1q_f32(x + i + j + step, vsubq_f32(a, b));
            }
        }
    }
    for (int i = 0; i < 64; i += 4) {
        vst1q_f32(x + i, vmulq_n_f32(vld1q_f32(x + i), 0.125f));
    }
#else
    for (int step = 1; step <= 32; step <<= 1) {
        for (int i = 0; i < 64; i += 2 * step) {
            for (int j = 0; j < step; ++j) {
                float a = x[i + j], b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) x[i] *= 0.125f;
#endif
}

inline void fwht64_rows_inplace(float *X, int M, int C, ThreadPool &pool) {
    if (!X || M <= 0 || C <= 0 || (C % 64) != 0) return;
    const int total_blks = M * (C / 64);
    if (pool.num_threads() > 1 && total_blks >= 64) {
        pool.parallel_for(total_blks, [&](int b0, int b1, int) {
            for (int bi = b0; bi < b1; ++bi) fwht64_inplace(X + size_t(bi) * 64);
        });
    } else {
        for (int bi = 0; bi < total_blks; ++bi) fwht64_inplace(X + size_t(bi) * 64);
    }
}

inline void linear_forward(
    const TensorView &W,
    const float *X,   // [M, C]
    float *Y,         // [M, R]
    int M,
    const QuantTables &qt,
    ThreadPool &pool,
    bool accumulate = false
) {
    if (M <= 0 || W.rows <= 0 || W.cols <= 0 || !W.ptr) return;
    const int R = W.rows;
    const int C = W.cols;

    if (W.dtype == TensorDType::F16) {
        const uint16_t *w16 = reinterpret_cast<const uint16_t *>(W.ptr);
        auto run_slice = [&](int r0, int r1) {
            int r = r0;
            for (; r + 4 <= r1; r += 4) {
                const uint16_t *wr0 = w16 + size_t(r + 0) * C;
                const uint16_t *wr1 = w16 + size_t(r + 1) * C;
                const uint16_t *wr2 = w16 + size_t(r + 2) * C;
                const uint16_t *wr3 = w16 + size_t(r + 3) * C;
                for (int k = 0; k < M; ++k) {
                    const float *xk = X + size_t(k) * C;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#if defined(CUCKOO_SIMD_AVX2) && (defined(__F16C__) || defined(_MSC_VER))
                    __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
                    __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
                    __m256 a3 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
                    int c = 0;
                    for (; c + 16 <= C; c += 16) {
                        __m256 xv0 = _mm256_loadu_ps(xk + c + 0);
                        __m256 xv1 = _mm256_loadu_ps(xk + c + 8);
                        a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wr0 + c + 0))), xv0, a0);
                        b0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wr0 + c + 8))), xv1, b0);
                        a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wr1 + c + 0))), xv0, a1);
                        b1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wr1 + c + 8))), xv1, b1);
                        a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wr2 + c + 0))), xv0, a2);
                        b2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wr2 + c + 8))), xv1, b2);
                        a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wr3 + c + 0))), xv0, a3);
                        b3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wr3 + c + 8))), xv1, b3);
                    }
                    s0 = hsum256_ps(_mm256_add_ps(a0, b0));
                    s1 = hsum256_ps(_mm256_add_ps(a1, b1));
                    s2 = hsum256_ps(_mm256_add_ps(a2, b2));
                    s3 = hsum256_ps(_mm256_add_ps(a3, b3));
                    for (; c < C; ++c) {
                        float xv = xk[c];
                        s0 += fp16_to_f32(wr0[c]) * xv; s1 += fp16_to_f32(wr1[c]) * xv;
                        s2 += fp16_to_f32(wr2[c]) * xv; s3 += fp16_to_f32(wr3[c]) * xv;
                    }
#elif defined(CUCKOO_SIMD_NEON) && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__))
                    float32x4_t a0 = vdupq_n_f32(0.0f), b0 = vdupq_n_f32(0.0f);
                    float32x4_t a1 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
                    float32x4_t a2 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f);
                    float32x4_t a3 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
                    int c = 0;
                    for (; c + 8 <= C; c += 8) {
                        float32x4_t xv0 = vld1q_f32(xk + c + 0);
                        float32x4_t xv1 = vld1q_f32(xk + c + 4);
                        a0 = vfmaq_f32(a0, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(wr0 + c + 0))), xv0);
                        b0 = vfmaq_f32(b0, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(wr0 + c + 4))), xv1);
                        a1 = vfmaq_f32(a1, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(wr1 + c + 0))), xv0);
                        b1 = vfmaq_f32(b1, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(wr1 + c + 4))), xv1);
                        a2 = vfmaq_f32(a2, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(wr2 + c + 0))), xv0);
                        b2 = vfmaq_f32(b2, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(wr2 + c + 4))), xv1);
                        a3 = vfmaq_f32(a3, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(wr3 + c + 0))), xv0);
                        b3 = vfmaq_f32(b3, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(wr3 + c + 4))), xv1);
                    }
                    s0 = vaddvq_f32(vaddq_f32(a0, b0));
                    s1 = vaddvq_f32(vaddq_f32(a1, b1));
                    s2 = vaddvq_f32(vaddq_f32(a2, b2));
                    s3 = vaddvq_f32(vaddq_f32(a3, b3));
                    for (; c < C; ++c) {
                        float xv = xk[c];
                        s0 += fp16_to_f32(wr0[c]) * xv; s1 += fp16_to_f32(wr1[c]) * xv;
                        s2 += fp16_to_f32(wr2[c]) * xv; s3 += fp16_to_f32(wr3[c]) * xv;
                    }
#else
                    for (int c = 0; c < C; ++c) {
                        float xv = xk[c];
                        s0 += fp16_to_f32(wr0[c]) * xv; s1 += fp16_to_f32(wr1[c]) * xv;
                        s2 += fp16_to_f32(wr2[c]) * xv; s3 += fp16_to_f32(wr3[c]) * xv;
                    }
#endif
                    float *yk = Y + size_t(k) * R + r;
                    if (accumulate) { yk[0] += s0; yk[1] += s1; yk[2] += s2; yk[3] += s3; }
                    else            { yk[0]  = s0; yk[1]  = s1; yk[2]  = s2; yk[3]  = s3; }
                }
            }
            for (; r < r1; ++r) {
                const uint16_t *wr = w16 + size_t(r) * C;
                for (int k = 0; k < M; ++k) {
                    const float *xk = X + size_t(k) * C;
                    float s = 0.0f;
                    for (int c = 0; c < C; ++c) s += fp16_to_f32(wr[c]) * xk[c];
                    if (accumulate) Y[size_t(k) * R + r] += s;
                    else            Y[size_t(k) * R + r]  = s;
                }
            }
        };
        // Avoid ThreadPool barrier overhead on tiny matrices (e.g. 32x2560 DeltaNet wa/wb!)
        if (R <= 64 && size_t(R) * size_t(C) * size_t(M) <= 524288) {
            run_slice(0, R);
        } else {
            pool.parallel_for(R, [&](int r0, int r1, int) { run_slice(r0, r1); });
        }
        return;
    }

    if (W.dtype == TensorDType::F32) {
        const float *w32 = reinterpret_cast<const float *>(W.ptr);
        pool.parallel_for(R, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                const float *wr = w32 + size_t(r) * C;
                for (int m0 = 0; m0 < M; m0 += 4) {
                    int mb = std::min(4, M - m0);
                    float s[4] = {};
                    for (int c = 0; c < C; ++c) {
                        float wv = wr[c];
                        for (int k = 0; k < mb; ++k) s[k] += wv * X[size_t(m0 + k) * C + c];
                    }
                    for (int k = 0; k < mb; ++k) {
                        if (accumulate) Y[size_t(m0 + k) * R + r] += s[k];
                        else            Y[size_t(m0 + k) * R + r]  = s[k];
                    }
                }
            }
        });
        return;
    }

    if (!W.q_axis_out) {
        const int nb = C / 64;
        const size_t row_bytes = (W.dtype == TensorDType::Q4_LUT16_G64) ? size_t(nb) * 34
                               : (W.dtype == TensorDType::Q8_0_G64)     ? size_t(nb) * 66
                                                                        : size_t(nb) * 26;
#if defined(CUCKOO_SIMD_AVX2) || defined(CUCKOO_SIMD_NEON)
        if (W.dtype == TensorDType::Q4_LUT16_G64) {
            thread_local std::vector<ActQ8Block64> xq_buf;
            quantize_act_q8_eo(X, M, C, xq_buf);
            const ActQ8Block64 *Xq = xq_buf.data();
#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
            if (M >= 16) {
                gemm_q4_accelerate_q8exact(W, Xq, Y, M, qt, pool, accumulate);
                return;
            }
#endif
            if (M == 1) {
                pool.parallel_for(R, [&](int r0, int r1, int) {
                    int r = r0;
                    for (; r + 4 <= r1; r += 4) {
                        float out4[4];
                        dispatch_dot_q4_q8_4rows_m1(
                            W.ptr + size_t(r + 0) * row_bytes, W.ptr + size_t(r + 1) * row_bytes,
                            W.ptr + size_t(r + 2) * row_bytes, W.ptr + size_t(r + 3) * row_bytes,
                            Xq, nb, qt, out4);
                        if (accumulate) {
                            Y[r + 0] += out4[0]; Y[r + 1] += out4[1];
                            Y[r + 2] += out4[2]; Y[r + 3] += out4[3];
                        } else {
                            Y[r + 0] = out4[0]; Y[r + 1] = out4[1];
                            Y[r + 2] = out4[2]; Y[r + 3] = out4[3];
                        }
                    }
                    for (; r < r1; ++r) {
                        float v = 0.0f;
                        dispatch_dot_q4_q8_row_m<1>(W.ptr + size_t(r) * row_bytes, Xq, nb, qt, &v);
                        if (accumulate) Y[r] += v; else Y[r] = v;
                    }
                });
                return;
            }
            if (M <= 4) {
                pool.parallel_for(R, [&](int r0, int r1, int) {
                    int r = r0;
                    for (; r + 4 <= r1; r += 4) {
                        const uint8_t *rp0 = W.ptr + size_t(r + 0) * row_bytes;
                        const uint8_t *rp1 = W.ptr + size_t(r + 1) * row_bytes;
                        const uint8_t *rp2 = W.ptr + size_t(r + 2) * row_bytes;
                        const uint8_t *rp3 = W.ptr + size_t(r + 3) * row_bytes;
                        alignas(32) float o4[4][4];
                        if      (M == 4) dispatch_dot_q4_q8_4rows_m<4>(rp0, rp1, rp2, rp3, Xq, nb, qt, o4);
                        else if (M == 3) dispatch_dot_q4_q8_4rows_m<3>(rp0, rp1, rp2, rp3, Xq, nb, qt, o4);
                        else             dispatch_dot_q4_q8_4rows_m<2>(rp0, rp1, rp2, rp3, Xq, nb, qt, o4);
                        for (int k = 0; k < M; ++k) {
                            float *yk = Y + size_t(k) * R + r;
                            if (accumulate) { yk[0] += o4[k][0]; yk[1] += o4[k][1]; yk[2] += o4[k][2]; yk[3] += o4[k][3]; }
                            else            { yk[0]  = o4[k][0]; yk[1]  = o4[k][1]; yk[2]  = o4[k][2]; yk[3]  = o4[k][3]; }
                        }
                    }
                    for (; r < r1; ++r) {
                        const uint8_t *rp = W.ptr + size_t(r) * row_bytes;
                        float o4[4];
                        if      (M == 4) dispatch_dot_q4_q8_row_m<4>(rp, Xq, nb, qt, o4);
                        else if (M == 3) dispatch_dot_q4_q8_row_m<3>(rp, Xq, nb, qt, o4);
                        else             dispatch_dot_q4_q8_row_m<2>(rp, Xq, nb, qt, o4);
                        for (int k = 0; k < M; ++k) {
                            if (accumulate) Y[size_t(k) * R + r] += o4[k];
                            else            Y[size_t(k) * R + r]  = o4[k];
                        }
                    }
                });
                return;
            }
            pool.parallel_for(R, [&](int r0, int r1, int) {
                alignas(64) float out_m4[32][4];
                int r = r0;
                for (; r + 4 <= r1; r += 4) {
                    const uint8_t *rp0 = W.ptr + size_t(r + 0) * row_bytes;
                    const uint8_t *rp1 = W.ptr + size_t(r + 1) * row_bytes;
                    const uint8_t *rp2 = W.ptr + size_t(r + 2) * row_bytes;
                    const uint8_t *rp3 = W.ptr + size_t(r + 3) * row_bytes;
                    for (int m0 = 0; m0 < M; m0 += 32) {
                        int mb = std::min(32, M - m0);
                        dispatch_dot_q4_q8_4rows_many(rp0, rp1, rp2, rp3, Xq + size_t(m0) * nb, mb, nb, qt, out_m4);
                        for (int k = 0; k < mb; ++k) {
                            float *yk = Y + size_t(m0 + k) * R + r;
                            if (accumulate) {
                                yk[0] += out_m4[k][0]; yk[1] += out_m4[k][1];
                                yk[2] += out_m4[k][2]; yk[3] += out_m4[k][3];
                            } else {
                                yk[0]  = out_m4[k][0]; yk[1]  = out_m4[k][1];
                                yk[2]  = out_m4[k][2]; yk[3]  = out_m4[k][3];
                            }
                        }
                    }
                }
                for (; r < r1; ++r) {
                    const uint8_t *rp = W.ptr + size_t(r) * row_bytes;
                    for (int m0 = 0; m0 < M; m0 += 4) {
                        int mb = std::min(4, M - m0);
                        const ActQ8Block64 *xqm = Xq + size_t(m0) * nb;
                        float out4[4];
                        if      (mb == 4) dispatch_dot_q4_q8_row_m<4>(rp, xqm, nb, qt, out4);
                        else if (mb == 3) dispatch_dot_q4_q8_row_m<3>(rp, xqm, nb, qt, out4);
                        else if (mb == 2) dispatch_dot_q4_q8_row_m<2>(rp, xqm, nb, qt, out4);
                        else              dispatch_dot_q4_q8_row_m<1>(rp, xqm, nb, qt, out4);
                        for (int k = 0; k < mb; ++k) {
                            if (accumulate) Y[size_t(m0 + k) * R + r] += out4[k];
                            else            Y[size_t(m0 + k) * R + r]  = out4[k];
                        }
                    }
                }
            });
            return;
        }
        if (W.dtype == TensorDType::Q8_0_G64) {
            thread_local std::vector<ActQ8LinBlock64> xq_lin_buf;
            quantize_act_q8_lin(X, M, C, xq_lin_buf);
            const ActQ8LinBlock64 *Xq = xq_lin_buf.data();
#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
            if (M >= 16) {
                gemm_q8_accelerate_q8exact(W, Xq, Y, M, pool, accumulate);
                return;
            }
#endif
            if (M == 1) {
                pool.parallel_for(R, [&](int r0, int r1, int) {
                    int r = r0;
                    for (; r + 4 <= r1; r += 4) {
                        float out4[4];
                        dispatch_dot_q8_0_4rows_m1(
                            W.ptr + size_t(r + 0) * row_bytes, W.ptr + size_t(r + 1) * row_bytes,
                            W.ptr + size_t(r + 2) * row_bytes, W.ptr + size_t(r + 3) * row_bytes,
                            Xq, nb, out4);
                        if (accumulate) {
                            Y[r + 0] += out4[0]; Y[r + 1] += out4[1];
                            Y[r + 2] += out4[2]; Y[r + 3] += out4[3];
                        } else {
                            Y[r + 0] = out4[0]; Y[r + 1] = out4[1];
                            Y[r + 2] = out4[2]; Y[r + 3] = out4[3];
                        }
                    }
                    for (; r < r1; ++r) {
                        float v = 0.0f;
                        dispatch_dot_q8_0_row_m<1>(W.ptr + size_t(r) * row_bytes, Xq, nb, &v);
                        if (accumulate) Y[r] += v; else Y[r] = v;
                    }
                });
                return;
            }
            if (M <= 4) {
                pool.parallel_for(R, [&](int r0, int r1, int) {
                    int r = r0;
                    for (; r + 4 <= r1; r += 4) {
                        const uint8_t *rp0 = W.ptr + size_t(r + 0) * row_bytes;
                        const uint8_t *rp1 = W.ptr + size_t(r + 1) * row_bytes;
                        const uint8_t *rp2 = W.ptr + size_t(r + 2) * row_bytes;
                        const uint8_t *rp3 = W.ptr + size_t(r + 3) * row_bytes;
                        alignas(32) float o4[4][4];
                        if      (M == 4) dispatch_dot_q8_0_4rows_m<4>(rp0, rp1, rp2, rp3, Xq, nb, o4);
                        else if (M == 3) dispatch_dot_q8_0_4rows_m<3>(rp0, rp1, rp2, rp3, Xq, nb, o4);
                        else             dispatch_dot_q8_0_4rows_m<2>(rp0, rp1, rp2, rp3, Xq, nb, o4);
                        for (int k = 0; k < M; ++k) {
                            float *yk = Y + size_t(k) * R + r;
                            if (accumulate) { yk[0] += o4[k][0]; yk[1] += o4[k][1]; yk[2] += o4[k][2]; yk[3] += o4[k][3]; }
                            else            { yk[0]  = o4[k][0]; yk[1]  = o4[k][1]; yk[2]  = o4[k][2]; yk[3]  = o4[k][3]; }
                        }
                    }
                    for (; r < r1; ++r) {
                        const uint8_t *rp = W.ptr + size_t(r) * row_bytes;
                        float o4[4];
                        if      (M == 4) dispatch_dot_q8_0_row_m<4>(rp, Xq, nb, o4);
                        else if (M == 3) dispatch_dot_q8_0_row_m<3>(rp, Xq, nb, o4);
                        else             dispatch_dot_q8_0_row_m<2>(rp, Xq, nb, o4);
                        for (int k = 0; k < M; ++k) {
                            if (accumulate) Y[size_t(k) * R + r] += o4[k];
                            else            Y[size_t(k) * R + r]  = o4[k];
                        }
                    }
                });
                return;
            }
            pool.parallel_for(R, [&](int r0, int r1, int) {
                alignas(64) float out_m4[32][4];
                int r = r0;
                for (; r + 4 <= r1; r += 4) {
                    const uint8_t *rp0 = W.ptr + size_t(r + 0) * row_bytes;
                    const uint8_t *rp1 = W.ptr + size_t(r + 1) * row_bytes;
                    const uint8_t *rp2 = W.ptr + size_t(r + 2) * row_bytes;
                    const uint8_t *rp3 = W.ptr + size_t(r + 3) * row_bytes;
                    for (int m0 = 0; m0 < M; m0 += 32) {
                        int mb = std::min(32, M - m0);
                        dispatch_dot_q8_0_4rows_many(rp0, rp1, rp2, rp3, Xq + size_t(m0) * nb, mb, nb, out_m4);
                        for (int k = 0; k < mb; ++k) {
                            float *yk = Y + size_t(m0 + k) * R + r;
                            if (accumulate) {
                                yk[0] += out_m4[k][0]; yk[1] += out_m4[k][1];
                                yk[2] += out_m4[k][2]; yk[3] += out_m4[k][3];
                            } else {
                                yk[0]  = out_m4[k][0]; yk[1]  = out_m4[k][1];
                                yk[2]  = out_m4[k][2]; yk[3]  = out_m4[k][3];
                            }
                        }
                    }
                }
                for (; r < r1; ++r) {
                    const uint8_t *rp = W.ptr + size_t(r) * row_bytes;
                    for (int m0 = 0; m0 < M; m0 += 4) {
                        int mb = std::min(4, M - m0);
                        const ActQ8LinBlock64 *xqm = Xq + size_t(m0) * nb;
                        float out4[4];
                        if      (mb == 4) dispatch_dot_q8_0_row_m<4>(rp, xqm, nb, out4);
                        else if (mb == 3) dispatch_dot_q8_0_row_m<3>(rp, xqm, nb, out4);
                        else if (mb == 2) dispatch_dot_q8_0_row_m<2>(rp, xqm, nb, out4);
                        else              dispatch_dot_q8_0_row_m<1>(rp, xqm, nb, out4);
                        for (int k = 0; k < mb; ++k) {
                            if (accumulate) Y[size_t(m0 + k) * R + r] += out4[k];
                            else            Y[size_t(m0 + k) * R + r]  = out4[k];
                        }
                    }
                }
            });
            return;
        }
#endif
        pool.parallel_for(R, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                const uint8_t *rp = W.ptr + size_t(r) * row_bytes;
                for (int m0 = 0; m0 < M; m0 += 4) {
                    int mb = std::min(4, M - m0);
                    const float *xm = X + size_t(m0) * C;
                    float out4[4];
                    if      (mb == 4) dispatch_dot_row_m<4>(W.dtype, rp, xm, C, nb, qt, out4);
                    else if (mb == 3) dispatch_dot_row_m<3>(W.dtype, rp, xm, C, nb, qt, out4);
                    else if (mb == 2) dispatch_dot_row_m<2>(W.dtype, rp, xm, C, nb, qt, out4);
                    else              dispatch_dot_row_m<1>(W.dtype, rp, xm, C, nb, qt, out4);
                    for (int k = 0; k < mb; ++k) {
                        if (accumulate) Y[size_t(m0 + k) * R + r] += out4[k];
                        else            Y[size_t(m0 + k) * R + r]  = out4[k];
                    }
                }
            }
        });
    } else {
        const int nb = R / 64;
        const size_t col_bytes = (W.dtype == TensorDType::Q4_LUT16_G64) ? size_t(nb) * 34 : size_t(nb) * 26;
        if (!accumulate) std::memset(Y, 0, sizeof(float) * size_t(M) * R);
        pool.parallel_for(nb, [&](int b0, int b1, int) {
            for (int c = 0; c < C; ++c) {
                const uint8_t *cp = W.ptr + size_t(c) * col_bytes;
                for (int m0 = 0; m0 < M; m0 += 4) {
                    int mb = std::min(4, M - m0);
                    float xv[4];
                    bool any_nz = false;
                    for (int k = 0; k < mb; ++k) {
                        xv[k] = X[size_t(m0 + k) * C + c];
                        if (xv[k] != 0.0f) any_nz = true;
                    }
                    if (!any_nz) continue;
                    float *ym = Y + size_t(m0) * R;
                    if      (mb == 4) dispatch_saxpy_col_m<4>(W.dtype, cp, xv, ym, R, b0, b1, qt);
                    else if (mb == 3) dispatch_saxpy_col_m<3>(W.dtype, cp, xv, ym, R, b0, b1, qt);
                    else if (mb == 2) dispatch_saxpy_col_m<2>(W.dtype, cp, xv, ym, R, b0, b1, qt);
                    else              dispatch_saxpy_col_m<1>(W.dtype, cp, xv, ym, R, b0, b1, qt);
                }
            }
        });
    }
}

// Indexed-row matvec (`Y[k] = dot(W[row_ids[k]], x)` for k=0..n_rows-1) — ultra-fast MTP draft lm_head!
inline void linear_forward_indexed(
    const TensorView &W,
    const float *x,
    const int32_t *row_ids,
    int n_rows,
    float *y,
    const QuantTables &qt,
    ThreadPool &pool
) {
    if (!row_ids || n_rows <= 0 || W.rows <= 0 || W.cols <= 0 || !W.ptr) return;
    const int C = W.cols;
    const int nb = C / 64;
    const size_t row_bytes = (W.dtype == TensorDType::F32)          ? size_t(C) * 4
                           : (W.dtype == TensorDType::F16)          ? size_t(C) * 2
                           : (W.dtype == TensorDType::Q4_LUT16_G64) ? size_t(nb) * 34
                           : (W.dtype == TensorDType::Q8_0_G64)     ? size_t(nb) * 66
                                                                    : size_t(nb) * 26;
#if defined(CUCKOO_SIMD_AVX2) || defined(CUCKOO_SIMD_NEON)
    auto safe_id = [&](int32_t id) -> int32_t { return (id >= 0 && id < W.rows) ? id : 0; };
    if (W.dtype == TensorDType::Q4_LUT16_G64) {
        thread_local std::vector<ActQ8Block64> xq_buf;
        quantize_act_q8_eo(x, 1, C, xq_buf);
        const ActQ8Block64 *Xq = xq_buf.data();
        pool.parallel_for(n_rows, [&](int k0, int k1, int) {
            int k = k0;
            for (; k + 4 <= k1; k += 4) {
                int32_t i0 = safe_id(row_ids[k + 0]), i1 = safe_id(row_ids[k + 1]);
                int32_t i2 = safe_id(row_ids[k + 2]), i3 = safe_id(row_ids[k + 3]);
                float out4[4];
                dispatch_dot_q4_q8_4rows_m1(
                    W.ptr + size_t(i0) * row_bytes,
                    W.ptr + size_t(i1) * row_bytes,
                    W.ptr + size_t(i2) * row_bytes,
                    W.ptr + size_t(i3) * row_bytes,
                    Xq, nb, qt, out4);
                y[k + 0] = (row_ids[k + 0] == i0) ? out4[0] : 0.0f;
                y[k + 1] = (row_ids[k + 1] == i1) ? out4[1] : 0.0f;
                y[k + 2] = (row_ids[k + 2] == i2) ? out4[2] : 0.0f;
                y[k + 3] = (row_ids[k + 3] == i3) ? out4[3] : 0.0f;
            }
            for (; k < k1; ++k) {
                int32_t id = row_ids[k];
                if (id < 0 || id >= W.rows) { y[k] = 0.0f; continue; }
                float r = 0.0f;
                dispatch_dot_q4_q8_row_m<1>(W.ptr + size_t(id) * row_bytes, Xq, nb, qt, &r);
                y[k] = r;
            }
        });
        return;
    }
    if (W.dtype == TensorDType::Q8_0_G64) {
        thread_local std::vector<ActQ8LinBlock64> xq_lin_buf;
        quantize_act_q8_lin(x, 1, C, xq_lin_buf);
        const ActQ8LinBlock64 *Xq = xq_lin_buf.data();
        pool.parallel_for(n_rows, [&](int k0, int k1, int) {
            int k = k0;
            for (; k + 4 <= k1; k += 4) {
                int32_t i0 = safe_id(row_ids[k + 0]), i1 = safe_id(row_ids[k + 1]);
                int32_t i2 = safe_id(row_ids[k + 2]), i3 = safe_id(row_ids[k + 3]);
                float out4[4];
                dispatch_dot_q8_0_4rows_m1(
                    W.ptr + size_t(i0) * row_bytes,
                    W.ptr + size_t(i1) * row_bytes,
                    W.ptr + size_t(i2) * row_bytes,
                    W.ptr + size_t(i3) * row_bytes,
                    Xq, nb, out4);
                y[k + 0] = (row_ids[k + 0] == i0) ? out4[0] : 0.0f;
                y[k + 1] = (row_ids[k + 1] == i1) ? out4[1] : 0.0f;
                y[k + 2] = (row_ids[k + 2] == i2) ? out4[2] : 0.0f;
                y[k + 3] = (row_ids[k + 3] == i3) ? out4[3] : 0.0f;
            }
            for (; k < k1; ++k) {
                int32_t id = row_ids[k];
                if (id < 0 || id >= W.rows) { y[k] = 0.0f; continue; }
                float r = 0.0f;
                dispatch_dot_q8_0_row_m<1>(W.ptr + size_t(id) * row_bytes, Xq, nb, &r);
                y[k] = r;
            }
        });
        return;
    }
#endif
    pool.parallel_for(n_rows, [&](int k0, int k1, int) {
        for (int k = k0; k < k1; ++k) {
            int32_t id = row_ids[k];
            if (id < 0 || id >= W.rows) { y[k] = 0.0f; continue; }
            const uint8_t *rp = W.ptr + size_t(id) * row_bytes;
            float r = 0.0f;
            dispatch_dot_row_m<1>(W.dtype, rp, x, C, nb, qt, &r);
            y[k] = r;
        }
    });
}

// Dequantize a single row (e.g. embedding token lookup) into `out[0..C-1]`
inline void dequant_row(const TensorView &W, int row, float *out, const QuantTables &qt) {
    const int C = W.cols;
    if (row < 0 || row >= W.rows || !W.ptr || C <= 0) {
        if (C > 0) std::memset(out, 0, sizeof(float) * size_t(C));
        return;
    }
    if (W.dtype == TensorDType::F32) {
        std::memcpy(out, W.ptr + size_t(row) * size_t(C) * sizeof(float), sizeof(float) * size_t(C));
        return;
    }
    if (W.dtype == TensorDType::F16) {
        const uint8_t *p = W.ptr + size_t(row) * size_t(C) * sizeof(uint16_t);
        for (int c = 0; c < C; ++c) {
            uint16_t h16 = 0;
            std::memcpy(&h16, p + size_t(c) * 2, 2);
            out[c] = fp16_to_f32(h16);
        }
        return;
    }
    const int nb = C / 64;
    if (W.dtype == TensorDType::Q4_LUT16_G64) {
        const uint8_t *rp = W.ptr + size_t(row) * size_t(nb) * 34;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *bp = rp + size_t(b) * 34;
            uint16_t sc_u16; std::memcpy(&sc_u16, bp + 32, 2);
            float sc = fp16_to_f32(sc_u16);
            float *ob = out + b * 64;
            for (int k = 0; k < 32; ++k) {
                uint8_t byte = bp[k];
                ob[2 * k]     = qt.lut16[byte & 0x0Fu] * sc;
                ob[2 * k + 1] = qt.lut16[byte >> 4]    * sc;
            }
        }
    } else if (W.dtype == TensorDType::Q8_0_G64) {
        const uint8_t *rp = W.ptr + size_t(row) * size_t(nb) * 66;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *bp = rp + size_t(b) * 66;
            const int8_t *wq = reinterpret_cast<const int8_t *>(bp);
            uint16_t sc_u16; std::memcpy(&sc_u16, bp + 64, 2);
            float sc = fp16_to_f32(sc_u16);
            float *ob = out + b * 64;
            for (int i = 0; i < 64; ++i) ob[i] = float(wq[i]) * sc;
        }
    } else {
        const uint8_t *rp = W.ptr + size_t(row) * size_t(nb) * 26;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *bp = rp + size_t(b) * 26;
            uint64_t signs; uint16_t sc_u16;
            std::memcpy(&signs, bp, 8);
            std::memcpy(&sc_u16, bp + 24, 2);
            float sc = fp16_to_f32(sc_u16);
            const uint8_t *idxs = bp + 8;
            float *ob = out + b * 64;
            for (int q = 0; q < 16; ++q) {
                const float *c4 = qt.vq256 + size_t(idxs[q]) * 4;
                uint64_t sb = (signs >> (4 * q)) & 0xFu;
                ob[4 * q + 0] = sc * ((sb & 1u) ? -c4[0] : c4[0]);
                ob[4 * q + 1] = sc * ((sb & 2u) ? -c4[1] : c4[1]);
                ob[4 * q + 2] = sc * ((sb & 4u) ? -c4[2] : c4[2]);
                ob[4 * q + 3] = sc * ((sb & 8u) ? -c4[3] : c4[3]);
            }
        }
    }
}

// =========================================================================
// Fused Multi-Projection & SwiGLU + SIMD DeltaNet Kernels (Zero extra barriers!)
// =========================================================================

// Fused `Y = silu(W_gate @ X) * (W_up @ X)` (+ optional in-register `FWHT-64` per 64-channel block!)
// in ONE ThreadPool barrier and ONE activation quantization!
inline void linear_swiglu_forward(
    const TensorView &W_gate,
    const TensorView &W_up,
    const float *X,   // [M, C]
    float *Y_out,     // [M, R]
    float *tmp_up,    // fallback scratch [M, R] for non-Q4 / AMX dtypes
    int M,
    const QuantTables &qt,
    ThreadPool &pool,
    bool apply_fwht64 = false
) {
    if (M <= 0 || W_gate.rows <= 0 || W_gate.cols <= 0) return;
#if defined(CUCKOO_SIMD_AVX2) || defined(CUCKOO_SIMD_NEON)
    if (W_gate.dtype == TensorDType::Q4_LUT16_G64 && W_up.dtype == TensorDType::Q4_LUT16_G64 &&
        !W_gate.q_axis_out && !W_up.q_axis_out && W_gate.rows == W_up.rows && W_gate.cols == W_up.cols) {
        const int R = W_gate.rows;
        const int C = W_gate.cols;
        const int nb = C / 64;
        const size_t row_bytes = size_t(nb) * 34;
        thread_local std::vector<ActQ8Block64> xq_buf;
        quantize_act_q8_eo(X, M, C, xq_buf);
        const ActQ8Block64 *Xq = xq_buf.data();
#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
        if (M >= 16) {
            thread_local std::vector<float> x_sw_f32;
            if (x_sw_f32.size() < size_t(M) * size_t(C)) x_sw_f32.resize(size_t(M) * size_t(C));
            unpack_act_q8_eo_f32(Xq, M, C, x_sw_f32.data(), pool);
            gemm_q4_accelerate_q8exact(W_gate, Xq, Y_out,  M, qt, pool, false, x_sw_f32.data());
            gemm_q4_accelerate_q8exact(W_up,   Xq, tmp_up, M, qt, pool, false, x_sw_f32.data());
            pool.parallel_for(M, [&](int m0, int m1, int) {
                for (int m = m0; m < m1; ++m) {
                    float *ym = Y_out + size_t(m) * size_t(R);
                    const float *um = tmp_up + size_t(m) * size_t(R);
                    int r = 0;
                    for (; r + 4 <= R; r += 4) simd_swiglu4_store(ym + r, um + r, ym + r);
                    for (; r < R; ++r) {
                        float gv = ym[r];
                        ym[r] = (gv / (1.0f + fast_exp_scalar_f32(-gv))) * um[r];
                    }
                    if (apply_fwht64 && (R % 64) == 0) {
                        for (int b = 0; b < R; b += 64) fwht64_inplace(ym + b);
                    }
                }
            });
            return;
        }
#endif
        if (M == 1) {
            if (apply_fwht64 && (R % 64) == 0) {
                const int n_rblks = R / 64;
                pool.parallel_for(n_rblks, [&](int b0, int b1, int) {
                    alignas(64) float g_tile[64];
                    for (int blk = b0; blk < b1; ++blk) {
                        const int rb = blk * 64;
                        for (int r = rb; r < rb + 64; r += 4) {
                            dispatch_dot_q4_q8_4rows_m1(
                                W_gate.ptr + size_t(r + 0) * row_bytes, W_gate.ptr + size_t(r + 1) * row_bytes,
                                W_gate.ptr + size_t(r + 2) * row_bytes, W_gate.ptr + size_t(r + 3) * row_bytes,
                                Xq, nb, qt, g_tile + (r - rb));
                        }
                        for (int r = rb; r < rb + 64; r += 4) {
                            float u4[4];
                            dispatch_dot_q4_q8_4rows_m1(
                                W_up.ptr + size_t(r + 0) * row_bytes, W_up.ptr + size_t(r + 1) * row_bytes,
                                W_up.ptr + size_t(r + 2) * row_bytes, W_up.ptr + size_t(r + 3) * row_bytes,
                                Xq, nb, qt, u4);
                            simd_swiglu4_store(g_tile + (r - rb), u4, Y_out + r);
                        }
                        fwht64_inplace(Y_out + rb);
                    }
                });
                return;
            }
            pool.parallel_for(R, [&](int r0, int r1, int) {
                // Stream contiguous chunks of 32 rows from W_gate, then 32 rows from W_up to preserve hardware prefetcher!
                alignas(64) float g_tile[32];
                for (int rb = r0; rb < r1; rb += 32) {
                    int re = std::min(r1, rb + 32);
                    int r = rb;
                    for (; r + 4 <= re; r += 4) {
                        dispatch_dot_q4_q8_4rows_m1(
                            W_gate.ptr + size_t(r + 0) * row_bytes, W_gate.ptr + size_t(r + 1) * row_bytes,
                            W_gate.ptr + size_t(r + 2) * row_bytes, W_gate.ptr + size_t(r + 3) * row_bytes,
                            Xq, nb, qt, g_tile + (r - rb));
                    }
                    for (; r < re; ++r) {
                        dispatch_dot_q4_q8_row_m<1>(W_gate.ptr + size_t(r) * row_bytes, Xq, nb, qt, g_tile + (r - rb));
                    }
                    r = rb;
                    for (; r + 4 <= re; r += 4) {
                        float u4[4];
                        dispatch_dot_q4_q8_4rows_m1(
                            W_up.ptr + size_t(r + 0) * row_bytes, W_up.ptr + size_t(r + 1) * row_bytes,
                            W_up.ptr + size_t(r + 2) * row_bytes, W_up.ptr + size_t(r + 3) * row_bytes,
                            Xq, nb, qt, u4);
                        simd_swiglu4_store(g_tile + (r - rb), u4, Y_out + r);
                    }
                    for (; r < re; ++r) {
                        float uv = 0.0f;
                        dispatch_dot_q4_q8_row_m<1>(W_up.ptr + size_t(r) * row_bytes, Xq, nb, qt, &uv);
                        float gv = g_tile[r - rb];
                        Y_out[r] = (gv / (1.0f + fast_exp_scalar_f32(-gv))) * uv;
                    }
                }
            });
            return;
        }
        if (M <= 4) {
            pool.parallel_for(R, [&](int r0, int r1, int) {
                alignas(64) float g_tile[4][32];
                alignas(64) float u_tile[4][32];
                for (int rb = r0; rb < r1; rb += 32) {
                    int re = std::min(r1, rb + 32);
                    int r = rb;
                    for (; r + 4 <= re; r += 4) {
                        const uint8_t *rp0 = W_gate.ptr + size_t(r + 0) * row_bytes;
                        const uint8_t *rp1 = W_gate.ptr + size_t(r + 1) * row_bytes;
                        const uint8_t *rp2 = W_gate.ptr + size_t(r + 2) * row_bytes;
                        const uint8_t *rp3 = W_gate.ptr + size_t(r + 3) * row_bytes;
                        alignas(32) float g4[4][4];
                        if      (M == 4) dispatch_dot_q4_q8_4rows_m<4>(rp0, rp1, rp2, rp3, Xq, nb, qt, g4);
                        else if (M == 3) dispatch_dot_q4_q8_4rows_m<3>(rp0, rp1, rp2, rp3, Xq, nb, qt, g4);
                        else             dispatch_dot_q4_q8_4rows_m<2>(rp0, rp1, rp2, rp3, Xq, nb, qt, g4);
                        int tr = r - rb;
                        for (int k = 0; k < M; ++k) {
                            g_tile[k][tr + 0] = g4[k][0]; g_tile[k][tr + 1] = g4[k][1];
                            g_tile[k][tr + 2] = g4[k][2]; g_tile[k][tr + 3] = g4[k][3];
                        }
                    }
                    for (; r < re; ++r) {
                        const uint8_t *rp = W_gate.ptr + size_t(r) * row_bytes;
                        float g0[4];
                        if      (M == 4) dispatch_dot_q4_q8_row_m<4>(rp, Xq, nb, qt, g0);
                        else if (M == 3) dispatch_dot_q4_q8_row_m<3>(rp, Xq, nb, qt, g0);
                        else             dispatch_dot_q4_q8_row_m<2>(rp, Xq, nb, qt, g0);
                        for (int k = 0; k < M; ++k) g_tile[k][r - rb] = g0[k];
                    }
                    r = rb;
                    for (; r + 4 <= re; r += 4) {
                        const uint8_t *rp0 = W_up.ptr + size_t(r + 0) * row_bytes;
                        const uint8_t *rp1 = W_up.ptr + size_t(r + 1) * row_bytes;
                        const uint8_t *rp2 = W_up.ptr + size_t(r + 2) * row_bytes;
                        const uint8_t *rp3 = W_up.ptr + size_t(r + 3) * row_bytes;
                        alignas(32) float u4[4][4];
                        if      (M == 4) dispatch_dot_q4_q8_4rows_m<4>(rp0, rp1, rp2, rp3, Xq, nb, qt, u4);
                        else if (M == 3) dispatch_dot_q4_q8_4rows_m<3>(rp0, rp1, rp2, rp3, Xq, nb, qt, u4);
                        else             dispatch_dot_q4_q8_4rows_m<2>(rp0, rp1, rp2, rp3, Xq, nb, qt, u4);
                        int tr = r - rb;
                        for (int k = 0; k < M; ++k) {
                            u_tile[k][tr + 0] = u4[k][0]; u_tile[k][tr + 1] = u4[k][1];
                            u_tile[k][tr + 2] = u4[k][2]; u_tile[k][tr + 3] = u4[k][3];
                        }
                    }
                    for (; r < re; ++r) {
                        const uint8_t *rp = W_up.ptr + size_t(r) * row_bytes;
                        float u0[4];
                        if      (M == 4) dispatch_dot_q4_q8_row_m<4>(rp, Xq, nb, qt, u0);
                        else if (M == 3) dispatch_dot_q4_q8_row_m<3>(rp, Xq, nb, qt, u0);
                        else             dispatch_dot_q4_q8_row_m<2>(rp, Xq, nb, qt, u0);
                        for (int k = 0; k < M; ++k) u_tile[k][r - rb] = u0[k];
                    }
                    int tile_len = re - rb;
                    for (int k = 0; k < M; ++k) {
                        float *yk = Y_out + size_t(k) * R + rb;
                        int tr = 0;
                        for (; tr + 4 <= tile_len; tr += 4) {
                            simd_swiglu4_store(g_tile[k] + tr, u_tile[k] + tr, yk + tr);
                        }
                        for (; tr < tile_len; ++tr) {
                            float gv = g_tile[k][tr];
                            yk[tr] = (gv / (1.0f + fast_exp_scalar_f32(-gv))) * u_tile[k][tr];
                        }
                    }
                }
            });
            if (apply_fwht64 && (R % 64) == 0) fwht64_rows_inplace(Y_out, M, R, pool);
            return;
        }
        pool.parallel_for(R, [&](int r0, int r1, int) {
            // Stream contiguous 32-row tiles from W_gate then W_up ONCE per 32 tokens (4KB L1 tile, single DRAM read!)
            alignas(64) float g_tile[32][32];
            alignas(64) float out_m4[32][4];
            for (int rb = r0; rb < r1; rb += 32) {
                int re = std::min(r1, rb + 32);
                for (int m0 = 0; m0 < M; m0 += 32) {
                    int mb = std::min(32, M - m0);
                    const ActQ8Block64 *xqm = Xq + size_t(m0) * nb;
                    int r = rb;
                    for (; r + 4 <= re; r += 4) {
                        dispatch_dot_q4_q8_4rows_many(
                            W_gate.ptr + size_t(r + 0) * row_bytes, W_gate.ptr + size_t(r + 1) * row_bytes,
                            W_gate.ptr + size_t(r + 2) * row_bytes, W_gate.ptr + size_t(r + 3) * row_bytes,
                            xqm, mb, nb, qt, out_m4);
                        int tr = r - rb;
                        for (int k = 0; k < mb; ++k) {
                            g_tile[k][tr + 0] = out_m4[k][0]; g_tile[k][tr + 1] = out_m4[k][1];
                            g_tile[k][tr + 2] = out_m4[k][2]; g_tile[k][tr + 3] = out_m4[k][3];
                        }
                    }
                    for (; r < re; ++r) {
                        const uint8_t *rp = W_gate.ptr + size_t(r) * row_bytes;
                        for (int km = 0; km < mb; km += 4) {
                            int sub = std::min(4, mb - km);
                            float o4[4];
                            if      (sub == 4) dispatch_dot_q4_q8_row_m<4>(rp, xqm + size_t(km) * nb, nb, qt, o4);
                            else if (sub == 3) dispatch_dot_q4_q8_row_m<3>(rp, xqm + size_t(km) * nb, nb, qt, o4);
                            else if (sub == 2) dispatch_dot_q4_q8_row_m<2>(rp, xqm + size_t(km) * nb, nb, qt, o4);
                            else               dispatch_dot_q4_q8_row_m<1>(rp, xqm + size_t(km) * nb, nb, qt, o4);
                            for (int j = 0; j < sub; ++j) g_tile[km + j][r - rb] = o4[j];
                        }
                    }
                    r = rb;
                    for (; r + 4 <= re; r += 4) {
                        dispatch_dot_q4_q8_4rows_many(
                            W_up.ptr + size_t(r + 0) * row_bytes, W_up.ptr + size_t(r + 1) * row_bytes,
                            W_up.ptr + size_t(r + 2) * row_bytes, W_up.ptr + size_t(r + 3) * row_bytes,
                            xqm, mb, nb, qt, out_m4);
                        int tr = r - rb;
                        for (int k = 0; k < mb; ++k) {
                            simd_swiglu4_store(g_tile[k] + tr, out_m4[k], Y_out + size_t(m0 + k) * R + r);
                        }
                    }
                    for (; r < re; ++r) {
                        const uint8_t *rp = W_up.ptr + size_t(r) * row_bytes;
                        for (int km = 0; km < mb; km += 4) {
                            int sub = std::min(4, mb - km);
                            float u4[4];
                            if      (sub == 4) dispatch_dot_q4_q8_row_m<4>(rp, xqm + size_t(km) * nb, nb, qt, u4);
                            else if (sub == 3) dispatch_dot_q4_q8_row_m<3>(rp, xqm + size_t(km) * nb, nb, qt, u4);
                            else if (sub == 2) dispatch_dot_q4_q8_row_m<2>(rp, xqm + size_t(km) * nb, nb, qt, u4);
                            else               dispatch_dot_q4_q8_row_m<1>(rp, xqm + size_t(km) * nb, nb, qt, u4);
                            for (int j = 0; j < sub; ++j) {
                                float gv = g_tile[km + j][r - rb];
                                Y_out[size_t(m0 + km + j) * R + r] = (gv / (1.0f + fast_exp_scalar_f32(-gv))) * u4[j];
                            }
                        }
                    }
                }
            }
        });
        if (apply_fwht64 && (R % 64) == 0) fwht64_rows_inplace(Y_out, M, R, pool);
        return;
    }
#endif
    linear_forward(W_gate, X, Y_out, M, qt, pool);
    linear_forward(W_up,   X, tmp_up, M, qt, pool);
    const size_t n_act = size_t(M) * size_t(W_gate.rows);
    size_t idx = 0;
    for (; idx + 4 <= n_act; idx += 4) {
        simd_swiglu4_store(Y_out + idx, tmp_up + idx, Y_out + idx);
    }
    for (; idx < n_act; ++idx) {
        float gv = Y_out[idx];
        Y_out[idx] = (gv / (1.0f + fast_exp_scalar_f32(-gv))) * tmp_up[idx];
    }
    if (apply_fwht64 && (W_gate.rows % 64) == 0) fwht64_rows_inplace(Y_out, M, W_gate.rows, pool);
}

// Fused multi-matrix Q4 projection sharing ONE activation quantization and ONE ThreadPool barrier!
struct Q4ProjTarget {
    const TensorView *W;
    float *Y;
};

inline void linear_multi_q4_forward(
    const Q4ProjTarget *targets,
    int n_targets,
    const float *X,   // [M, C]
    int M,
    const QuantTables &qt,
    ThreadPool &pool
) {
    if (!targets || n_targets <= 0 || M <= 0) return;
#if defined(CUCKOO_SIMD_AVX2) || defined(CUCKOO_SIMD_NEON)
    bool all_q4 = (n_targets <= 4);
    int C = all_q4 ? targets[0].W->cols : 0;
    int total_R = 0;
    int offsets[4] = {};
    for (int t = 0; t < n_targets && all_q4; ++t) {
        const TensorView *W = targets[t].W;
        if (!W || !W->ptr || W->dtype != TensorDType::Q4_LUT16_G64 || W->q_axis_out || W->cols != C) {
            all_q4 = false;
            break;
        }
        offsets[t] = total_R;
        total_R += W->rows;
    }
    if (all_q4 && total_R > 0) {
        const int nb = C / 64;
        const size_t row_bytes = size_t(nb) * 34;
        thread_local std::vector<ActQ8Block64> xq_buf;
        quantize_act_q8_eo(X, M, C, xq_buf);
        const ActQ8Block64 *Xq = xq_buf.data();
#if defined(__APPLE__) && defined(CUCKOO_USE_ACCELERATE)
        if (M >= 16) {
            thread_local std::vector<float> x_mq4_f32;
            if (x_mq4_f32.size() < size_t(M) * size_t(C)) x_mq4_f32.resize(size_t(M) * size_t(C));
            unpack_act_q8_eo_f32(Xq, M, C, x_mq4_f32.data(), pool);
            for (int t = 0; t < n_targets; ++t) {
                gemm_q4_accelerate_q8exact(*targets[t].W, Xq, targets[t].Y, M, qt, pool, false, x_mq4_f32.data());
            }
            return;
        }
#endif
        pool.parallel_for(total_R, [&](int g0, int g1, int) {
            alignas(64) float out_m4[32][4];
            for (int t = 0; t < n_targets; ++t) {
                int t_start = offsets[t];
                int t_end = t_start + targets[t].W->rows;
                int s0 = std::max(g0, t_start) - t_start;
                int s1 = std::min(g1, t_end) - t_start;
                if (s0 >= s1) continue;
                const TensorView &W = *targets[t].W;
                const int R = W.rows;
                float *Y = targets[t].Y;
                if (M == 1) {
                    int r = s0;
                    for (; r + 4 <= s1; r += 4) {
                        float out4[4];
                        dispatch_dot_q4_q8_4rows_m1(
                            W.ptr + size_t(r + 0) * row_bytes, W.ptr + size_t(r + 1) * row_bytes,
                            W.ptr + size_t(r + 2) * row_bytes, W.ptr + size_t(r + 3) * row_bytes,
                            Xq, nb, qt, out4);
                        Y[r + 0] = out4[0]; Y[r + 1] = out4[1];
                        Y[r + 2] = out4[2]; Y[r + 3] = out4[3];
                    }
                    for (; r < s1; ++r) {
                        float v = 0.0f;
                        dispatch_dot_q4_q8_row_m<1>(W.ptr + size_t(r) * row_bytes, Xq, nb, qt, &v);
                        Y[r] = v;
                    }
                } else if (M <= 4) {
                    int r = s0;
                    for (; r + 4 <= s1; r += 4) {
                        const uint8_t *rp0 = W.ptr + size_t(r + 0) * row_bytes;
                        const uint8_t *rp1 = W.ptr + size_t(r + 1) * row_bytes;
                        const uint8_t *rp2 = W.ptr + size_t(r + 2) * row_bytes;
                        const uint8_t *rp3 = W.ptr + size_t(r + 3) * row_bytes;
                        alignas(32) float o4[4][4];
                        if      (M == 4) dispatch_dot_q4_q8_4rows_m<4>(rp0, rp1, rp2, rp3, Xq, nb, qt, o4);
                        else if (M == 3) dispatch_dot_q4_q8_4rows_m<3>(rp0, rp1, rp2, rp3, Xq, nb, qt, o4);
                        else             dispatch_dot_q4_q8_4rows_m<2>(rp0, rp1, rp2, rp3, Xq, nb, qt, o4);
                        for (int k = 0; k < M; ++k) {
                            float *yk = Y + size_t(k) * R + r;
                            yk[0] = o4[k][0]; yk[1] = o4[k][1];
                            yk[2] = o4[k][2]; yk[3] = o4[k][3];
                        }
                    }
                    for (; r < s1; ++r) {
                        const uint8_t *rp = W.ptr + size_t(r) * row_bytes;
                        float o4[4];
                        if      (M == 4) dispatch_dot_q4_q8_row_m<4>(rp, Xq, nb, qt, o4);
                        else if (M == 3) dispatch_dot_q4_q8_row_m<3>(rp, Xq, nb, qt, o4);
                        else             dispatch_dot_q4_q8_row_m<2>(rp, Xq, nb, qt, o4);
                        for (int k = 0; k < M; ++k) Y[size_t(k) * R + r] = o4[k];
                    }
                } else {
                    int r = s0;
                    for (; r + 4 <= s1; r += 4) {
                        const uint8_t *rp0 = W.ptr + size_t(r + 0) * row_bytes;
                        const uint8_t *rp1 = W.ptr + size_t(r + 1) * row_bytes;
                        const uint8_t *rp2 = W.ptr + size_t(r + 2) * row_bytes;
                        const uint8_t *rp3 = W.ptr + size_t(r + 3) * row_bytes;
                        for (int m0 = 0; m0 < M; m0 += 32) {
                            int mb = std::min(32, M - m0);
                            dispatch_dot_q4_q8_4rows_many(rp0, rp1, rp2, rp3, Xq + size_t(m0) * nb, mb, nb, qt, out_m4);
                            for (int k = 0; k < mb; ++k) {
                                float *yk = Y + size_t(m0 + k) * R + r;
                                yk[0] = out_m4[k][0]; yk[1] = out_m4[k][1];
                                yk[2] = out_m4[k][2]; yk[3] = out_m4[k][3];
                            }
                        }
                    }
                    for (; r < s1; ++r) {
                        const uint8_t *rp = W.ptr + size_t(r) * row_bytes;
                        for (int m0 = 0; m0 < M; m0 += 4) {
                            int mb = std::min(4, M - m0);
                            const ActQ8Block64 *xqm = Xq + size_t(m0) * nb;
                            float out4[4];
                            if      (mb == 4) dispatch_dot_q4_q8_row_m<4>(rp, xqm, nb, qt, out4);
                            else if (mb == 3) dispatch_dot_q4_q8_row_m<3>(rp, xqm, nb, qt, out4);
                            else if (mb == 2) dispatch_dot_q4_q8_row_m<2>(rp, xqm, nb, qt, out4);
                            else              dispatch_dot_q4_q8_row_m<1>(rp, xqm, nb, qt, out4);
                            for (int k = 0; k < mb; ++k) Y[size_t(m0 + k) * R + r] = out4[k];
                        }
                    }
                }
            }
        });
        return;
    }
#endif
    for (int t = 0; t < n_targets; ++t) {
        linear_forward(*targets[t].W, X, targets[t].Y, M, qt, pool);
    }
}

// SIMD-accelerated FP32 DeltaNet single-head recurrence (HD=128, exact IEEE-754 FMA, L1-resident!)
inline void deltanet_step_head_simd(
    float *Sh,             // [128, 128] FP32 state (modified in place)
    const float *qh,       // [128] (may be nullptr if output not needed, e.g. rollback replay)
    const float *kh_p,     // [128]
    const float *vh_p,     // [128]
    float g_dec,
    float beta,
    float *o_head          // [128] (may be nullptr when qh == nullptr)
) {
    alignas(64) float kv_mem[128] = {};
    alignas(64) float delta[128];
#if defined(CUCKOO_SIMD_AVX2)
    __m256 vg = _mm256_set1_ps(g_dec);
    for (int r = 0; r < 128; ++r) {
        float *Sr = Sh + r * 128;
        __m256 vk = _mm256_set1_ps(kh_p[r]);
        for (int c = 0; c < 128; c += 8) {
            __m256 sv = _mm256_mul_ps(_mm256_loadu_ps(Sr + c), vg);
            _mm256_storeu_ps(Sr + c, sv);
            _mm256_storeu_ps(kv_mem + c, _mm256_fmadd_ps(vk, sv, _mm256_loadu_ps(kv_mem + c)));
        }
    }
    __m256 vb = _mm256_set1_ps(beta);
    for (int c = 0; c < 128; c += 8) {
        _mm256_storeu_ps(delta + c, _mm256_mul_ps(vb, _mm256_sub_ps(_mm256_loadu_ps(vh_p + c), _mm256_loadu_ps(kv_mem + c))));
    }
    if (qh && o_head) {
        std::memset(o_head, 0, sizeof(float) * 128);
        for (int r = 0; r < 128; ++r) {
            float *Sr = Sh + r * 128;
            __m256 vk = _mm256_set1_ps(kh_p[r]);
            __m256 vq = _mm256_set1_ps(qh[r]);
            for (int c = 0; c < 128; c += 8) {
                __m256 sv = _mm256_fmadd_ps(vk, _mm256_loadu_ps(delta + c), _mm256_loadu_ps(Sr + c));
                _mm256_storeu_ps(Sr + c, sv);
                _mm256_storeu_ps(o_head + c, _mm256_fmadd_ps(vq, sv, _mm256_loadu_ps(o_head + c)));
            }
        }
    } else {
        for (int r = 0; r < 128; ++r) {
            float *Sr = Sh + r * 128;
            __m256 vk = _mm256_set1_ps(kh_p[r]);
            for (int c = 0; c < 128; c += 8) {
                _mm256_storeu_ps(Sr + c, _mm256_fmadd_ps(vk, _mm256_loadu_ps(delta + c), _mm256_loadu_ps(Sr + c)));
            }
        }
    }
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t vg = vdupq_n_f32(g_dec);
    for (int r = 0; r < 128; ++r) {
        float *Sr = Sh + r * 128;
        float32x4_t vk = vdupq_n_f32(kh_p[r]);
        for (int c = 0; c < 128; c += 8) {
            float32x4_t sv0 = vmulq_f32(vld1q_f32(Sr + c + 0), vg);
            float32x4_t sv1 = vmulq_f32(vld1q_f32(Sr + c + 4), vg);
            vst1q_f32(Sr + c + 0, sv0);
            vst1q_f32(Sr + c + 4, sv1);
            vst1q_f32(kv_mem + c + 0, vfmaq_f32(vld1q_f32(kv_mem + c + 0), vk, sv0));
            vst1q_f32(kv_mem + c + 4, vfmaq_f32(vld1q_f32(kv_mem + c + 4), vk, sv1));
        }
    }
    float32x4_t vb = vdupq_n_f32(beta);
    for (int c = 0; c < 128; c += 4) {
        vst1q_f32(delta + c, vmulq_f32(vb, vsubq_f32(vld1q_f32(vh_p + c), vld1q_f32(kv_mem + c))));
    }
    if (qh && o_head) {
        std::memset(o_head, 0, sizeof(float) * 128);
        for (int r = 0; r < 128; ++r) {
            float *Sr = Sh + r * 128;
            float32x4_t vk = vdupq_n_f32(kh_p[r]);
            float32x4_t vq = vdupq_n_f32(qh[r]);
            for (int c = 0; c < 128; c += 8) {
                float32x4_t sv0 = vfmaq_f32(vld1q_f32(Sr + c + 0), vk, vld1q_f32(delta + c + 0));
                float32x4_t sv1 = vfmaq_f32(vld1q_f32(Sr + c + 4), vk, vld1q_f32(delta + c + 4));
                vst1q_f32(Sr + c + 0, sv0);
                vst1q_f32(Sr + c + 4, sv1);
                vst1q_f32(o_head + c + 0, vfmaq_f32(vld1q_f32(o_head + c + 0), vq, sv0));
                vst1q_f32(o_head + c + 4, vfmaq_f32(vld1q_f32(o_head + c + 4), vq, sv1));
            }
        }
    } else {
        for (int r = 0; r < 128; ++r) {
            float *Sr = Sh + r * 128;
            float32x4_t vk = vdupq_n_f32(kh_p[r]);
            for (int c = 0; c < 128; c += 8) {
                vst1q_f32(Sr + c + 0, vfmaq_f32(vld1q_f32(Sr + c + 0), vk, vld1q_f32(delta + c + 0)));
                vst1q_f32(Sr + c + 4, vfmaq_f32(vld1q_f32(Sr + c + 4), vk, vld1q_f32(delta + c + 4)));
            }
        }
    }
#else
    for (int r = 0; r < 128; ++r) {
        float *Sr = Sh + r * 128;
        float kr = kh_p[r];
        for (int c = 0; c < 128; ++c) {
            float sv = Sr[c] * g_dec;
            Sr[c] = sv;
            kv_mem[c] += kr * sv;
        }
    }
    for (int c = 0; c < 128; ++c) delta[c] = beta * (vh_p[c] - kv_mem[c]);
    if (qh && o_head) {
        std::memset(o_head, 0, sizeof(float) * 128);
        for (int r = 0; r < 128; ++r) {
            float *Sr = Sh + r * 128;
            float kr = kh_p[r], qr = qh[r];
            for (int c = 0; c < 128; ++c) {
                float sv = Sr[c] + kr * delta[c];
                Sr[c] = sv;
                o_head[c] += qr * sv;
            }
        }
    } else {
        for (int r = 0; r < 128; ++r) {
            float *Sr = Sh + r * 128;
            float kr = kh_p[r];
            for (int c = 0; c < 128; ++c) Sr[c] += kr * delta[c];
        }
    }
#endif
}

// Single-write column-major multi-step FP32 DeltaNet (`Sh_T` = [128 cols, 128 rows]):
// Keeps each 512-byte column `Sc` hot in L1d across all `M` steps, reading `Sc` once for `(kv_c, qo_c)`
// via `o_c = g*(Sc . q) + (k . q)*delta_c` and writing `Sc` once per step (`0` ULP drift across M=1..32!).
inline void deltanet_step_colmajor_multi_simd(
    float *Sh_T,                 // [128, 128] column-major (`Sc = Sh_T + c * 128`)
    const float *const *qh_m,    // [M] pointers to 128 floats (nullptr on state-only replay)
    const float *const *kh_m,    // [M] pointers to 128 floats
    const float *const *vh_m,    // [M] pointers to 128 floats
    const float *g_m,            // [M]
    const float *beta_m,         // [M]
    int M,
    float *const *o_m            // [M] pointers to 128 floats (nullptr on state-only replay)
) {
    float qk_dot_stack[32];
    std::vector<float> qk_dot_heap;
    float *qk_dot = qk_dot_stack;
    if (qh_m && o_m) {
        if (M > 32) { qk_dot_heap.resize(size_t(M)); qk_dot = qk_dot_heap.data(); }
        for (int m = 0; m < M; ++m) {
            if (!qh_m[m]) { qk_dot[m] = 0.0f; continue; }
            const float *km = kh_m[m], *qm = qh_m[m];
#if defined(CUCKOO_SIMD_AVX2)
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (int r = 0; r < 128; r += 16) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(km + r + 0), _mm256_loadu_ps(qm + r + 0), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(km + r + 8), _mm256_loadu_ps(qm + r + 8), a1);
            }
            qk_dot[m] = hsum256_ps(_mm256_add_ps(a0, a1));
#elif defined(CUCKOO_SIMD_NEON)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (int r = 0; r < 128; r += 8) {
                a0 = vfmaq_f32(a0, vld1q_f32(km + r + 0), vld1q_f32(qm + r + 0));
                a1 = vfmaq_f32(a1, vld1q_f32(km + r + 4), vld1q_f32(qm + r + 4));
            }
            qk_dot[m] = vaddvq_f32(vaddq_f32(a0, a1));
#else
            float s = 0.0f;
            for (int r = 0; r < 128; ++r) s += km[r] * qm[r];
            qk_dot[m] = s;
#endif
        }
    }

    auto calc_delta = [](float beta_v, float vh_c, float gm_v, float ka_sum) -> float {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        float kv_c = gm_v * ka_sum;
        float diff = vh_c - kv_c;
        return beta_v * diff;
    };

#if defined(__AVX512F__) && defined(__AVX512VL__)
    for (int c = 0; c < 128; ++c) {
        float *Sc = Sh_T + size_t(c) * 128;
        for (int m = 0; m < M; ++m) {
            const float *km = kh_m[m];
            const float gm = g_m[m];
            __m512 vg = _mm512_set1_ps(gm);
            if (qh_m && o_m && qh_m[m] && o_m[m]) {
                const float *qm = qh_m[m];
                __m512 ka = _mm512_setzero_ps(), qa = _mm512_setzero_ps();
                for (int r = 0; r < 128; r += 16) {
                    __m512 s = _mm512_loadu_ps(Sc + r);
                    ka = _mm512_fmadd_ps(_mm512_loadu_ps(km + r), s, ka);
                    qa = _mm512_fmadd_ps(_mm512_loadu_ps(qm + r), s, qa);
                }
                float ka_sum = hsum256_ps(_mm256_add_ps(_mm512_castps512_ps256(ka), _mm512_extractf32x8_ps(ka, 1)));
                float qa_sum = hsum256_ps(_mm256_add_ps(_mm512_castps512_ps256(qa), _mm512_extractf32x8_ps(qa, 1)));
                float delta_c = calc_delta(beta_m[m], vh_m[m][c], gm, ka_sum);
                o_m[m][c] = gm * qa_sum + qk_dot[m] * delta_c;
                __m512 vd = _mm512_set1_ps(delta_c);
                for (int r = 0; r < 128; r += 16) {
                    _mm512_storeu_ps(Sc + r, _mm512_fmadd_ps(_mm512_loadu_ps(km + r), vd, _mm512_mul_ps(_mm512_loadu_ps(Sc + r), vg)));
                }
            } else {
                __m512 ka = _mm512_setzero_ps();
                for (int r = 0; r < 128; r += 16) {
                    ka = _mm512_fmadd_ps(_mm512_loadu_ps(km + r), _mm512_loadu_ps(Sc + r), ka);
                }
                float ka_sum = hsum256_ps(_mm256_add_ps(_mm512_castps512_ps256(ka), _mm512_extractf32x8_ps(ka, 1)));
                float delta_c = calc_delta(beta_m[m], vh_m[m][c], gm, ka_sum);
                __m512 vd = _mm512_set1_ps(delta_c);
                for (int r = 0; r < 128; r += 16) {
                    _mm512_storeu_ps(Sc + r, _mm512_fmadd_ps(_mm512_loadu_ps(km + r), vd, _mm512_mul_ps(_mm512_loadu_ps(Sc + r), vg)));
                }
            }
        }
    }
#elif defined(CUCKOO_SIMD_AVX2)
    for (int c = 0; c < 128; ++c) {
        float *Sc = Sh_T + size_t(c) * 128;
        for (int m = 0; m < M; ++m) {
            const float *km = kh_m[m];
            const float gm = g_m[m];
            __m256 vg = _mm256_set1_ps(gm);
            if (qh_m && o_m && qh_m[m] && o_m[m]) {
                const float *qm = qh_m[m];
                __m256 ka0 = _mm256_setzero_ps(), ka1 = _mm256_setzero_ps();
                __m256 qa0 = _mm256_setzero_ps(), qa1 = _mm256_setzero_ps();
                for (int r = 0; r < 128; r += 16) {
                    __m256 s0 = _mm256_loadu_ps(Sc + r + 0);
                    __m256 s1 = _mm256_loadu_ps(Sc + r + 8);
                    ka0 = _mm256_fmadd_ps(_mm256_loadu_ps(km + r + 0), s0, ka0);
                    ka1 = _mm256_fmadd_ps(_mm256_loadu_ps(km + r + 8), s1, ka1);
                    qa0 = _mm256_fmadd_ps(_mm256_loadu_ps(qm + r + 0), s0, qa0);
                    qa1 = _mm256_fmadd_ps(_mm256_loadu_ps(qm + r + 8), s1, qa1);
                }
                float delta_c = calc_delta(beta_m[m], vh_m[m][c], gm, hsum256_ps(_mm256_add_ps(ka0, ka1)));
                float qo_c = gm * hsum256_ps(_mm256_add_ps(qa0, qa1));
                o_m[m][c] = qo_c + qk_dot[m] * delta_c;
                __m256 vd = _mm256_set1_ps(delta_c);
                for (int r = 0; r < 128; r += 16) {
                    _mm256_storeu_ps(Sc + r + 0, _mm256_fmadd_ps(_mm256_loadu_ps(km + r + 0), vd, _mm256_mul_ps(_mm256_loadu_ps(Sc + r + 0), vg)));
                    _mm256_storeu_ps(Sc + r + 8, _mm256_fmadd_ps(_mm256_loadu_ps(km + r + 8), vd, _mm256_mul_ps(_mm256_loadu_ps(Sc + r + 8), vg)));
                }
            } else {
                __m256 ka0 = _mm256_setzero_ps(), ka1 = _mm256_setzero_ps();
                for (int r = 0; r < 128; r += 16) {
                    ka0 = _mm256_fmadd_ps(_mm256_loadu_ps(km + r + 0), _mm256_loadu_ps(Sc + r + 0), ka0);
                    ka1 = _mm256_fmadd_ps(_mm256_loadu_ps(km + r + 8), _mm256_loadu_ps(Sc + r + 8), ka1);
                }
                float delta_c = calc_delta(beta_m[m], vh_m[m][c], gm, hsum256_ps(_mm256_add_ps(ka0, ka1)));
                __m256 vd = _mm256_set1_ps(delta_c);
                for (int r = 0; r < 128; r += 16) {
                    _mm256_storeu_ps(Sc + r + 0, _mm256_fmadd_ps(_mm256_loadu_ps(km + r + 0), vd, _mm256_mul_ps(_mm256_loadu_ps(Sc + r + 0), vg)));
                    _mm256_storeu_ps(Sc + r + 8, _mm256_fmadd_ps(_mm256_loadu_ps(km + r + 8), vd, _mm256_mul_ps(_mm256_loadu_ps(Sc + r + 8), vg)));
                }
            }
        }
    }
#elif defined(CUCKOO_SIMD_NEON)
    for (int c = 0; c < 128; ++c) {
        float *Sc = Sh_T + size_t(c) * 128;
        for (int m = 0; m < M; ++m) {
            const float *km = kh_m[m];
            const float gm = g_m[m];
            float32x4_t vg = vdupq_n_f32(gm);
            if (qh_m && o_m && qh_m[m] && o_m[m]) {
                const float *qm = qh_m[m];
                float32x4_t ka0 = vdupq_n_f32(0.0f), ka1 = vdupq_n_f32(0.0f);
                float32x4_t qa0 = vdupq_n_f32(0.0f), qa1 = vdupq_n_f32(0.0f);
                for (int r = 0; r < 128; r += 8) {
                    float32x4_t s0 = vld1q_f32(Sc + r + 0);
                    float32x4_t s1 = vld1q_f32(Sc + r + 4);
                    ka0 = vfmaq_f32(ka0, vld1q_f32(km + r + 0), s0);
                    ka1 = vfmaq_f32(ka1, vld1q_f32(km + r + 4), s1);
                    qa0 = vfmaq_f32(qa0, vld1q_f32(qm + r + 0), s0);
                    qa1 = vfmaq_f32(qa1, vld1q_f32(qm + r + 4), s1);
                }
                float delta_c = calc_delta(beta_m[m], vh_m[m][c], gm, vaddvq_f32(vaddq_f32(ka0, ka1)));
                float qo_c = gm * vaddvq_f32(vaddq_f32(qa0, qa1));
                o_m[m][c] = qo_c + qk_dot[m] * delta_c;
                float32x4_t vd = vdupq_n_f32(delta_c);
                for (int r = 0; r < 128; r += 8) {
                    vst1q_f32(Sc + r + 0, vfmaq_f32(vmulq_f32(vld1q_f32(Sc + r + 0), vg), vld1q_f32(km + r + 0), vd));
                    vst1q_f32(Sc + r + 4, vfmaq_f32(vmulq_f32(vld1q_f32(Sc + r + 4), vg), vld1q_f32(km + r + 4), vd));
                }
            } else {
                float32x4_t ka0 = vdupq_n_f32(0.0f), ka1 = vdupq_n_f32(0.0f);
                for (int r = 0; r < 128; r += 8) {
                    ka0 = vfmaq_f32(ka0, vld1q_f32(km + r + 0), vld1q_f32(Sc + r + 0));
                    ka1 = vfmaq_f32(ka1, vld1q_f32(km + r + 4), vld1q_f32(Sc + r + 4));
                }
                float delta_c = calc_delta(beta_m[m], vh_m[m][c], gm, vaddvq_f32(vaddq_f32(ka0, ka1)));
                float32x4_t vd = vdupq_n_f32(delta_c);
                for (int r = 0; r < 128; r += 8) {
                    vst1q_f32(Sc + r + 0, vfmaq_f32(vmulq_f32(vld1q_f32(Sc + r + 0), vg), vld1q_f32(km + r + 0), vd));
                    vst1q_f32(Sc + r + 4, vfmaq_f32(vmulq_f32(vld1q_f32(Sc + r + 4), vg), vld1q_f32(km + r + 4), vd));
                }
            }
        }
    }
#else
    for (int c = 0; c < 128; ++c) {
        float *Sc = Sh_T + size_t(c) * 128;
        for (int m = 0; m < M; ++m) {
            const float *km = kh_m[m];
            const float gm = g_m[m];
            float ka = 0.0f, qa = 0.0f;
            if (qh_m && o_m && qh_m[m] && o_m[m]) {
                const float *qm = qh_m[m];
                for (int r = 0; r < 128; ++r) { ka += km[r] * Sc[r]; qa += qm[r] * Sc[r]; }
                float delta_c = calc_delta(beta_m[m], vh_m[m][c], gm, ka);
                o_m[m][c] = gm * qa + qk_dot[m] * delta_c;
                for (int r = 0; r < 128; ++r) Sc[r] = std::fmaf(km[r], delta_c, Sc[r] * gm);
            } else {
                for (int r = 0; r < 128; ++r) ka += km[r] * Sc[r];
                float delta_c = calc_delta(beta_m[m], vh_m[m][c], gm, ka);
                for (int r = 0; r < 128; ++r) Sc[r] = std::fmaf(km[r], delta_c, Sc[r] * gm);
            }
        }
    }
#endif
}

// =========================================================================
// CAT(0) Prefill SIMD Helpers (Sphere Dot, L2-Norm Copy, Residual Add)
// =========================================================================

inline float simd_dot_f32(const float *a, const float *b, int n) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    float acc = hsum256_ps(_mm256_add_ps(s0, s1));
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i +  0), vld1q_f32(b + i +  0));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i +  4), vld1q_f32(b + i +  4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i +  8), vld1q_f32(b + i +  8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float acc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
    float acc = 0.0f;
#endif
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

inline void simd_l2_normalize_copy(const float *src, float *dst, int n) {
    float ss = simd_dot_f32(src, src, n);
    float inv = 1.0f / std::sqrt(ss + 1e-12f);
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 vi = _mm256_set1_ps(inv);
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), vi));
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t vi = vdupq_n_f32(inv);
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vmulq_f32(vld1q_f32(src + i), vi));
#endif
    for (; i < n; ++i) dst[i] = src[i] * inv;
}

inline void simd_vec_add_inplace(float *dst, const float *src, int n) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2)
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
#elif defined(CUCKOO_SIMD_NEON)
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
#endif
    for (; i < n; ++i) dst[i] += src[i];
}

inline float simd_dist2_f32(const float *a, const float *b, int n) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
    }
    float acc = hsum256_ps(_mm256_add_ps(s0, s1));
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + i +  0), vld1q_f32(b + i +  0));
        float32x4_t d1 = vsubq_f32(vld1q_f32(a + i +  4), vld1q_f32(b + i +  4));
        float32x4_t d2 = vsubq_f32(vld1q_f32(a + i +  8), vld1q_f32(b + i +  8));
        float32x4_t d3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        s0 = vfmaq_f32(s0, d0, d0);
        s1 = vfmaq_f32(s1, d1, d1);
        s2 = vfmaq_f32(s2, d2, d2);
        s3 = vfmaq_f32(s3, d3, d3);
    }
    float acc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
    float acc = 0.0f;
#endif
    for (; i < n; ++i) { float d = a[i] - b[i]; acc += d * d; }
    return acc;
}

inline void simd_axpy_f32(float *dst, float alpha, const float *src, int n) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), va, vld1q_f32(src + i)));
#endif
    for (; i < n; ++i) dst[i] += alpha * src[i];
}

} // namespace cuckoo
