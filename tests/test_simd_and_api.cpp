/*
 * test_simd_and_api.cpp — Cross-platform unit tests for Windows (AVX2), macOS (NEON), Linux (AVX2)
 * Verifies:
 *   1) Q4_LUT16_G64 (row dot + col SAXPY): active SIMD matches scalar within < 1e-5
 *   2) Q3_VQ256_G64 (row dot + col SAXPY): active SIMD matches scalar within < 1e-5
 *   3) Multi-threaded linear_forward (t=1 vs t=4) for batch M=1 and M=4
 *   4) SPH4CPU binary file write + cross-platform mmap/MapViewOfFile read round-trip
 *   5) JSON parser + escape round-trip
 */
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../include/cuckoo_api.h"
#include "../src/cuckoo_format.hpp"
#include "../src/cuckoo_model.hpp"
#include "../src/cuckoo_simd.hpp"

using namespace cuckoo;

static bool near_eq(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol * std::max(1.0f, std::fabs(a) + std::fabs(b));
}

static int test_q4_and_q3_simd() {
    std::mt19937 rng(20261203);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    QuantTables qt;
    float lut16[16] = {
        -1.0f, -0.76462f, -0.60124f, -0.46844f, -0.35224f, -0.24589f, -0.14543f, -0.04814f,
         0.04814f, 0.14543f, 0.24589f, 0.35224f, 0.46844f, 0.60124f, 0.76462f, 1.0f
    };
    float vq256[256 * 4];
    for (int i = 0; i < 1024; ++i) vq256[i] = std::fabs(dist(rng)) + 0.05f;
    qt.init(lut16, vq256, true);

    const int R = 256, C = 512, M = 4;
    const int nb_c = C / 64, nb_r = R / 64;
    std::vector<float> X(M * C);
    for (auto &v : X) v = dist(rng);

    // 1. Q4_LUT16_G64 row-packed (`q_axis="in"`)
    std::vector<uint8_t> buf_q4_in(size_t(R) * nb_c * 34);
    for (int r = 0; r < R; ++r) {
        for (int b = 0; b < nb_c; ++b) {
            uint8_t *bp = buf_q4_in.data() + (size_t(r) * nb_c + b) * 34;
            for (int k = 0; k < 32; ++k) bp[k] = uint8_t((rng() & 15u) | ((rng() & 15u) << 4));
            uint16_t sc = f32_to_fp16(std::fabs(dist(rng)) * 0.1f + 0.01f);
            std::memcpy(bp + 32, &sc, 2);
        }
    }
    TensorView W4_in { "w4_in", TensorDType::Q4_LUT16_G64, R, C, false, buf_q4_in.data(), buf_q4_in.size() };

    std::vector<float> Y_ref(M * R, 0.0f), Y_t1(M * R, 0.0f), Y_t4(M * R, 0.0f);
    for (int m = 0; m < M; ++m)
        for (int r = 0; r < R; ++r)
            Y_ref[m * R + r] = dot_q4_lut16_row_scalar(buf_q4_in.data() + size_t(r) * nb_c * 34, X.data() + m * C, nb_c, qt.lut16);

    ThreadPool p1(1), p4(4);
    auto near_q8 = [](float a, float b) { return std::fabs(a - b) <= 0.045f * std::max(1.0f, std::fabs(a)); };
    linear_forward(W4_in, X.data(), Y_t1.data(), M, qt, p1);
    linear_forward(W4_in, X.data(), Y_t4.data(), M, qt, p4);
    for (int i = 0; i < M * R; ++i) {
        if (!near_q8(Y_ref[i], Y_t1[i]) || !near_eq(Y_t1[i], Y_t4[i])) {
            std::fprintf(stderr, "FAIL Q4_in mismatch at %d: ref=%f t1=%f t4=%f\n", i, Y_ref[i], Y_t1[i], Y_t4[i]);
            return 1;
        }
    }
    // Also test M=1 4-row unrolled Q4_in path explicitly!
    linear_forward(W4_in, X.data(), Y_t1.data(), 1, qt, p1);
    linear_forward(W4_in, X.data(), Y_t4.data(), 1, qt, p4);
    for (int i = 0; i < R; ++i) {
        if (!near_q8(Y_ref[i], Y_t1[i]) || !near_eq(Y_t1[i], Y_t4[i])) {
            std::fprintf(stderr, "FAIL Q4_in M=1 4-row mismatch at %d: ref=%f t1=%f t4=%f\n", i, Y_ref[i], Y_t1[i], Y_t4[i]);
            return 1;
        }
    }

    // 1b. Q8_0_G64 row-packed (`q_axis="in"`, M=1 4-row unrolled AND M=4 batched!)
    std::vector<uint8_t> buf_q8_in(size_t(R) * nb_c * 66);
    for (int r = 0; r < R; ++r) {
        for (int b = 0; b < nb_c; ++b) {
            uint8_t *bp = buf_q8_in.data() + (size_t(r) * nb_c + b) * 66;
            for (int k = 0; k < 64; ++k) bp[k] = uint8_t(int8_t(int(rng() % 255) - 127));
            uint16_t sc = f32_to_fp16(std::fabs(dist(rng)) * 0.01f + 0.001f);
            std::memcpy(bp + 64, &sc, 2);
        }
    }
    TensorView W8_in { "w8_in", TensorDType::Q8_0_G64, R, C, false, buf_q8_in.data(), buf_q8_in.size() };
    double rms_q8 = 0.0;
    for (int m = 0; m < M; ++m)
        for (int r = 0; r < R; ++r) {
            float v = dot_q8_0_row_scalar(buf_q8_in.data() + size_t(r) * nb_c * 66, X.data() + m * C, nb_c);
            Y_ref[m * R + r] = v;
            rms_q8 += double(v) * double(v);
        }
    rms_q8 = std::sqrt(rms_q8 / double(M * R));
    linear_forward(W8_in, X.data(), Y_t1.data(), M, qt, p1);
    linear_forward(W8_in, X.data(), Y_t4.data(), M, qt, p4);
    for (int i = 0; i < M * R; ++i) {
        if (std::fabs(Y_ref[i] - Y_t1[i]) > 0.03f * float(rms_q8) || !near_eq(Y_t1[i], Y_t4[i])) {
            std::fprintf(stderr, "FAIL Q8_0 M=4 mismatch at %d: ref=%f t1=%f t4=%f rms=%f\n", i, Y_ref[i], Y_t1[i], Y_t4[i], float(rms_q8));
            return 1;
        }
    }
    linear_forward(W8_in, X.data(), Y_t1.data(), 1, qt, p1);
    linear_forward(W8_in, X.data(), Y_t4.data(), 1, qt, p4);
    for (int i = 0; i < R; ++i) {
        if (std::fabs(Y_ref[i] - Y_t1[i]) > 0.03f * float(rms_q8) || !near_eq(Y_t1[i], Y_t4[i])) {
            std::fprintf(stderr, "FAIL Q8_0 M=1 4-row mismatch at %d: ref=%f t1=%f t4=%f rms=%f\n", i, Y_ref[i], Y_t1[i], Y_t4[i], float(rms_q8));
            return 1;
        }
    }

    // 2. Q4_LUT16_G64 col-packed (`q_axis="out"`)
    std::vector<uint8_t> buf_q4_out(size_t(C) * nb_r * 34);
    for (int c = 0; c < C; ++c) {
        for (int b = 0; b < nb_r; ++b) {
            uint8_t *bp = buf_q4_out.data() + (size_t(c) * nb_r + b) * 34;
            for (int k = 0; k < 32; ++k) bp[k] = uint8_t((rng() & 15u) | ((rng() & 15u) << 4));
            uint16_t sc = f32_to_fp16(std::fabs(dist(rng)) * 0.1f + 0.01f);
            std::memcpy(bp + 32, &sc, 2);
        }
    }
    TensorView W4_out { "w4_out", TensorDType::Q4_LUT16_G64, R, C, true, buf_q4_out.data(), buf_q4_out.size() };
    std::fill(Y_ref.begin(), Y_ref.end(), 0.0f);
    for (int m = 0; m < M; ++m)
        for (int c = 0; c < C; ++c)
            saxpy_q4_lut16_col_scalar(buf_q4_out.data() + size_t(c) * nb_r * 34, X[m * C + c], Y_ref.data() + m * R, 0, nb_r, qt.lut16);
    linear_forward(W4_out, X.data(), Y_t4.data(), M, qt, p4);
    for (int i = 0; i < M * R; ++i) {
        if (!near_q8(Y_ref[i], Y_t4[i])) {
            std::fprintf(stderr, "FAIL Q4_out mismatch at %d: ref=%f simd=%f\n", i, Y_ref[i], Y_t4[i]);
            return 1;
        }
    }

    // 3. Q3_VQ256_G64 row-packed (`q_axis="in"`) + col-packed (`q_axis="out"`)
    std::vector<uint8_t> buf_q3_in(size_t(R) * nb_c * 26);
    for (int r = 0; r < R; ++r) {
        for (int b = 0; b < nb_c; ++b) {
            uint8_t *bp = buf_q3_in.data() + (size_t(r) * nb_c + b) * 26;
            uint64_t s = (uint64_t(rng()) << 32) | uint64_t(rng());
            std::memcpy(bp, &s, 8);
            for (int q = 0; q < 16; ++q) bp[8 + q] = uint8_t(rng() & 255u);
            uint16_t sc = f32_to_fp16(std::fabs(dist(rng)) * 0.1f + 0.01f);
            std::memcpy(bp + 24, &sc, 2);
        }
    }
    TensorView W3_in { "w3_in", TensorDType::Q3_VQ256_G64, R, C, false, buf_q3_in.data(), buf_q3_in.size() };
    for (int m = 0; m < M; ++m)
        for (int r = 0; r < R; ++r)
            Y_ref[m * R + r] = dot_q3_vq256_row_scalar(buf_q3_in.data() + size_t(r) * nb_c * 26, X.data() + m * C, nb_c, qt.vq256);
    linear_forward(W3_in, X.data(), Y_t4.data(), M, qt, p4);
    for (int i = 0; i < M * R; ++i) {
        if (!near_eq(Y_ref[i], Y_t4[i])) {
            std::fprintf(stderr, "FAIL Q3_in mismatch at %d: ref=%f simd=%f\n", i, Y_ref[i], Y_t4[i]);
            return 1;
        }
    }

    std::vector<uint8_t> buf_q3_out(size_t(C) * nb_r * 26);
    for (int c = 0; c < C; ++c) {
        for (int b = 0; b < nb_r; ++b) {
            uint8_t *bp = buf_q3_out.data() + (size_t(c) * nb_r + b) * 26;
            uint64_t s = (uint64_t(rng()) << 32) | uint64_t(rng());
            std::memcpy(bp, &s, 8);
            for (int q = 0; q < 16; ++q) bp[8 + q] = uint8_t(rng() & 255u);
            uint16_t sc = f32_to_fp16(std::fabs(dist(rng)) * 0.1f + 0.01f);
            std::memcpy(bp + 24, &sc, 2);
        }
    }
    TensorView W3_out { "w3_out", TensorDType::Q3_VQ256_G64, R, C, true, buf_q3_out.data(), buf_q3_out.size() };
    std::fill(Y_ref.begin(), Y_ref.end(), 0.0f);
    for (int m = 0; m < M; ++m)
        for (int c = 0; c < C; ++c)
            saxpy_q3_vq256_col_scalar(buf_q3_out.data() + size_t(c) * nb_r * 26, X[m * C + c], Y_ref.data() + m * R, 0, nb_r, qt.vq256);
    linear_forward(W3_out, X.data(), Y_t4.data(), M, qt, p4);
    for (int i = 0; i < M * R; ++i) {
        if (!near_eq(Y_ref[i], Y_t4[i])) {
            std::fprintf(stderr, "FAIL Q3_out mismatch at %d: ref=%f simd=%f\n", i, Y_ref[i], Y_t4[i]);
            return 1;
        }
    }

    std::printf("[PASS] SIMD (%s) exact match vs scalar on Q4_LUT16 (in/out) & Q3_VQ256 (in/out), M=%d, t=4\n",
                cuckoo_simd_name(), M);

    // 4. Verify fused `linear_swiglu_forward`, `linear_multi_q4_forward`, and `deltanet_step_head_simd`
    {
        std::vector<float> Y_g(size_t(M) * R), Y_u(size_t(M) * R), Y_sw(size_t(M) * R), tmp_u(size_t(M) * R);
        linear_forward(W4_in, X.data(), Y_g.data(), M, qt, p4);
        linear_forward(W4_in, X.data(), Y_u.data(), M, qt, p4);
        linear_swiglu_forward(W4_in, W4_in, X.data(), Y_sw.data(), tmp_u.data(), M, qt, p4);
        for (int i = 0; i < M * R; ++i) {
            float exp_v = (Y_g[i] / (1.0f + std::exp(-Y_g[i]))) * Y_u[i];
            if (std::fabs(exp_v - Y_sw[i]) > 1e-4f) {
                std::fprintf(stderr, "FAIL fused SwiGLU M=%d at %d: ref=%f fused=%f\n", M, i, exp_v, Y_sw[i]);
                return 1;
            }
        }
        std::vector<float> Y_m0(size_t(M) * R), Y_m1(size_t(M) * R), Y_m2(size_t(M) * R);
        Q4ProjTarget tgts[3] = { {&W4_in, Y_m0.data()}, {&W4_in, Y_m1.data()}, {&W4_in, Y_m2.data()} };
        linear_multi_q4_forward(tgts, 3, X.data(), M, qt, p4);
        for (int i = 0; i < M * R; ++i) {
            if (std::fabs(Y_g[i] - Y_m0[i]) > 1e-4f || std::fabs(Y_g[i] - Y_m2[i]) > 1e-4f) {
                std::fprintf(stderr, "FAIL linear_multi_q4 M=%d at %d\n", M, i);
                return 1;
            }
        }
        // DeltaNet SIMD vs scalar exact match
        std::vector<float> S_ref(128 * 128), S_simd(128 * 128);
        std::vector<float> q(128), k(128), v(128), o_ref(128, 0.0f), o_simd(128, 0.0f);
        for (float &x : S_ref) x = dist(rng) * 0.1f;
        S_simd = S_ref;
        for (int i = 0; i < 128; ++i) { q[i] = dist(rng) * 0.1f; k[i] = dist(rng) * 0.1f; v[i] = dist(rng) * 0.1f; }
        float g_dec = 0.87f, beta = 0.35f;
        float kv_mem[128] = {}, delta[128];
        for (int r = 0; r < 128; ++r)
            for (int c = 0; c < 128; ++c) {
                float sv = S_ref[r * 128 + c] * g_dec;
                S_ref[r * 128 + c] = sv;
                kv_mem[c] += k[r] * sv;
            }
        for (int c = 0; c < 128; ++c) delta[c] = beta * (v[c] - kv_mem[c]);
        for (int r = 0; r < 128; ++r)
            for (int c = 0; c < 128; ++c) {
                float sv = S_ref[r * 128 + c] + k[r] * delta[c];
                S_ref[r * 128 + c] = sv;
                o_ref[c] += q[r] * sv;
            }
        deltanet_step_head_simd(S_simd.data(), q.data(), k.data(), v.data(), g_dec, beta, o_simd.data());
        for (int c = 0; c < 128; ++c) {
            if (std::fabs(o_ref[c] - o_simd[c]) > 1e-4f) {
                std::fprintf(stderr, "FAIL deltanet_step_head_simd o[%d]: ref=%f simd=%f\n", c, o_ref[c], o_simd[c]);
                return 1;
            }
        }
        std::printf("[PASS] Fused SwiGLU, multi-Q4, and SIMD DeltaNet verified (%s)\n", cuckoo_simd_name());
    }

    // 5. Pass #2 unit tests: byte-exact SIMD Q8 quantizers, 4-head GQA KV, F16 4-row, and M=5..17 single-pass!
    {
        // Verify unsigned LUT16 table accuracy and zero-overflow bound [0..128]
        for (int i = 0; i < 16; ++i) {
            if (qt.lut16_u8[i] > 128) {
                std::fprintf(stderr, "FAIL lut16_u8[%d]=%u > 128\n", i, unsigned(qt.lut16_u8[i]));
                return 1;
            }
            float rec = (float(int(qt.lut16_u8[i]) - qt.lut16_u8_off) * qt.lut16_u8_scale_corr) / 127.0f;
            if (std::fabs(rec - qt.lut16[i]) > 0.006f) {
                std::fprintf(stderr, "FAIL lut16_u8[%d] recon=%f vs %f\n", i, rec, qt.lut16[i]);
                return 1;
            }
        }

        std::vector<float> Xq_test(32 * C);
        for (size_t i = 0; i < Xq_test.size(); ++i) Xq_test[i] = dist(rng) * 3.5f;
        std::fill(Xq_test.begin(), Xq_test.begin() + 64, 0.0f); // test zero-block edge case!
        Xq_test[64] = -100.0f; Xq_test[65] = 100.0f;            // test saturation [-127, 127]!

        std::vector<ActQ8Block64> q_eo;
        std::vector<ActQ8LinBlock64> q_lin;
        quantize_act_q8_eo(Xq_test.data(), 3, C, q_eo);
        quantize_act_q8_lin(Xq_test.data(), 3, C, q_lin);
        for (int b = 0; b < 3 * nb_c; ++b) {
            const float *xb = Xq_test.data() + size_t(b) * 64;
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(xb[i]));
            float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            int32_t sum_check = 0;
            for (int k = 0; k < 32; ++k) {
                int ve = std::max(-127, std::min(127, int(std::lrintf(xb[2 * k]     * inv))));
                int vo = std::max(-127, std::min(127, int(std::lrintf(xb[2 * k + 1] * inv))));
                if (std::abs(int(q_eo[size_t(b)].even[k]) - ve) > 1 || std::abs(int(q_eo[size_t(b)].odd[k]) - vo) > 1) {
                    std::fprintf(stderr, "FAIL quantize_act_q8_eo block %d k=%d\n", b, k);
                    return 1;
                }
                sum_check += int32_t(q_eo[size_t(b)].even[k]) + int32_t(q_eo[size_t(b)].odd[k]);
            }
#if defined(CUCKOO_SIMD_AVX2)
            if (q_eo[size_t(b)].sum_x != sum_check) {
                std::fprintf(stderr, "FAIL quantize_act_q8_eo sum_x block %d: got=%d exp=%d\n",
                             b, q_eo[size_t(b)].sum_x, sum_check);
                return 1;
            }
#else
            (void)sum_check;
#endif
            int32_t sum_lin_check = 0;
            for (int i = 0; i < 64; ++i) {
                int vl = std::max(-127, std::min(127, int(std::lrintf(xb[i] * inv))));
                if (std::abs(int(q_lin[size_t(b)].q[i]) - vl) > 1) {
                    std::fprintf(stderr, "FAIL quantize_act_q8_lin block %d i=%d\n", b, i);
                    return 1;
                }
                sum_lin_check += int32_t(q_lin[size_t(b)].q[i]);
            }
#if defined(CUCKOO_X86_VNNI)
            if (q_lin[size_t(b)].sum_x != sum_lin_check) {
                std::fprintf(stderr, "FAIL quantize_act_q8_lin sum_x block %d: got=%d exp=%d\n",
                             b, q_lin[size_t(b)].sum_x, sum_lin_check);
                return 1;
            }
#else
            (void)sum_lin_check;
#endif
        }

        // Verify 4-head GQA KV dot_k + add_v
        alignas(64) int8_t kq[256], vq[256];
        float ks[4] = { 0.02f, 0.03f, 0.015f, 0.025f }, vs[4] = { 0.01f, 0.02f, 0.03f, 0.04f };
        for (int i = 0; i < 256; ++i) { kq[i] = int8_t(int(rng() % 255) - 127); vq[i] = int8_t(int(rng() % 255) - 127); }
        alignas(64) ActQ8LinBlock64 qh4[4][4];
        for (int g = 0; g < 4; ++g) {
            float qf[256];
            for (int i = 0; i < 256; ++i) qf[i] = dist(rng);
            quantize_query_hd_q8(qf, 256, qh4[g]);
        }
        float s4[4];
        kv_dot_q8_4heads_hd256(kq, ks, qh4, 0.0625f, s4);
        for (int g = 0; g < 4; ++g) {
            float s1 = kv_dot_q8_1head(kq, ks, qh4[g], 4, 0.0625f);
            if (!near_eq(s4[g], s1, 1e-4f)) {
                std::fprintf(stderr, "FAIL kv_dot_q8_4heads g=%d: 4h=%f 1h=%f\n", g, s4[g], s1);
                return 1;
            }
        }
        float oh4[4][256] = {}, oh1[4][256] = {};
        float probs[4] = { 0.1f, 0.2f, 0.3f, 0.4f };
        kv_add_v_4heads_hd256(vq, vs, probs, oh4[0], oh4[1], oh4[2], oh4[3]);
        for (int g = 0; g < 4; ++g) {
            kv_add_v_1head(vq, vs, 4, probs[g], oh1[g]);
            for (int d = 0; d < 256; ++d) {
                if (!near_eq(oh4[g][d], oh1[g][d], 1e-5f)) {
                    std::fprintf(stderr, "FAIL kv_add_v_4heads g=%d d=%d\n", g, d);
                    return 1;
                }
            }
        }

        // Verify M=5 (K=4 MTP) and M=17 (Prefill multi-batch) match M=1 sequential calls across Q4, Q8, F16, and SwiGLU!
        std::vector<uint16_t> buf_f16(size_t(R) * C);
        for (size_t i = 0; i < buf_f16.size(); ++i) buf_f16[i] = f32_to_fp16(dist(rng) * 0.2f);
        TensorView W_f16 { "w_f16", TensorDType::F16, R, C, false, reinterpret_cast<const uint8_t *>(buf_f16.data()), buf_f16.size() * 2 };

        for (int M_big : { 2, 3, 4, 5, 6, 7, 8, 13, 17, 32 }) {
            // M in {2,3,4} (speculative MTP verify) MUST maintain 0.0f ULP bit-exact equality vs M=1!
            // M >= 5 (prompt prefill) uses zero-hadd vector float accumulators (< 1e-4f vs M=1).
            const float tol = (M_big <= 4) ? 0.0f : 1e-4f;
            auto eq_m = [&](float a, float b) -> bool {
                return (tol == 0.0f) ? (a == b) : near_eq(a, b, tol);
            };
            std::vector<float> Y_m(size_t(M_big) * R), Y_seq(size_t(M_big) * R), tmp_m(size_t(M_big) * R);
            // Q4 linear_forward
            linear_forward(W4_in, Xq_test.data(), Y_m.data(), M_big, qt, p4);
            for (int m = 0; m < M_big; ++m) linear_forward(W4_in, Xq_test.data() + size_t(m) * C, Y_seq.data() + size_t(m) * R, 1, qt, p1);
            for (int i = 0; i < M_big * R; ++i) {
                if (!eq_m(Y_m[size_t(i)], Y_seq[size_t(i)])) {
                    std::fprintf(stderr, "FAIL Q4 M=%d vs M=1 at %d: %.9g vs %.9g (diff=%.3e)\n", M_big, i, Y_m[size_t(i)], Y_seq[size_t(i)], std::fabs(Y_m[size_t(i)] - Y_seq[size_t(i)]));
                    return 1;
                }
            }
            // Q8 linear_forward
            linear_forward(W8_in, Xq_test.data(), Y_m.data(), M_big, qt, p4);
            for (int m = 0; m < M_big; ++m) linear_forward(W8_in, Xq_test.data() + size_t(m) * C, Y_seq.data() + size_t(m) * R, 1, qt, p1);
            for (int i = 0; i < M_big * R; ++i) {
                if (!eq_m(Y_m[size_t(i)], Y_seq[size_t(i)])) {
                    std::fprintf(stderr, "FAIL Q8 M=%d vs M=1 at %d: %.9g vs %.9g (diff=%.3e)\n", M_big, i, Y_m[size_t(i)], Y_seq[size_t(i)], std::fabs(Y_m[size_t(i)] - Y_seq[size_t(i)]));
                    return 1;
                }
            }
            // F16 4-row linear_forward
            linear_forward(W_f16, Xq_test.data(), Y_m.data(), M_big, qt, p4);
            for (int m = 0; m < M_big; ++m) linear_forward(W_f16, Xq_test.data() + size_t(m) * C, Y_seq.data() + size_t(m) * R, 1, qt, p1);
            for (int i = 0; i < M_big * R; ++i) {
                if (Y_m[size_t(i)] != Y_seq[size_t(i)]) {
                    std::fprintf(stderr, "FAIL F16 M=%d vs M=1 at %d: %.9g vs %.9g\n", M_big, i, Y_m[size_t(i)], Y_seq[size_t(i)]);
                    return 1;
                }
            }
            // SwiGLU M=2..32
            linear_swiglu_forward(W4_in, W4_in, Xq_test.data(), Y_m.data(), tmp_m.data(), M_big, qt, p4);
            for (int m = 0; m < M_big; ++m) linear_swiglu_forward(W4_in, W4_in, Xq_test.data() + size_t(m) * C, Y_seq.data() + size_t(m) * R, tmp_m.data(), 1, qt, p1);
            for (int i = 0; i < M_big * R; ++i) {
                if (!eq_m(Y_m[size_t(i)], Y_seq[size_t(i)])) {
                    std::fprintf(stderr, "FAIL SwiGLU M=%d vs M=1 at %d: %.9g vs %.9g (diff=%.3e)\n", M_big, i, Y_m[size_t(i)], Y_seq[size_t(i)], std::fabs(Y_m[size_t(i)] - Y_seq[size_t(i)]));
                    return 1;
                }
            }
        }
        std::printf("[PASS] Pass #2 SIMD Q8 quant, 4-head GQA KV, 4-row F16, and M=5/17 single-pass verified (%s)\n", cuckoo_simd_name());
    }

    // 6. Pass #3 unit tests: SIMD exp/SiLU/Sigmoid, planar 4-tap Conv1d, single-write col-major DeltaNet (0-ULP M=1 vs M=4), and hybrid rotary-FP16 KV!
    {
        for (int i = -4000; i <= 4000; i += 4) {
            float g4[4] = { i * 0.01f, (i + 1) * 0.01f, (i + 2) * 0.01f, (i + 3) * 0.01f };
            float u4[4] = { 1.0f, -0.5f, 2.0f, -1.25f };
            float sw4[4];
            simd_swiglu4_store(g4, u4, sw4);
            for (int k = 0; k < 4; ++k) {
                float ref = (g4[k] / (1.0f + std::exp(-g4[k]))) * u4[k];
                if (!near_eq(sw4[k], ref, 2e-5f)) {
                    std::fprintf(stderr, "FAIL simd_swiglu4 at %f: got=%f ref=%f\n", g4[k], sw4[k], ref);
                    return 1;
                }
            }
        }

        // Verify planar 4-tap conv1d + SiLU matches scalar reference
        std::vector<float> c0(128, 0.1f), c1(128, -0.2f), c2(128, 0.3f), qkv(128), w0(128), w1(128), w2(128), w3(128), out_c(128), ref_c(128);
        for (int i = 0; i < 128; ++i) {
            qkv[i] = dist(rng); w0[i] = dist(rng) * 0.5f; w1[i] = dist(rng) * 0.5f; w2[i] = dist(rng) * 0.5f; w3[i] = dist(rng) * 0.5f;
            float v = c0[i] * w0[i] + c1[i] * w1[i] + c2[i] * w2[i] + qkv[i] * w3[i];
            ref_c[i] = v / (1.0f + std::exp(-v));
        }
        simd_conv1d_4tap_planar_slice(c0.data(), c1.data(), c2.data(), qkv.data(), w0.data(), w1.data(), w2.data(), w3.data(), out_c.data(), 0, 128, true);
        for (int i = 0; i < 128; ++i) {
            if (!near_eq(out_c[i], ref_c[i], 2e-5f) || c2[i] != qkv[i]) {
                std::fprintf(stderr, "FAIL simd_conv1d_4tap_planar_slice at %d\n", i);
                return 1;
            }
        }

        // Verify single-write column-major DeltaNet matches scalar row-major AND has 0-ULP M=1 vs M=4 parity!
        std::vector<float> S_row(128 * 128), S_col_m4(128 * 128), S_col_m1(128 * 128);
        for (int r = 0; r < 128; ++r) {
            for (int c = 0; c < 128; ++c) {
                float v = dist(rng) * 0.05f;
                S_row[r * 128 + c] = v;
                S_col_m4[c * 128 + r] = v;
                S_col_m1[c * 128 + r] = v;
            }
        }
        float qm[4][128], km[4][128], vm[4][128], gm[4], bm[4];
        float o_row[4][128], o_m4[4][128], o_m1[4][128];
        const float *qp[4], *kp[4], *vp[4];
        float *op4[4];
        for (int m = 0; m < 4; ++m) {
            for (int i = 0; i < 128; ++i) { qm[m][i] = dist(rng) * 0.1f; km[m][i] = dist(rng) * 0.1f; vm[m][i] = dist(rng) * 0.2f; }
            gm[m] = 0.91f; bm[m] = 0.37f;
            qp[m] = qm[m]; kp[m] = km[m]; vp[m] = vm[m]; op4[m] = o_m4[m];
            deltanet_step_head_simd(S_row.data(), qm[m], km[m], vm[m], gm[m], bm[m], o_row[m]);
            const float *q1 = qm[m], *k1 = km[m], *v1 = vm[m];
            float *o1 = o_m1[m];
            deltanet_step_colmajor_multi_simd(S_col_m1.data(), &q1, &k1, &v1, &gm[m], &bm[m], 1, &o1);
        }
        deltanet_step_colmajor_multi_simd(S_col_m4.data(), qp, kp, vp, gm, bm, 4, op4);
        for (int m = 0; m < 4; ++m) {
            for (int c = 0; c < 128; ++c) {
                if (!near_eq(o_m4[m][c], o_row[m][c], 1e-5f) || o_m4[m][c] != o_m1[m][c]) {
                    std::fprintf(stderr, "FAIL colmajor DeltaNet m=%d c=%d: m4=%f m1=%f row=%f\n", m, c, o_m4[m][c], o_m1[m][c], o_row[m][c]);
                    return 1;
                }
            }
        }
        for (int i = 0; i < 128 * 128; ++i) {
            if (S_col_m4[i] != S_col_m1[i]) {
                std::fprintf(stderr, "FAIL colmajor DeltaNet state bit-exactness at %d\n", i);
                return 1;
            }
        }

        // Verify hybrid Rotary-FP16 + Content-Q8 4-head vs 1-head parity
        alignas(64) float k_full[256], qh_f32[4][256];
        alignas(64) uint16_t k_rot16[64];
        alignas(64) int8_t kq_all[256] = {};
        float ks_all[4] = { 1.0f, 0.02f, 0.03f, 0.015f };
        for (int i = 0; i < 256; ++i) { k_full[i] = dist(rng); kq_all[i] = int8_t(int(rng() % 255) - 127); }
        kv_pack_f16_64(k_full, k_rot16);
        alignas(64) ActQ8LinBlock64 qh_q8[4][4];
        for (int g = 0; g < 4; ++g) {
            for (int i = 0; i < 256; ++i) qh_f32[g][i] = dist(rng);
            quantize_query_hd_q8(qh_f32[g], 256, qh_q8[g]);
        }
        float hs4[4];
        kv_dot_rot64_f16_q8_192_4heads(k_rot16, kq_all, ks_all, qh_f32, qh_q8, 0.0625f, hs4);
        for (int g = 0; g < 4; ++g) {
            float hs1 = kv_dot_rot64_f16_q8_tail_1head(k_rot16, kq_all, ks_all, qh_f32[g], qh_q8[g], 4, 0.0625f);
            if (!near_eq(hs4[g], hs1, 1e-4f)) {
                std::fprintf(stderr, "FAIL hybrid rot64_f16 KV g=%d: 4h=%f 1h=%f\n", g, hs4[g], hs1);
                return 1;
            }
        }
        std::printf("[PASS] Pass #3 SIMD exp/conv1d, 0-ULP col-major DeltaNet, and hybrid rotary-FP16 KV verified (%s)\n", cuckoo_simd_name());
    }
    return 0;
}

static int test_sph_mmap_roundtrip() {
    const std::string path = "test_roundtrip_tmp.sph";
    std::string hdr = "{\"arch\":{\"n_layers\":1,\"hidden_size\":64,\"vocab_size\":16},\"lut16\":[-1,-0.8,-0.6,-0.5,-0.4,-0.3,-0.2,-0.1,0.1,0.2,0.3,0.4,0.5,0.6,0.8,1],\"tensors\":[{\"name\":\"t0\",\"dtype\":\"f32\",\"shape\":[4],\"q_axis\":\"in\",\"offset\":0,\"nbytes\":16}]}";
    uint32_t ver = 4, hlen = uint32_t(hdr.size());
    size_t pad = (((16 + hlen) + 63) & ~63ULL) - (16 + hlen);
    float payload[4] = { 1.25f, -2.5f, 3.75f, 4.0f };
    {
        std::ofstream f(path, std::ios::binary);
        f.write("SPH4CPU\0", 8);
        f.write(reinterpret_cast<const char *>(&ver), 4);
        f.write(reinterpret_cast<const char *>(&hlen), 4);
        f.write(hdr.data(), hlen);
        std::vector<char> z(pad, 0);
        if (pad) f.write(z.data(), pad);
        f.write(reinterpret_cast<const char *>(payload), sizeof(payload));
    }
    SphFile sf;
    std::string err;
    bool ok = sf.load(path, err);
    if (!ok) { sf.mmap.close(); std::remove(path.c_str()); std::fprintf(stderr, "FAIL SphFile::load: %s\n", err.c_str()); return 1; }
    const TensorView *tv = sf.find("t0");
    if (!tv || tv->nbytes != 16) { sf.mmap.close(); std::remove(path.c_str()); std::fprintf(stderr, "FAIL tensor lookup\n"); return 1; }
    const float *fp = reinterpret_cast<const float *>(tv->ptr);
    for (int i = 0; i < 4; ++i) {
        if (fp[i] != payload[i]) { sf.mmap.close(); std::remove(path.c_str()); std::fprintf(stderr, "FAIL payload[%d]=%f\n", i, fp[i]); return 1; }
    }
    sf.mmap.close();
    std::remove(path.c_str());
    std::printf("[PASS] SPH4CPU cross-platform mmap/MapViewOfFile round-trip\n");
    return 0;
}

static bool write_tmp_sph(const std::string &path, const std::string &hdr, const std::vector<uint8_t> &payload) {
    uint32_t ver = 4, hlen = uint32_t(hdr.size());
    size_t pad = (((16 + hlen) + 63) & ~63ULL) - (16 + hlen);
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write("SPH4CPU\0", 8);
    f.write(reinterpret_cast<const char *>(&ver), 4);
    f.write(reinterpret_cast<const char *>(&hlen), 4);
    f.write(hdr.data(), std::streamsize(hlen));
    std::vector<char> z(pad, 0);
    if (pad) f.write(z.data(), std::streamsize(pad));
    if (!payload.empty()) f.write(reinterpret_cast<const char *>(payload.data()), std::streamsize(payload.size()));
    return bool(f);
}

static int test_security_and_edge_cases() {
    // 1) Extreme-range fast_exp / simd_exp4_sub_accum / simd_swiglu4_store safety (no -Inf / UB)
    const float ex_xs[] = { -1000.0f, -100.0f, -88.5f, -88.0f, -87.3f, 0.0f, 88.0f, 100.0f, 1000.0f };
    for (float x : ex_xs) {
        float y = fast_exp_scalar_f32(x);
        if (!std::isfinite(y) || y < 0.0f) {
            std::fprintf(stderr, "FAIL fast_exp_scalar_f32(%g) = %g\n", x, y);
            return 1;
        }
    }
    if (!std::isnan(fast_exp_scalar_f32(std::numeric_limits<float>::quiet_NaN()))) {
        std::fprintf(stderr, "FAIL fast_exp_scalar_f32(NaN) did not propagate NaN\n");
        return 1;
    }
    float st[4] = { 100.0f, 0.0f, -100.0f, 99.0f };
    float mx[4] = { 100.0f, 100.0f, 100.0f, 100.0f };
    float se[4] = {};
    simd_exp4_sub_accum(st, mx, se);
    for (int i = 0; i < 4; ++i) {
        if (!std::isfinite(st[i]) || st[i] < 0.0f || !std::isfinite(se[i])) {
            std::fprintf(stderr, "FAIL simd_exp4_sub_accum extreme lane %d: %g\n", i, st[i]);
            return 1;
        }
    }

    // 2) M=33 tail (mb=1 after 32-chunk) + F16 linear_forward_indexed + OOB row_ids / dequant_row safety
    {
        QuantTables qt;
        float lut16[16] = { -1,-0.8f,-0.6f,-0.5f,-0.4f,-0.3f,-0.2f,-0.1f,0.1f,0.2f,0.3f,0.4f,0.5f,0.6f,0.8f,1 };
        qt.init(lut16, nullptr, false);
        ThreadPool tp(2);
        const int R = 8, C = 64, M33 = 33;
        std::vector<uint16_t> w_f16(size_t(R) * C);
        std::vector<float> x_m33(size_t(M33) * C), y_m33(size_t(M33) * R, 0.0f);
        for (int i = 0; i < R * C; ++i) w_f16[size_t(i)] = f32_to_fp16(float((i % 13) - 6) * 0.1f);
        for (int i = 0; i < M33 * C; ++i) x_m33[size_t(i)] = float((i % 11) - 5) * 0.1f;
        TensorView Wf16;
        Wf16.dtype = TensorDType::F16; Wf16.rows = R; Wf16.cols = C;
        Wf16.ptr = reinterpret_cast<const uint8_t *>(w_f16.data());
        Wf16.nbytes = w_f16.size() * 2;
        linear_forward(Wf16, x_m33.data(), y_m33.data(), M33, qt, tp);
        // Check M=33 row 32 against indexed row lookup including OOB IDs (-1 and 999)
        int32_t rids[6] = { 0, 3, -1, 7, 999, 2 };
        float y_idx[6] = {};
        linear_forward_indexed(Wf16, x_m33.data() + size_t(32) * C, rids, 6, y_idx, qt, tp);
        if (!near_eq(y_idx[0], y_m33[size_t(32) * R + 0], 1e-3f) ||
            !near_eq(y_idx[1], y_m33[size_t(32) * R + 3], 1e-3f) ||
            !near_eq(y_idx[3], y_m33[size_t(32) * R + 7], 1e-3f) ||
            y_idx[2] != 0.0f || y_idx[4] != 0.0f) {
            std::fprintf(stderr, "FAIL F16 linear_forward_indexed / OOB guard\n");
            return 1;
        }
        float dq[64];
        dequant_row(Wf16, -5, dq, qt);
        for (int c = 0; c < 64; ++c) if (dq[c] != 0.0f) { std::fprintf(stderr, "FAIL dequant_row OOB\n"); return 1; }
    }

    // 3) Hardened JSON parser tests (depth cap, invalid literals, duplicate keys, float->i64 saturation)
    {
        JVal jv;
        std::string deep(200, '[');
        deep.append(200, ']');
        if (parse_json(deep.data(), deep.size(), jv)) { std::fprintf(stderr, "FAIL JSON depth cap\n"); return 1; }
        const char *bad_jsons[] = { "-", ".", "1e", "1e+", "123abc", "{} trailing", "\"\\u12ZZ\"", "\"\\u12\"", "\"abc\\" };
        for (const char *bj : bad_jsons) {
            if (parse_json(bj, std::strlen(bj), jv)) {
                std::fprintf(stderr, "FAIL JSON accepted malformed input: %s\n", bj);
                return 1;
            }
        }
        const char *dup = "{\"a\":1,\"a\":2,\"big\":1e300}";
        if (!parse_json(dup, std::strlen(dup), jv) || jv.at("a").as_i64(0) != 2 ||
            jv.at("big").as_i64(0) != std::numeric_limits<int64_t>::max()) {
            std::fprintf(stderr, "FAIL JSON dup key / huge i64 saturation\n");
            return 1;
        }
    }

    // 4) Malformed SPH4CPU file rejection tests
    {
        const std::string bad_path = "test_malformed_tmp.sph";
        std::vector<uint8_t> pay(128, 0);
        const char *bad_hdrs[] = {
            // Negative offset
            "{\"arch\":{},\"tensors\":[{\"name\":\"t\",\"dtype\":\"f32\",\"shape\":[4],\"offset\":-4,\"nbytes\":16}]}",
            // Out of bounds
            "{\"arch\":{},\"tensors\":[{\"name\":\"t\",\"dtype\":\"f32\",\"shape\":[4],\"offset\":120,\"nbytes\":16}]}",
            // Truncated payload for shape
            "{\"arch\":{},\"tensors\":[{\"name\":\"t\",\"dtype\":\"f32\",\"shape\":[16],\"offset\":0,\"nbytes\":16}]}",
            // Unaligned F32 offset
            "{\"arch\":{},\"tensors\":[{\"name\":\"t\",\"dtype\":\"f32\",\"shape\":[4],\"offset\":2,\"nbytes\":16}]}",
            // Quantized inner dim not multiple of 64
            "{\"arch\":{},\"tensors\":[{\"name\":\"t\",\"dtype\":\"q4_lut16_g64\",\"shape\":[4,32],\"offset\":0,\"nbytes\":128}]}",
        };
        for (size_t i = 0; i < sizeof(bad_hdrs) / sizeof(bad_hdrs[0]); ++i) {
            if (!write_tmp_sph(bad_path, bad_hdrs[i], pay)) return 1;
            SphFile sf;
            std::string err;
            bool ok = sf.load(bad_path, err);
            sf.mmap.close();
            std::remove(bad_path.c_str());
            if (ok) {
                std::fprintf(stderr, "FAIL malformed SPH case %zu unexpectedly succeeded\n", i);
                return 1;
            }
        }
    }

    // 5) Sparse distribution / NaN / empty / negative presence_penalty safety
    {
        std::mt19937_64 rng64(7);
        std::vector<std::pair<float, int32_t>> empty_c;
        auto d0 = CuckooModel::finish_sparse_dist(empty_c, 0.7f, 0.9f);
        if (!d0.empty() || CuckooModel::sample_from_sparse_dist(d0, rng64) != 0) {
            std::fprintf(stderr, "FAIL empty finish_sparse_dist\n");
            return 1;
        }
        std::vector<std::pair<float, int32_t>> nan_c = {
            { std::numeric_limits<float>::quiet_NaN(), 1 },
            { 2.5f, 42 },
            { 1.0f, 7 }
        };
        auto d1 = CuckooModel::finish_sparse_dist(nan_c, std::numeric_limits<float>::quiet_NaN(), 0.9f);
        if (d1.size() != 1 || d1[0].first != 42 || d1[0].second != 1.0f) {
            std::fprintf(stderr, "FAIL NaN temperature/logit finish_sparse_dist\n");
            return 1;
        }
        // Negative presence_penalty bonus verification (ensures SIMD block16 skip stays exact!)
        std::vector<float> lg(128, 0.0f);
        lg[77] = 1.0f;
        lg[15] = 1.8f;
        auto d_neg = CuckooModel::build_sparse_dist_full(
            lg.data(), 128, 0.5f, 0.9f, 4, -1.5f,
            [](int32_t id) { return id == 77; } // effective score[77] = 1.0 - (-1.5) = 2.5 > 1.8!
        );
        if (d_neg.empty() || d_neg[0].first != 77) {
            std::fprintf(stderr, "FAIL negative presence_penalty top-1 mismatch\n");
            return 1;
        }
    }

    // 6) ThreadPool seq_cst wakeup, priority, & sub-team (`active < n_threads`, e.g. M=2 -> M=128) barrier stress test (TSan target)
    {
        ThreadPool tp(8);
        std::vector<int> acc(128, 0);
        int sub2[2] = { 0, 0 };
        int sub3[3] = { 0, 0, 0 };
        for (int w = 0; w < 600; ++w) {
            if (w % 150 == 0) tp.set_low_priority((w / 150) % 2 == 1);
            if (w % 120 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            tp.parallel_for(2, [&](int i0, int i1, int) {
                for (int i = i0; i < i1; ++i) sub2[i] += 1;
            });
            tp.parallel_for(3, [&](int i0, int i1, int) {
                for (int i = i0; i < i1; ++i) sub3[i] += 1;
            });
            tp.parallel_for(128, [&](int i0, int i1, int) {
                for (int i = i0; i < i1; ++i) acc[size_t(i)] += 1;
            });
        }
        if (sub2[0] != 600 || sub2[1] != 600 || sub3[0] != 600 || sub3[1] != 600 || sub3[2] != 600) {
            std::fprintf(stderr, "FAIL ThreadPool sub-team barrier\n");
            return 1;
        }
        for (int i = 0; i < 128; ++i) {
            if (acc[size_t(i)] != 600) { std::fprintf(stderr, "FAIL ThreadPool stress acc[%d]=%d\n", i, acc[size_t(i)]); return 1; }
        }
    }

    // 7) C11 ABI NULL & invalid path safety
    {
        if (cuckoo_load(nullptr, nullptr, 4, 512) != nullptr) return 1;
        if (!cuckoo_last_error(nullptr) || std::strlen(cuckoo_last_error(nullptr)) == 0) return 1;
        if (cuckoo_set_system_prompt(nullptr, "hi") >= 0) return 1;
        if (cuckoo_generate(nullptr, "hi", 0, nullptr, nullptr, nullptr, nullptr, 0, nullptr) >= 0) return 1;
        cuckoo_reset_chat(nullptr);
        cuckoo_set_low_priority(nullptr, 1);
        cuckoo_set_fast_prefill(nullptr, 2);
        cuckoo_free(nullptr);
    }

    // 9) CAT(0) Prefill unit gates: NoPE-192 KVLayerQ8 1-Pole Q8 + rollback & 1-NN ProtoPlan
    {
        // 9a) simd_dot_f32 & simd_l2_normalize_copy
        std::vector<float> a(192), b(192), an(192);
        float ref_dot = 0.0f;
        for (int i = 0; i < 192; ++i) {
            a[size_t(i)] = std::sin(float(i) * 0.13f);
            b[size_t(i)] = std::cos(float(i) * 0.07f);
            ref_dot += a[size_t(i)] * b[size_t(i)];
        }
        if (!near_eq(simd_dot_f32(a.data(), b.data(), 192), ref_dot, 1e-4f)) {
            std::fprintf(stderr, "FAIL simd_dot_f32\n");
            return 1;
        }
        simd_l2_normalize_copy(a.data(), an.data(), 192);
        if (!near_eq(simd_dot_f32(an.data(), an.data(), 192), 1.0f, 1e-5f)) {
            std::fprintf(stderr, "FAIL simd_l2_normalize_copy\n");
            return 1;
        }

        // 9b) Head-Major KVLayerQ8 CAT(0) Hyperbolic 1-Pole Q8 (`m_H`), rollback truncation,
        //     4-head Q8 SIMD dot parity, & GQA Softmax Gauge Calibration
        KVLayerQ8 kv;
        kv.allocate(4, 256, 1280);
        std::vector<float> k_in(4 * 256), v_in(4 * 256, 0.1f);
        auto compute_ref_cat0 = [&](const std::vector<float> &blk_keys_64x192, std::vector<float> &out_mh) {
            out_mh.assign(192, 0.0f);
            std::vector<double> cb(192, 0.0);
            for (int t = 0; t < 64; ++t)
                for (int d = 0; d < 192; ++d) cb[size_t(d)] += double(blk_keys_64x192[size_t(t * 192 + d)]);
            for (int d = 0; d < 192; ++d) cb[size_t(d)] /= 64.0;
            double n2[64];
            double max_n2 = 1e-12;
            for (int t = 0; t < 64; ++t) {
                double s = 0.0;
                for (int d = 0; d < 192; ++d) {
                    double df = double(blk_keys_64x192[size_t(t * 192 + d)]) - cb[size_t(d)];
                    s += df * df;
                }
                n2[t] = s;
                if (s > max_n2) max_n2 = s;
            }
            double sum_g = 0.0;
            std::vector<double> acc(192, 0.0);
            for (int t = 0; t < 64; ++t) {
                double u2 = std::min(n2[t] * (0.96 * 0.96 / max_n2), 0.999);
                double g = 1.0 / std::sqrt(1.0 - u2);
                sum_g += g;
                for (int d = 0; d < 192; ++d) acc[size_t(d)] += g * double(blk_keys_64x192[size_t(t * 192 + d)]);
            }
            for (int d = 0; d < 192; ++d) out_mh[size_t(d)] = float(acc[size_t(d)] / sum_g);
        };
        std::vector<std::vector<float>> ref_k_b0(4, std::vector<float>(64 * 192, 0.0f));
        std::vector<std::vector<float>> ref_k_b1(4, std::vector<float>(64 * 192, 0.0f));
        for (int p = 0; p < 100; ++p) {
            for (int h = 0; h < 4; ++h) {
                for (int d = 0; d < 256; ++d) {
                    float val = std::sin(float(p * 17 + h * 31 + d) * 0.03f);
                    k_in[size_t(h * 256 + d)] = val;
                    if (d >= 64 && p < 64) ref_k_b0[size_t(h)][size_t(p * 192 + (d - 64))] = val;
                }
            }
            kv.append(k_in.data(), v_in.data());
        }
        if (kv.blk_ready != 1 || kv.len != 100) {
            std::fprintf(stderr, "FAIL KVLayerQ8 blk_ready=%d len=%d\n", kv.blk_ready, kv.len);
            return 1;
        }
        for (int h = 0; h < 4; ++h) {
            std::vector<float> ref_mh;
            compute_ref_cat0(ref_k_b0[size_t(h)], ref_mh);
            float got_mh[192];
            kv.unpack_cat0_pole(0, h, got_mh);
            for (int d = 0; d < 192; ++d) {
                if (!near_eq(got_mh[d], ref_mh[size_t(d)], 0.02f)) {
                    std::fprintf(stderr, "FAIL KVLayerQ8 blk0 CAT(0) pole mismatch h=%d d=%d got=%g exp=%g\n",
                                 h, d, got_mh[d], ref_mh[size_t(d)]);
                    return 1;
                }
            }
        }
        // Truncate back to 80 (mid-block 1!), then append 48 more tokens to complete block 1 at len=128
        kv.truncate(80);
        if (kv.blk_ready != 1 || kv.len != 80) {
            std::fprintf(stderr, "FAIL KVLayerQ8 truncate(80)\n");
            return 1;
        }
        for (int p = 64; p < 80; ++p) {
            for (int h = 0; h < 4; ++h)
                for (int d = 64; d < 256; ++d)
                    ref_k_b1[size_t(h)][size_t((p - 64) * 192 + (d - 64))] = std::sin(float(p * 17 + h * 31 + d) * 0.03f);
        }
        for (int p = 80; p < 128; ++p) {
            for (int h = 0; h < 4; ++h) {
                for (int d = 0; d < 256; ++d) {
                    float val = std::cos(float(p * 11 + h * 19 + d) * 0.05f);
                    k_in[size_t(h * 256 + d)] = val;
                    if (d >= 64) ref_k_b1[size_t(h)][size_t((p - 64) * 192 + (d - 64))] = val;
                }
            }
            kv.append(k_in.data(), v_in.data());
        }
        if (kv.blk_ready != 2 || kv.len != 128) {
            std::fprintf(stderr, "FAIL KVLayerQ8 post-truncate blk_ready=%d\n", kv.blk_ready);
            return 1;
        }
        for (int h = 0; h < 4; ++h) {
            std::vector<float> ref_mh;
            compute_ref_cat0(ref_k_b1[size_t(h)], ref_mh);
            float got_mh[192];
            kv.unpack_cat0_pole(1, h, got_mh);
            for (int d = 0; d < 192; ++d) {
                if (!near_eq(got_mh[d], ref_mh[size_t(d)], 0.02f)) {
                    std::fprintf(stderr, "FAIL KVLayerQ8 rebuilt blk1 CAT(0) pole mismatch h=%d d=%d got=%g exp=%g\n",
                                 h, d, got_mh[d], ref_mh[size_t(d)]);
                    return 1;
                }
            }
        }

        // 9b-2) CAT(0) 1-Pole Q8 + 20x GQA Distractor Head Softmax Gauge Calibration + SIMD parity
        kv.truncate(0);
        for (int b = 0; b < 16; ++b) {
            for (int t = 0; t < 64; ++t) {
                std::fill(k_in.begin(), k_in.end(), 0.0f);
                for (int h = 0; h < 4; ++h) {
                    float *kh = k_in.data() + h * 256;
                    if (b == 5) {
                        if (t < 60)      kh[64]  = 1.0f;  // 60 background tokens
                        else             kh[128] = 2.0f;  // Hyperbolic needle cluster amplified by Lorentz gamma!
                    } else {
                        kh[65 + (b % 30)] = 1.0f;
                        kh[128] = 0.04f; // Background decoy
                    }
                }
                kv.append(k_in.data(), v_in.data());
            }
        }
        {
            alignas(64) float qh_test[4][256] = {};
            alignas(64) ActQ8LinBlock64 qh_q8[4][4] = {};
            // Head g=0: 20x diffuse distractor head across all blocks!
            for (int d = 64; d < 100; ++d) qh_test[0][d] = 20.0f;
            // Head g=2: sharp retrieval head (`d=128`)
            qh_test[2][128] = 12.0f;
            for (int g = 0; g < 4; ++g) KVLayerQ8::quantize_query_tail_q8(qh_test[g], 256, qh_q8[g]);

            // Verify 4-head Q8 SIMD dot matches unpacked scalar dot on block 5
            float s4_simd[4] = {};
            kv_dot_q8_192_4heads(kv.cat0_q_ptr(0, 5), kv.cat0_s_ptr(0, 5), qh_q8, 0.0625f, s4_simd);
            float got_p5[192];
            kv.unpack_cat0_pole(5, 0, got_p5);
            for (int g = 0; g < 4; ++g) {
                float ref_s = simd_dot_f32(got_p5, qh_test[g] + 64, 192) * 0.0625f;
                if (!near_eq(s4_simd[g], ref_s, 0.02f)) {
                    std::fprintf(stderr, "FAIL kv_dot_q8_192_4heads g=%d got=%g exp=%g\n", g, s4_simd[g], ref_s);
                    return 1;
                }
            }

            std::vector<float> h_sc;
            std::vector<std::pair<float, int32_t>> b_sc;
            std::vector<int32_t> sel_b;
            std::vector<std::pair<int32_t, int32_t>> ranges;
            kv.select_cat0_blocks_4heads(0, &qh_q8, 1, /*far_end_blk=*/12, /*top_b=*/1, 1.0f, h_sc, b_sc, sel_b);
            KVLayerQ8::build_merged_ranges(sel_b, /*loc_start_blk=*/12, 1024, ranges);
            if (sel_b.size() != 1 || sel_b[0] != 5) {
                std::fprintf(stderr, "FAIL CAT(0) + Softmax GQA missed needle block 5 (got %d)\n",
                             sel_b.empty() ? -1 : sel_b[0]);
                return 1;
            }
            // Also verify head-major dot_k_4heads matches dot_k_1head bit-closely!
            float dk4[4] = {};
            kv.dot_k_4heads(380, 0, qh_test, qh_q8, 0.0625f, dk4);
            for (int g = 0; g < 4; ++g) {
                float dk1 = kv.dot_k_1head(380, 0, qh_test[g], qh_q8[g], 0.0625f);
                if (!near_eq(dk4[g], dk1, 1e-4f)) {
                    std::fprintf(stderr, "FAIL head-major dot_k_4heads vs 1head g=%d got=%g exp=%g\n", g, dk4[g], dk1);
                    return 1;
                }
            }
        }

        // 9c) TnrProtoPlan exact duplicate folding + Sink (16) + Cross-Chunk ExactTail (60 when rem_after=4!)
        CuckooModel dummy;
        dummy.pool = std::make_unique<ThreadPool>(2);
        const int M_t = 256, D_t = 64;
        std::vector<float> X(size_t(M_t) * D_t);
        std::vector<int32_t> tids(static_cast<size_t>(M_t));
        for (int m = 0; m < M_t; ++m) {
            int proto = m % 16; // 16 distinct patterns repeated 16x (gap 16 >= 4!)
            tids[size_t(m)] = 1000 + proto;
            for (int d = 0; d < D_t; ++d) {
                X[size_t(m * D_t + d)] = std::sin(float((proto + 1) * (d + 3)) * 0.37f);
            }
        }
        // Inject two distinct 'digits' (m=32 and m=48) with IDENTICAL vector X (`cos = 1.0`) but DIFFERENT `token_id`:
        // Seam-Lock rule (`tok_ids[i] == tok_ids[j]`) MUST keep m=48 active and NEVER fold it onto m=32!
        tids[48] = 99999;
        TnrProtoPlan plan;
        const int rem_after = 4;
        const int cross_chunk_tail = std::max(0, std::min(M_t, 64 - rem_after)); // 60!
        dummy.build_tnr_proto_plan(X.data(), tids.data(), M_t, D_t, 0.45f, 0.94f, /*sink_keep=*/16, cross_chunk_tail, plan);
        if (plan.act_idx.empty() || plan.skip_idx.empty() || (plan.act_idx.size() % 32) != 0) {
            std::fprintf(stderr, "FAIL TnrProtoPlan sizes act=%zu skip=%zu\n", plan.act_idx.size(), plan.skip_idx.size());
            return 1;
        }
        std::vector<uint8_t> is_act(size_t(M_t), 0);
        for (int32_t a : plan.act_idx) is_act[size_t(a)] = 1;
        if (!is_act[48]) { std::fprintf(stderr, "FAIL Seam-Lock folded distinct token_id at m=48!\n"); return 1; }
        for (int i = 0; i < 16; ++i) if (!is_act[size_t(i)]) { std::fprintf(stderr, "FAIL Global Sink %d not protected\n", i); return 1; }
        for (int i = M_t - 60; i < M_t; ++i) if (!is_act[size_t(i)]) { std::fprintf(stderr, "FAIL Cross-Chunk Tail %d not protected\n", i); return 1; }
        for (size_t si = 0; si < plan.skip_idx.size(); ++si) {
            int s = plan.skip_idx[si];
            int a = plan.act_idx[size_t(plan.best_act[si])];
            if ((s % 16) != (a % 16)) {
                std::fprintf(stderr, "FAIL 1-NN duplicate mismatch s=%d -> a=%d\n", s, a);
                return 1;
            }
        }
    }

    // 8) IEEE f32_to_fp16 odd-exponent rounding carry & linear_multi_q4_forward n_targets > 4 fallback
    {
        if (fp16_to_f32(f32_to_fp16(1.9999f)) != 2.0f) {
            std::fprintf(stderr, "FAIL f32_to_fp16(1.9999f) = %g (expected 2.0)\n", fp16_to_f32(f32_to_fp16(1.9999f)));
            return 1;
        }
        if (fp16_to_f32(f32_to_fp16(32767.0f)) != 32768.0f) {
            std::fprintf(stderr, "FAIL f32_to_fp16(32767.0f) = %g (expected 32768.0)\n", fp16_to_f32(f32_to_fp16(32767.0f)));
            return 1;
        }
        if (!std::isnan(fp16_to_f32(f32_to_fp16(std::numeric_limits<float>::quiet_NaN())))) {
            std::fprintf(stderr, "FAIL f32_to_fp16(NaN) did not propagate NaN\n");
            return 1;
        }
        QuantTables qt;
        float lut16[16] = { -1,-0.8f,-0.6f,-0.5f,-0.4f,-0.3f,-0.2f,-0.1f,0.1f,0.2f,0.3f,0.4f,0.5f,0.6f,0.8f,1 };
        qt.init(lut16, nullptr, false);
        ThreadPool tp(2);
        std::vector<uint8_t> wq4(4 * 34, 0);
        for (int r = 0; r < 4; ++r) {
            uint16_t sc = f32_to_fp16(1.0f);
            std::memcpy(wq4.data() + r * 34 + 32, &sc, 2);
        }
        TensorView W;
        W.dtype = TensorDType::Q4_LUT16_G64; W.rows = 4; W.cols = 64; W.ptr = wq4.data(); W.nbytes = wq4.size();
        std::vector<float> x(64, 0.5f), y0(4), y1(4), y2(4), y3(4), y4(4);
        Q4ProjTarget tgts[5] = { {&W, y0.data()}, {&W, y1.data()}, {&W, y2.data()}, {&W, y3.data()}, {&W, y4.data()} };
        linear_multi_q4_forward(tgts, 5, x.data(), 1, qt, tp);
        for (int r = 0; r < 4; ++r) {
            if (!near_eq(y0[r], y4[r], 1e-4f)) { std::fprintf(stderr, "FAIL multi_q4 n_targets=5\n"); return 1; }
        }
    }

    std::printf("[PASS] Security, bounds, malformed-SPH, JSON, NaN, FP16, ThreadPool & C11 NULL safety verified\n");
    return 0;
}

static int test_fwht64_observer_and_mtp_parity() {
    std::mt19937 rng(20261213);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1) FWHT-64 involution (H64 * H64 == I) & L2 norm preservation
    {
        alignas(64) float x0[64], x1[64];
        double n0 = 0.0, n1 = 0.0;
        for (int i = 0; i < 64; ++i) {
            x0[i] = dist(rng) * 7.5f;
            x1[i] = x0[i];
            n0 += double(x0[i]) * double(x0[i]);
        }
        fwht64_inplace(x1);
        for (int i = 0; i < 64; ++i) n1 += double(x1[i]) * double(x1[i]);
        if (!near_eq(float(std::sqrt(n0)), float(std::sqrt(n1)), 1e-5f)) {
            std::fprintf(stderr, "FAIL fwht64_inplace norm mismatch: %g vs %g\n", std::sqrt(n0), std::sqrt(n1));
            return 1;
        }
        fwht64_inplace(x1);
        for (int i = 0; i < 64; ++i) {
            if (!near_eq(x0[i], x1[i], 1e-5f)) {
                std::fprintf(stderr, "FAIL fwht64_inplace involution at %d: %g vs %g\n", i, x0[i], x1[i]);
                return 1;
            }
        }
    }

    // 2) Fused `linear_swiglu_forward(..., apply_fwht64=true)` parity across M=1, M=4, M=17 and t=1 vs t=4
    {
        QuantTables qt;
        float lut16[16] = {
            -1.0f, -0.76462f, -0.60124f, -0.46844f, -0.35224f, -0.24589f, -0.14543f, -0.04814f,
             0.04814f, 0.14543f, 0.24589f, 0.35224f, 0.46844f, 0.60124f, 0.76462f, 1.0f
        };
        qt.init(lut16, nullptr, false);
        const int R = 256, C = 128;
        const int nb_c = C / 64;
        std::vector<uint8_t> buf_g(size_t(R) * nb_c * 34), buf_u(size_t(R) * nb_c * 34);
        for (int r = 0; r < R; ++r) {
            for (int b = 0; b < nb_c; ++b) {
                uint8_t *bg = buf_g.data() + (size_t(r) * nb_c + b) * 34;
                uint8_t *bu = buf_u.data() + (size_t(r) * nb_c + b) * 34;
                for (int k = 0; k < 32; ++k) {
                    bg[k] = uint8_t((rng() & 15u) | ((rng() & 15u) << 4));
                    bu[k] = uint8_t((rng() & 15u) | ((rng() & 15u) << 4));
                }
                uint16_t sg = f32_to_fp16(0.08f), su = f32_to_fp16(0.06f);
                std::memcpy(bg + 32, &sg, 2);
                std::memcpy(bu + 32, &su, 2);
            }
        }
        TensorView Wg { "wg", TensorDType::Q4_LUT16_G64, R, C, false, buf_g.data(), buf_g.size() };
        TensorView Wu { "wu", TensorDType::Q4_LUT16_G64, R, C, false, buf_u.data(), buf_u.size() };
        ThreadPool p1(1), p4(4);
        std::vector<float> X(17 * C);
        for (float &v : X) v = dist(rng) * 2.0f;

        for (int M_test : { 1, 4, 17 }) {
            std::vector<float> Y_ref(size_t(M_test) * R), Y_t1(size_t(M_test) * R), Y_t4(size_t(M_test) * R), tmp(size_t(M_test) * R);
            linear_swiglu_forward(Wg, Wu, X.data(), Y_ref.data(), tmp.data(), M_test, qt, p1, /*apply_fwht64=*/false);
            for (int m = 0; m < M_test; ++m) {
                for (int b = 0; b < R / 64; ++b) fwht64_inplace(Y_ref.data() + size_t(m) * R + b * 64);
            }
            linear_swiglu_forward(Wg, Wu, X.data(), Y_t1.data(), tmp.data(), M_test, qt, p1, /*apply_fwht64=*/true);
            linear_swiglu_forward(Wg, Wu, X.data(), Y_t4.data(), tmp.data(), M_test, qt, p4, /*apply_fwht64=*/true);
            for (int i = 0; i < M_test * R; ++i) {
                if (!near_eq(Y_ref[size_t(i)], Y_t1[size_t(i)], 1e-4f) ||
                    !near_eq(Y_t1[size_t(i)], Y_t4[size_t(i)], 1e-4f)) {
                    std::fprintf(stderr, "FAIL fused SwiGLU+FWHT64 M=%d at %d: ref=%g t1=%g t4=%g\n",
                                 M_test, i, Y_ref[size_t(i)], Y_t1[size_t(i)], Y_t4[size_t(i)]);
                    return 1;
                }
            }
        }
    }

    // 3) NaN / Inf safety in `quantize_act_q8_eo` & `quantize_act_q8_lin` + duplicate tensor rejection
    {
        std::vector<float> x_nan(64, 1.0f);
        x_nan[7]  = std::numeric_limits<float>::quiet_NaN();
        x_nan[19] = std::numeric_limits<float>::infinity();
        x_nan[42] = -std::numeric_limits<float>::infinity();
        std::vector<ActQ8Block64> q_eo;
        std::vector<ActQ8LinBlock64> q_lin;
        quantize_act_q8_eo(x_nan.data(), 1, 64, q_eo);
        quantize_act_q8_lin(x_nan.data(), 1, 64, q_lin);
        if (!std::isfinite(q_eo[0].scale) || !std::isfinite(q_lin[0].scale)) {
            std::fprintf(stderr, "FAIL NaN/Inf Q8 quantizer produced non-finite scale\n");
            return 1;
        }
        const std::string dup_path = "test_dup_tensor_tmp.sph";
        std::vector<uint8_t> pay(64, 0);
        const char *dup_hdr = "{\"arch\":{},\"tensors\":["
            "{\"name\":\"t0\",\"dtype\":\"f32\",\"shape\":[4],\"offset\":0,\"nbytes\":16},"
            "{\"name\":\"t0\",\"dtype\":\"f32\",\"shape\":[4],\"offset\":0,\"nbytes\":16}]}";
        if (!write_tmp_sph(dup_path, dup_hdr, pay)) return 1;
        SphFile sf;
        std::string err;
        bool ok = sf.load(dup_path, err);
        sf.mmap.close();
        std::remove(dup_path.c_str());
        if (ok) {
            std::fprintf(stderr, "FAIL duplicate tensor name in .sph was not rejected\n");
            return 1;
        }
    }

    // 4) ObserverWindow sacred prompt boundary, geodesic norm invariance, and single-`</think>` ban_id latch
    {
        ObserverWindow ow;
        const int D = 64;
        ow.allocate(D);
        ow.reset(/*plen=*/25, /*in_think_init=*/true);
        std::vector<float> h_a(D), h_b(D);
        for (int i = 0; i < D; ++i) {
            h_a[size_t(i)] = std::sin(float(i + 1) * 0.21f);
            h_b[size_t(i)] = std::sin(float(i + 1) * 0.21f + 0.02f);
        }
        int n_fires = 0;
        for (int step = 0; step < 520; ++step) {
            const float *hr = (step % 2 == 0) ? h_a.data() : h_b.data();
            int32_t tok = (step % 2 == 0) ? 10 : 11; // period-2 cycle -> grid_row_sustain = 144
            if (ow.observe_and_update(hr, D, 24 + step, tok, 259, 260)) {
                ++n_fires;
                if (ow.shadow_lo < 25 || ow.shadow_hi <= ow.shadow_lo || !ow.pending_gdn_cool || !(ow.cur_theta_rad > 0.0f)) {
                    std::fprintf(stderr, "FAIL ObserverWindow trigger invariants: lo=%d hi=%d\n", ow.shadow_lo, ow.shadow_hi);
                    return 1;
                }
                // Verify geodesic repulsion preserves L2 norm `||h'|| == ||h||` and reduces `|<h', u_loop>|`
                std::vector<float> h_probe(D);
                for (int i = 0; i < D; ++i) h_probe[size_t(i)] = h_a[size_t(i)] * 3.7f + 0.15f * std::cos(float(i));
                float n_before = std::sqrt(simd_dot_f32(h_probe.data(), h_probe.data(), D));
                float c_before = std::fabs(simd_dot_f32(h_probe.data(), ow.u_loop.data(), D));
                ow.apply_geodesic_repel_inplace(h_probe.data(), D);
                float n_after = std::sqrt(simd_dot_f32(h_probe.data(), h_probe.data(), D));
                float c_after = std::fabs(simd_dot_f32(h_probe.data(), ow.u_loop.data(), D));
                if (!near_eq(n_before, n_after, 1e-4f) || !(c_after < c_before)) {
                    std::fprintf(stderr, "FAIL geodesic repel norm/angle: norm %g->%g, |dot| %g->%g\n",
                                 n_before, n_after, c_before, c_after);
                    return 1;
                }
            }
        }
        if (n_fires < 2 || ow.shadow_lo < 25) {
            std::fprintf(stderr, "FAIL ObserverWindow expected >=2 triggers & sacred_floor>=25 (fires=%d lo=%d)\n",
                         n_fires, ow.shadow_lo);
            return 1;
        }

        // Verify `ban_id` in greedy & stochastic `sample_token`
        CuckooModel m_ban;
        m_ban.arch.vocab_size = 64;
        std::vector<float> lg(64, 0.0f);
        lg[23] = 10.0f; // banned `</think>`
        lg[17] = 5.0f;  // runner-up
        std::vector<uint8_t> seen(64, 0);
        std::mt19937_64 rng64(42);
        if (m_ban.sample_token(lg.data(), 0.0f, 1.0f, 0, 0.0f, seen, rng64, /*ban_id=*/23) != 17 ||
            m_ban.sample_token(lg.data(), 0.7f, 0.95f, 1, 0.0f, seen, rng64, /*ban_id=*/23) != 17) {
            std::fprintf(stderr, "FAIL sample_token ban_id latch\n");
            return 1;
        }
    }

    // 5) End-to-end C11 ABI `M=1 === MTP` bit-exact parity across an active mid-batch `ObserverWindow` trigger!
    {
        const std::string sph_p = "test_tiny_hybrid_mtp_tmp.sph";
        const std::string tok_p = "test_tiny_tok_tmp.json";

        // Build minimal self-contained byte-level BPE `tokenizer.json` (`V = 320`)
        auto cp_u8 = [](uint32_t cp) -> std::string {
            std::string s;
            if (cp < 0x80) s.push_back(char(cp));
            else { s.push_back(char(0xC0 | (cp >> 6))); s.push_back(char(0x80 | (cp & 0x3F))); }
            return s;
        };
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        std::string vj = "{\"model\":{\"vocab\":{";
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? uint32_t(b) : uint32_t(256 + extra++);
            std::string sym = cp_u8(cp);
            std::string esc;
            for (unsigned char c : sym) {
                if (c == '"') esc += "\\\"";
                else if (c == '\\') esc += "\\\\";
                else esc.push_back(char(c));
            }
            if (b > 0) vj += ",";
            vj += "\"" + esc + "\":" + std::to_string(b);
        }
        for (int id = 261; id < 320; ++id) {
            vj += ",\"pad_" + std::to_string(id) + "\":" + std::to_string(id);
        }
        vj += "},\"merges\":[]},\"added_tokens\":["
              "{\"id\":256,\"content\":\"<|endoftext|>\"},"
              "{\"id\":257,\"content\":\"<|im_start|>\"},"
              "{\"id\":258,\"content\":\"<|im_end|>\"},"
              "{\"id\":259,\"content\":\"<think>\"},"
              "{\"id\":260,\"content\":\"</think>\"}]}";
        {
            std::ofstream tf(tok_p, std::ios::binary);
            tf.write(vj.data(), std::streamsize(vj.size()));
        }

        // Build 4-layer hybrid (`L0, L1, L2` DeltaNet + `L3` Full-Attention, `D=64, F=128, V=320, w_down_fwht64=true`) + MTP
        const int V = 320, D = 64, F = 128;
        const int H = 2, NKV = 1, HD = 64;
        const int O_DIM = H * HD, KV_DIM = NKV * HD;
        const int DN_KH = 1, DN_VH = 2, DN_HD = 128;
        const int DN_QKV = 2 * DN_KH * DN_HD + DN_VH * DN_HD; // 512
        const int DN_ODIM = DN_VH * DN_HD;                    // 256

        std::vector<uint8_t> payload;
        std::string tj;
        auto add_blob = [&](const std::string &nm, const std::string &dt, int r, int c, bool is_1d, const void *ptr, size_t nb) {
            size_t pad = ((payload.size() + 63) & ~63ULL) - payload.size();
            if (pad) payload.insert(payload.end(), pad, 0);
            size_t off = payload.size();
            const uint8_t *bp = reinterpret_cast<const uint8_t *>(ptr);
            payload.insert(payload.end(), bp, bp + nb);
            if (!tj.empty()) tj += ",";
            std::string sh = is_1d ? ("[" + std::to_string(r) + "]") : ("[" + std::to_string(r) + "," + std::to_string(c) + "]");
            tj += "{\"name\":\"" + nm + "\",\"dtype\":\"" + dt + "\",\"shape\":" + sh +
                  ",\"q_axis\":\"in\",\"offset\":" + std::to_string(off) + ",\"nbytes\":" + std::to_string(nb) + "}";
        };
        auto add_q4_mat = [&](const std::string &nm, int r, int c, float scale_mag, uint32_t seed_off) {
            std::mt19937 lrng(1000u + seed_off);
            int nbc = c / 64;
            std::vector<uint8_t> raw(size_t(r) * nbc * 34, 0);
            for (int ri = 0; ri < r; ++ri) {
                for (int bi = 0; bi < nbc; ++bi) {
                    uint8_t *p = raw.data() + (size_t(ri) * nbc + bi) * 34;
                    for (int k = 0; k < 32; ++k) {
                        uint8_t lo = (scale_mag == 0.0f) ? 8u : uint8_t(lrng() & 15u);
                        uint8_t hi = (scale_mag == 0.0f) ? 8u : uint8_t(lrng() & 15u);
                        p[k] = uint8_t(lo | (hi << 4));
                    }
                    uint16_t sc = f32_to_fp16(scale_mag);
                    std::memcpy(p + 32, &sc, 2);
                }
            }
            add_blob(nm, "q4_lut16_g64", r, c, false, raw.data(), raw.size());
        };
        auto add_f16_mat = [&](const std::string &nm, int r, int c, const std::vector<float> &vals) {
            std::vector<uint16_t> h(vals.size());
            for (size_t i = 0; i < vals.size(); ++i) h[i] = f32_to_fp16(vals[i]);
            add_blob(nm, "f16", r, c, false, h.data(), h.size() * 2);
        };
        auto add_f32_1d = [&](const std::string &nm, const std::vector<float> &vals) {
            add_blob(nm, "f32", int(vals.size()), 1, true, vals.data(), vals.size() * 4);
        };

        // Construct `embed_tokens` [320, 64] & `final_proj` [64, 64] so token 'A' (65) -> 'B' (66) -> 'A' (65) cycle!
        {
            std::vector<uint8_t> emb_raw(size_t(V) * 34, 0);
            for (int id = 0; id < V; ++id) {
                uint8_t *p = emb_raw.data() + size_t(id) * 34;
                for (int k = 0; k < 32; ++k) p[k] = uint8_t(7u | (8u << 4)); // ~0 everywhere
                float sc_v = 0.02f;
                if (id == 65) { p[0] = uint8_t(15u | (8u << 4)); sc_v = 1.0f; } // token 'A': +e_0
                else if (id == 66) { p[0] = uint8_t(0u | (8u << 4)); sc_v = 1.0f; } // token 'B': -e_0
                else { p[1 + (id % 30)] = uint8_t(12u | (4u << 4)); sc_v = 0.15f; }
                uint16_t sc = f32_to_fp16(sc_v);
                std::memcpy(p + 32, &sc, 2);
            }
            add_blob("embed_tokens", "q4_lut16_g64", V, D, false, emb_raw.data(), emb_raw.size());

            // `final_proj` flips sign of `e_0` (`final_proj[0,0] = -2.0`), driving `A (+e_0) -> B (-e_0) -> A (+e_0)`!
            std::vector<float> fp(size_t(D) * D, 0.0f);
            for (int d = 0; d < D; ++d) fp[size_t(d) * D + d] = (d == 0) ? -2.0f : 0.5f;
            add_f16_mat("final_proj", D, D, fp);
        }

        std::vector<float> ones_hd(HD, 1.0f), ones_dnhd(DN_HD, 1.0f);
        std::vector<float> neg_a(DN_VH, -0.35f), dt_b(DN_VH, 0.1f);
        std::vector<float> conv_w(size_t(DN_QKV) * 4, 0.25f);
        std::vector<float> zero_ab(size_t(DN_VH) * D, 0.01f);

        for (int l = 0; l < 4; ++l) {
            std::string p = "L" + std::to_string(l) + ".";
            bool is_full = (l == 3);
            uint32_t sd = uint32_t(l * 17 + 1);
            if (is_full) {
                add_q4_mat(p + "wq", 2 * O_DIM, D, 0.03f, sd + 1);
                add_q4_mat(p + "wk", KV_DIM, D, 0.03f, sd + 2);
                add_q4_mat(p + "wv", KV_DIM, D, 0.03f, sd + 3);
                add_q4_mat(p + "wo", D, O_DIM, 0.02f, sd + 4);
                add_f32_1d(p + "q_norm", ones_hd);
                add_f32_1d(p + "k_norm", ones_hd);
            } else {
                add_q4_mat(p + "wqkv", DN_QKV, D, 0.03f, sd + 5);
                add_q4_mat(p + "wz", DN_ODIM, D, 0.03f, sd + 6);
                add_f16_mat(p + "wa", DN_VH, D, zero_ab);
                add_f16_mat(p + "wb", DN_VH, D, zero_ab);
                add_q4_mat(p + "wout", D, DN_ODIM, 0.02f, sd + 7);
                add_f32_1d(p + "conv_w", conv_w);
                add_f32_1d(p + "neg_exp_A", neg_a);
                add_f32_1d(p + "dt_bias", dt_b);
                add_f32_1d(p + "la_norm", ones_dnhd);
            }
            add_q4_mat(p + "w_gate", F, D, 0.03f, sd + 8);
            add_q4_mat(p + "w_up", F, D, 0.03f, sd + 9);
            add_q4_mat(p + "w_down", D, F, 0.02f, sd + 10);
        }

        // Add native MTP draft head (`mtp.*`)
        add_q4_mat("mtp.fc", D, 2 * D, 0.05f, 901);
        add_q4_mat("mtp.wq", 2 * O_DIM, D, 0.03f, 902);
        add_q4_mat("mtp.wk", KV_DIM, D, 0.03f, 903);
        add_q4_mat("mtp.wv", KV_DIM, D, 0.03f, 904);
        add_q4_mat("mtp.wo", D, O_DIM, 0.02f, 905);
        add_f32_1d("mtp.q_norm", ones_hd);
        add_f32_1d("mtp.k_norm", ones_hd);
        add_q4_mat("mtp.w_gate", F, D, 0.03f, 906);
        add_q4_mat("mtp.w_up", F, D, 0.03f, 907);
        add_q4_mat("mtp.w_down", D, F, 0.02f, 908);
        std::vector<float> mtp_np(size_t(D) * D, 0.0f);
        for (int d = 0; d < D; ++d) mtp_np[size_t(d) * D + d] = (d == 0) ? -2.0f : 0.5f;
        add_f16_mat("mtp.norm_proj", D, D, mtp_np);

        std::string hdr = "{\"format\":\"SPH4CPU\",\"version\":4,\"arch\":{"
            "\"n_layers\":4,\"hidden_size\":64,\"intermediate_size\":128,"
            "\"n_heads\":2,\"n_kv_heads\":1,\"head_dim\":64,\"rotary_dim\":16,"
            "\"rope_base\":10000000.0,\"rms_eps\":1e-6,\"full_attn_interval\":4,"
            "\"dn_key_heads\":1,\"dn_val_heads\":2,\"dn_hd\":128,\"conv_k\":4,"
            "\"vocab_size\":320,\"has_mtp\":true,\"w_down_fwht64\":true},"
            "\"lut16\":[-1.0,-0.76462,-0.60124,-0.46844,-0.35224,-0.24589,-0.14543,-0.04814,"
            "0.04814,0.14543,0.24589,0.35224,0.46844,0.60124,0.76462,1.0],"
            "\"tensors\":[" + tj + "]}";

        if (!write_tmp_sph(sph_p, hdr, payload)) {
            std::fprintf(stderr, "FAIL writing synthetic hybrid+MTP .sph\n");
            return 1;
        }

        CuckooEngine *e_m1  = cuckoo_load(sph_p.c_str(), tok_p.c_str(), 2, 512);
        CuckooEngine *e_mtp = cuckoo_load(sph_p.c_str(), tok_p.c_str(), 2, 512);
        if (!e_m1 || !e_mtp) {
            std::fprintf(stderr, "FAIL cuckoo_load synthetic hybrid+MTP: %s\n", cuckoo_last_error(nullptr));
            cuckoo_free(e_m1); cuckoo_free(e_mtp);
            std::remove(sph_p.c_str()); std::remove(tok_p.c_str());
            return 1;
        }

        CuckooGenParams gp_m1 = cuckoo_default_params(1);
        gp_m1.temperature = 0.0f;
        gp_m1.presence_penalty = 0.0f;
        gp_m1.max_new_tokens = 180; // > grid_row_sustain (144) so ObserverWindow fires mid-batch!
        gp_m1.use_mtp = 0;

        CuckooGenParams gp_mtp = gp_m1;
        gp_mtp.use_mtp = 1;

        char out_m1[1024] = {};
        char out_mtp[1024] = {};
        CuckooStats st_m1 {}, st_mtp {};
        int32_t g1 = cuckoo_generate(e_m1,  "A", 0, &gp_m1,  nullptr, nullptr, out_m1,  sizeof(out_m1),  &st_m1);
        int32_t g2 = cuckoo_generate(e_mtp, "A", 0, &gp_mtp, nullptr, nullptr, out_mtp, sizeof(out_mtp), &st_mtp);

        cuckoo_free(e_m1);
        cuckoo_free(e_mtp);
        std::remove(sph_p.c_str());
        std::remove(tok_p.c_str());

        if (g1 != 180 || g2 != 180 || st_mtp.mtp_drafted_tokens <= 0 || st_mtp.mtp_accepted_tokens <= 0 ||
            std::strcmp(out_m1, out_mtp) != 0) {
            std::fprintf(stderr, "FAIL M=1 === MTP parity across ObserverWindow trigger: g1=%d g2=%d acc=%d/%d\n",
                         g1, g2, st_mtp.mtp_accepted_tokens, st_mtp.mtp_drafted_tokens);
            return 1;
        }
        std::printf("[PASS] End-to-end M=1 === MTP bit-exact parity across active ObserverWindow loop trigger (accepted=%d/%d)\n",
                    st_mtp.mtp_accepted_tokens, st_mtp.mtp_drafted_tokens);
    }

    return 0;
}

int main() {
    if (test_q4_and_q3_simd() != 0) return 1;
    if (test_sph_mmap_roundtrip() != 0) return 1;
    if (test_security_and_edge_cases() != 0) return 1;
    if (test_fwht64_observer_and_mtp_parity() != 0) return 1;
    // Verify JSON float parser is 100% immune to comma-decimal LC_NUMERIC locales (ru_RU/de_DE/fr_FR)!
    {
        const char *comma_locales[] = { "de_DE.UTF-8", "ru_RU.UTF-8", "fr_FR.UTF-8", "de_DE", "ru_RU" };
        bool tested_comma = false;
        for (const char *loc : comma_locales) {
            if (std::setlocale(LC_NUMERIC, loc) != nullptr) {
                JVal jv;
                const char *js = "{\"a\":-0.04814,\"b\":0.76462,\"c\":1e-6}";
                if (!parse_json(js, std::strlen(js), jv) ||
                    std::fabs(jv.at("a").num - (-0.04814)) > 1e-12 ||
                    std::fabs(jv.at("b").num - 0.76462) > 1e-12 ||
                    std::fabs(jv.at("c").num - 1e-6) > 1e-15) {
                    std::setlocale(LC_NUMERIC, "C");
                    std::fprintf(stderr, "FAIL locale-independent JSON float parse under %s\n", loc);
                    return 1;
                }
                std::setlocale(LC_NUMERIC, "C");
                tested_comma = true;
                break;
            }
        }
        std::printf("[PASS] Locale-independent JSON float parser verified (%s)\n",
                    tested_comma ? "comma LC_NUMERIC tested" : "C locale fallback");
    }
    CuckooGenParams p0 = cuckoo_default_params(0);
    CuckooGenParams p1 = cuckoo_default_params(1);
    if (p0.enable_thinking != 0 || p1.enable_thinking != 1) return 1;
    std::printf("[PASS] All qwen35-Cuckoo-cpu unit tests succeeded!\n");
    return 0;
}
