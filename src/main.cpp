/*
 * main.cpp — Standalone zero-dependency CLI & OpenAI HTTP executable (`cuckoo` / `cuckoo.exe`)
 * =============================================================================================
 * Modes:
 *   1) One-shot CLI (`-p "<prompt>"`) — prints streamed response to stdout and stats to stderr.
 *   2) Interactive REPL (default when neither `-p` nor `--serve` is passed) — multi-turn chat
 *      with `/reset`, `/think`, `/nothink`, and `/quit` commands.
 *   3) Local OpenAI-compatible HTTP server (`--serve <port>`).
 */
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <string>

#include "../include/cuckoo_api.h"
#include "cuckoo_http.hpp"

static void print_usage(const char *argv0) {
    std::fprintf(stderr,
        "qwen35-Cuckoo-cpu (SIMD: %s)\n"
        "Usage: %s -m <model.sph> -k <tokenizer.json> [options]\n"
        "Options:\n"
        "  -m <path>         Model .sph file (mini or nano)\n"
        "  -k <path>         Standard HuggingFace tokenizer.json\n"
        "  --mtp <path>      Optional separate MTP draft .sph file\n"
        "  -t <int>          CPU threads (default: 4)\n"
        "  -c <int>          Max context length (default: 8192)\n"
        "  -s <text|@file>   System prompt (cached once in prefix state!)\n"
        "  -p <text|@file>   One-shot prompt (if omitted and no --serve, runs interactive CLI)\n"
        "  -n <int>          Max new tokens (default: 512 no_think / 4096 think)\n"
        "  --no-think        Fast instant mode (default, zero thinking latency)\n"
        "  --think           Enable reasoning mode (<think>...</think>)\n"
        "  --no-mtp          Disable speculative MTP draft acceleration\n"
        "  --fast-prefill N  CAT(0) 1-Pole Q8 mode: 0=strict dense, 1=CAT(0)+tail_guard (default), 2=+ProtoFold turbo\n"
        "  --low-priority    Lower worker thread priority (game-loop friendly background mode)\n"
        "  --think-budget N  Optional max thinking tokens before closing </think> (0 = unlimited)\n"
        "  --temp <float>    Sampling temperature (0 = greedy)\n"
        "  --top-p <float>   Top-p nucleus\n"
        "  --top-k <int>     Top-k\n"
        "  --presence-penalty <f> Presence penalty (default 0.0; 1.5 optional)\n"
        "  --seed <int>      PRNG seed\n"
        "  --serve <port>    Start local OpenAI-compatible HTTP server on 127.0.0.1:<port>\n"
        "  --host <ip>       Bind address for --serve (default: 127.0.0.1)\n",
        cuckoo_simd_name(), argv0);
}

static bool read_text_or_file(const std::string &arg, std::string &out) {
    if (!arg.empty() && arg[0] == '@') {
        std::string fpath = arg.substr(1);
        std::ifstream f(fpath, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "[ERROR] Failed to open file: %s\n", fpath.c_str());
            return false;
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        out = ss.str();
        return true;
    }
    out = arg;
    return true;
}

static bool parse_i32_arg(const char *flag, const char *s, int lo, int hi, int &out) {
    if (!s || !*s) {
        std::fprintf(stderr, "[ERROR] Empty value for %s\n", flag);
        return false;
    }
    errno = 0;
    char *ep = nullptr;
    long v = std::strtol(s, &ep, 10);
    if (errno != 0 || !ep || *ep != '\0' || v < long(lo) || v > long(hi)) {
        std::fprintf(stderr, "[ERROR] Invalid %s '%s' (expected integer in %d..%d)\n", flag, s, lo, hi);
        return false;
    }
    out = int(v);
    return true;
}

static bool parse_f32_arg(const char *flag, const char *s, float lo, float hi, float &out) {
    if (!s || !*s) {
        std::fprintf(stderr, "[ERROR] Empty value for %s\n", flag);
        return false;
    }
    std::string str(s);
    if (str.find_first_of(" \t\r\n") != std::string::npos) {
        std::fprintf(stderr, "[ERROR] Invalid %s '%s' (expected finite float in %g..%g)\n", flag, s, double(lo), double(hi));
        return false;
    }
    std::istringstream iss(str);
    iss.imbue(std::locale::classic());
    double dv = 0.0;
    if (!(iss >> dv) || !iss.eof() || !std::isfinite(dv) || dv < double(lo) || dv > double(hi)) {
        std::fprintf(stderr, "[ERROR] Invalid %s '%s' (expected finite float in %g..%g)\n", flag, s, double(lo), double(hi));
        return false;
    }
    out = float(dv);
    return true;
}

static bool parse_u64_arg(const char *flag, const char *s, uint64_t &out) {
    if (!s || !*s || s[0] == '-') {
        std::fprintf(stderr, "[ERROR] Invalid %s '%s' (expected non-negative integer)\n", flag, s ? s : "");
        return false;
    }
    errno = 0;
    char *ep = nullptr;
    unsigned long long v = std::strtoull(s, &ep, 10);
    if (errno != 0 || !ep || *ep != '\0') {
        std::fprintf(stderr, "[ERROR] Invalid %s '%s' (expected non-negative integer)\n", flag, s);
        return false;
    }
    out = uint64_t(v);
    return true;
}

int main(int argc, char **argv) {
    std::string model_path, tok_path, mtp_path, sys_prompt, one_shot;
    std::string host = "127.0.0.1";
    int n_threads = 4;
    int max_ctx = 8192;
    int serve_port = 0;
    int enable_think = 0;
    int use_mtp = 1;
    int low_prio = 0;
    int fast_prefill = 1;
    int think_budget = 0;
    int max_new = -1;
    float temp = -1.0f;
    float top_p = -1.0f;
    float pres_pen = -1e9f;
    int top_k = -1;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](int k = 1) { return i + k < argc; };
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "-m" && need()) model_path = argv[++i];
        else if (a == "-k" && need()) tok_path = argv[++i];
        else if (a == "--mtp" && need()) mtp_path = argv[++i];
        else if (a == "-t" && need()) { if (!parse_i32_arg("-t", argv[++i], 1, 256, n_threads)) return 1; }
        else if (a == "-c" && need()) { if (!parse_i32_arg("-c", argv[++i], 32, 262144, max_ctx)) return 1; }
        else if (a == "-s" && need()) { if (!read_text_or_file(argv[++i], sys_prompt)) return 1; }
        else if (a == "-p" && need()) { if (!read_text_or_file(argv[++i], one_shot)) return 1; }
        else if (a == "-n" && need()) { if (!parse_i32_arg("-n", argv[++i], 0, 262144, max_new)) return 1; }
        else if (a == "--no-think") enable_think = 0;
        else if (a == "--think") enable_think = 1;
        else if (a == "--no-mtp") use_mtp = 0;
        else if (a == "--fast-prefill" && need()) { if (!parse_i32_arg("--fast-prefill", argv[++i], 0, 2, fast_prefill)) return 1; }
        else if (a == "--low-priority") low_prio = 1;
        else if (a == "--think-budget" && need()) { if (!parse_i32_arg("--think-budget", argv[++i], 0, 262144, think_budget)) return 1; }
        else if (a == "--temp" && need()) { if (!parse_f32_arg("--temp", argv[++i], 0.0f, 100.0f, temp)) return 1; }
        else if (a == "--top-p" && need()) { if (!parse_f32_arg("--top-p", argv[++i], 1e-4f, 1.0f, top_p)) return 1; }
        else if (a == "--top-k" && need()) { if (!parse_i32_arg("--top-k", argv[++i], 0, 2000000, top_k)) return 1; }
        else if (a == "--presence-penalty" && need()) { if (!parse_f32_arg("--presence-penalty", argv[++i], -20.0f, 20.0f, pres_pen)) return 1; }
        else if (a == "--seed" && need()) { if (!parse_u64_arg("--seed", argv[++i], seed)) return 1; }
        else if (a == "--serve" && need()) { if (!parse_i32_arg("--serve", argv[++i], 1, 65535, serve_port)) return 1; }
        else if (a == "--host" && need()) host = argv[++i];
        else {
            std::fprintf(stderr, "[ERROR] Unknown or incomplete CLI flag: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty() || tok_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }
    if (serve_port != 0 && (serve_port < 1 || serve_port > 65535)) {
        std::fprintf(stderr, "[ERROR] Invalid --serve port: %d (expected 1..65535)\n", serve_port);
        return 1;
    }

    std::fprintf(stderr, "[qwen35-Cuckoo-cpu] Loading %s (threads=%d, ctx=%d, SIMD=%s)...\n",
                 model_path.c_str(), n_threads, max_ctx, cuckoo_simd_name());
    CuckooEngine *eng = cuckoo_load(model_path.c_str(), tok_path.c_str(), n_threads, max_ctx);
    if (!eng) {
        std::fprintf(stderr, "[ERROR] %s\n", cuckoo_last_error(nullptr));
        return 1;
    }
    if (!mtp_path.empty() && cuckoo_load_mtp(eng, mtp_path.c_str()) != 0) {
        std::fprintf(stderr, "[WARN] MTP load failed: %s\n", cuckoo_last_error(eng));
    }
    if (low_prio) {
        cuckoo_set_low_priority(eng, 1);
    }
    cuckoo_set_fast_prefill(eng, fast_prefill);
    if (!sys_prompt.empty()) {
        int32_t cached = cuckoo_set_system_prompt(eng, sys_prompt.c_str());
        if (cached < 0) {
            std::fprintf(stderr, "[ERROR] %s\n", cuckoo_last_error(eng));
            cuckoo_free(eng);
            return 1;
        }
        std::fprintf(stderr, "[qwen35-Cuckoo-cpu] Cached system prompt (%d tokens)\n", cached);
    }

    if (serve_port > 0) {
        std::string mname = model_path;
        size_t sl = mname.find_last_of("/\\");
        if (sl != std::string::npos) mname = mname.substr(sl + 1);
        int rc = cuckoo::run_http_server(eng, mname, host, serve_port, enable_think);
        cuckoo_free(eng);
        return rc;
    }

    auto make_params = [&](int th) -> CuckooGenParams {
        CuckooGenParams p = cuckoo_default_params(th);
        p.use_mtp = use_mtp;
        p.max_think_tokens = think_budget;
        if (max_new >= 0) p.max_new_tokens = max_new;
        if (temp >= 0.0f) p.temperature = temp;
        if (top_p > 0.0f) p.top_p = top_p;
        if (top_k >= 0) p.top_k = top_k;
        if (pres_pen > -1e8f) p.presence_penalty = pres_pen;
        p.seed = seed;
        return p;
    };
    CuckooGenParams gp = make_params(enable_think);

    auto print_cb = [](const char *piece, size_t len, void *) -> int {
        std::fwrite(piece, 1, len, stdout);
        std::fflush(stdout);
        return 0;
    };

    if (!one_shot.empty()) {
        CuckooStats st {};
        int32_t rc_gen = cuckoo_generate(eng, one_shot.c_str(), 0, &gp, print_cb, nullptr, nullptr, 0, &st);
        if (rc_gen < 0) {
            std::fprintf(stderr, "\n[ERROR] %s\n", cuckoo_last_error(eng));
            cuckoo_free(eng);
            return 1;
        }
        std::fprintf(stderr, "\n[stats] prompt=%d (cached=%d) | gen=%d | mtp=%d/%d | prefill=%.1fms | decode=%.1fms (%.2f tok/s)\n",
                     st.prompt_tokens, st.cached_tokens, st.generated_tokens, st.mtp_accepted_tokens, st.mtp_drafted_tokens,
                     st.prefill_ms, st.decode_ms, st.tokens_per_sec);
    } else {
        std::fprintf(stderr, "Interactive mode (type '/reset' to clear chat, '/think' or '/nothink', '/quit' to exit):\n");
        std::string line;
        while (true) {
            std::fprintf(stderr, "\n> ");
            if (!std::getline(std::cin, line)) break;
            if (line == "/quit" || line == "/exit") break;
            if (line == "/reset") { cuckoo_reset_chat(eng); std::fprintf(stderr, "[chat reset]\n"); continue; }
            if (line == "/think") { gp = make_params(1); std::fprintf(stderr, "[mode: think]\n"); continue; }
            if (line == "/nothink") { gp = make_params(0); std::fprintf(stderr, "[mode: no_think]\n"); continue; }
            if (line.empty()) continue;
            CuckooStats st {};
            int32_t rc_gen = cuckoo_generate(eng, line.c_str(), 1, &gp, print_cb, nullptr, nullptr, 0, &st);
            if (rc_gen < 0) {
                std::fprintf(stderr, "\n[ERROR] %s\n", cuckoo_last_error(eng));
            } else {
                std::fprintf(stderr, "\n[%.2f tok/s | gen=%d]\n", st.tokens_per_sec, st.generated_tokens);
            }
        }
    }

    cuckoo_free(eng);
    return 0;
}
