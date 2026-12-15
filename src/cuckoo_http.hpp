/*
 * cuckoo_http.hpp — Minimal zero-dependency OpenAI-compatible HTTP server (`127.0.0.1`)
 * ======================================================================================
 * Uses native Winsock2 on Windows (`ws2_32.lib`) and POSIX sockets on macOS/Linux.
 * Hardened with 30s recv/send timeouts, 4 MiB body cap, overflow-safe `Content-Length`,
 * and `SIGPIPE` suppression (`SO_NOSIGPIPE` / `MSG_NOSIGNAL`) for SSE stream disconnects.
 *
 * Endpoints:
 *   GET  /health
 *   GET  /v1/models
 *   POST /v1/chat/completions  (stream: false / true SSE, enable_thinking: false / true)
 */
#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  ifdef _MSC_VER
#    pragma comment(lib, "ws2_32.lib")
#  endif
using sock_t = SOCKET;
static inline void sock_close(sock_t s) { closesocket(s); }
static inline bool sock_valid(sock_t s) { return s != INVALID_SOCKET; }
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <sys/socket.h>
#  include <sys/time.h>
#  include <unistd.h>
using sock_t = int;
static inline void sock_close(sock_t s) { ::close(s); }
static inline bool sock_valid(sock_t s) { return s >= 0; }
#endif

#include "../include/cuckoo_api.h"
#include "cuckoo_format.hpp"

namespace cuckoo {

inline std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", int(c));
                    out += buf;
                } else {
                    out.push_back(char(c));
                }
        }
    }
    return out;
}

inline void configure_client_socket(sock_t fd) {
#ifdef _WIN32
    DWORD timeout_ms = 30000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&timeout_ms), sizeof(timeout_ms));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char *>(&timeout_ms), sizeof(timeout_ms));
#else
    struct timeval tv {};
    tv.tv_sec = 30;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#  ifdef SO_NOSIGPIPE
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#  endif
#endif
}

inline bool send_all(sock_t fd, const char *data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        int chunk = int(std::min<size_t>(len - sent, 1048576u));
        int n = send(fd, data + sent, chunk, 0);
#else
        int flags = 0;
#  ifdef MSG_NOSIGNAL
        flags |= MSG_NOSIGNAL;
#  endif
        ssize_t n = ::send(fd, data + sent, len - sent, flags);
#endif
        if (n <= 0) return false;
        sent += size_t(n);
    }
    return true;
}

inline bool read_http_request(sock_t fd, std::string &method, std::string &path, std::string &body) {
    constexpr size_t MAX_HEADER_BYTES = 64 * 1024;
    constexpr size_t MAX_BODY_BYTES   = 4 * 1024 * 1024;
    std::string raw;
    char buf[4096];
    size_t header_end = std::string::npos;
    size_t content_len = 0;

    while (raw.size() < MAX_HEADER_BYTES + MAX_BODY_BYTES) {
#ifdef _WIN32
        int n = recv(fd, buf, sizeof(buf), 0);
#else
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
#endif
        if (n <= 0) break;
        raw.append(buf, size_t(n));
        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end == std::string::npos) {
                if (raw.size() > MAX_HEADER_BYTES) return false;
            } else {
                std::string hdrs = raw.substr(0, header_end);
                for (char &c : hdrs) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
                // Match Content-Length strictly at header line start
                size_t cl = hdrs.find("\r\ncontent-length:");
                if (cl != std::string::npos) {
                    const char *val_p = hdrs.c_str() + cl + 17;
                    while (*val_p == ' ' || *val_p == '\t') ++val_p;
                    if (*val_p < '0' || *val_p > '9') return false;
                    errno = 0;
                    char *ep = nullptr;
                    unsigned long long cl_v = std::strtoull(val_p, &ep, 10);
                    if (errno != 0 || ep == val_p || cl_v > MAX_BODY_BYTES) return false;
                    content_len = size_t(cl_v);
                }
            }
        }
        if (header_end != std::string::npos && raw.size() >= header_end + 4 &&
            raw.size() - (header_end + 4) >= content_len) {
            break;
        }
    }
    if (header_end == std::string::npos) return false;
    if (raw.size() < header_end + 4 || raw.size() - (header_end + 4) < content_len) return false;

    size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos || line_end > header_end) line_end = header_end;
    size_t sp1 = raw.find(' ');
    size_t sp2 = (sp1 != std::string::npos && sp1 < line_end) ? raw.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos || sp2 >= line_end) return false;

    method = raw.substr(0, sp1);
    path = raw.substr(sp1 + 1, sp2 - sp1 - 1);
    body = raw.substr(header_end + 4, content_len);
    return true;
}

inline void send_json_resp(sock_t fd, int status, const std::string &json_body) {
    const char *status_txt = "400 Bad Request";
    if (status == 200) status_txt = "200 OK";
    else if (status == 404) status_txt = "404 Not Found";
    else if (status == 405) status_txt = "405 Method Not Allowed";
    else if (status == 500) status_txt = "500 Internal Server Error";
    std::string resp = std::string("HTTP/1.1 ") + status_txt +
        "\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: " +
        std::to_string(json_body.size()) + "\r\nConnection: close\r\n\r\n" + json_body;
    send_all(fd, resp.data(), resp.size());
}

inline int run_http_server(CuckooEngine *eng, const std::string &model_name, const std::string &host, int port, int default_think) {
    if (!eng || port < 1 || port > 65535) {
        std::fprintf(stderr, "[HTTP] Invalid engine or port (%d)\n", port);
        return 1;
    }
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "[HTTP] WSAStartup failed\n");
        return 1;
    }
    auto cleanup_wsa = []() { WSACleanup(); };
#else
    auto cleanup_wsa = []() {};
#endif
    sock_t srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (!sock_valid(srv)) {
        std::fprintf(stderr, "[HTTP] socket() failed\n");
        cleanup_wsa();
        return 1;
    }
    int opt = 1;
#ifdef _WIN32
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&opt), sizeof(opt));
#else
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif
    sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    std::string bind_ip = (host == "localhost") ? "127.0.0.1" : host;
    if (inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "[HTTP] Invalid IPv4 host address: %s\n", host.c_str());
        sock_close(srv);
        cleanup_wsa();
        return 1;
    }

    if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 || ::listen(srv, 16) != 0) {
        std::fprintf(stderr, "[HTTP] bind/listen failed on %s:%d\n", bind_ip.c_str(), port);
        sock_close(srv);
        cleanup_wsa();
        return 1;
    }
    std::fprintf(stderr, "[qwen35-Cuckoo-cpu] OpenAI-compatible HTTP listening on http://%s:%d (SIMD=%s, default_think=%d)\n",
                 bind_ip.c_str(), port, cuckoo_simd_name(), default_think);

    bool had_req_sys = false;
    for (;;) {
        sock_t cli = ::accept(srv, nullptr, nullptr);
        if (!sock_valid(cli)) continue;
        configure_client_socket(cli);

        std::string method, path, body;
        if (!read_http_request(cli, method, path, body)) { sock_close(cli); continue; }

        if (method == "OPTIONS") {
            const char *opt_resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n";
            send_all(cli, opt_resp, std::strlen(opt_resp));
            sock_close(cli);
            continue;
        }
        if (path == "/health") {
            if (method != "GET") {
                send_json_resp(cli, 405, "{\"error\":\"method not allowed\"}");
            } else {
                send_json_resp(cli, 200, std::string("{\"status\":\"ok\",\"simd\":\"") + cuckoo_simd_name() + "\"}");
            }
            sock_close(cli);
            continue;
        }
        if (path == "/v1/models") {
            if (method != "GET") {
                send_json_resp(cli, 405, "{\"error\":\"method not allowed\"}");
            } else {
                send_json_resp(cli, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_name) + "\",\"object\":\"model\"}]}");
            }
            sock_close(cli);
            continue;
        }
        if (path == "/v1/chat/completions" && method != "POST") {
            send_json_resp(cli, 405, "{\"error\":\"method not allowed\"}");
            sock_close(cli);
            continue;
        }
        if (method == "POST" && path == "/v1/chat/completions") {
            JVal req;
            if (!parse_json(body.data(), body.size(), req) || req.type != JVal::J_OBJ) {
                send_json_resp(cli, 400, "{\"error\":\"invalid JSON\"}");
                sock_close(cli);
                continue;
            }
            bool stream = req.at("stream").as_bool(false);
            int think = req.has("enable_thinking") ? (req.at("enable_thinking").as_bool(false) ? 1 : 0) : default_think;
            CuckooGenParams gp = cuckoo_default_params(think);
            if (req.has("max_tokens")) {
                int64_t mt = req.at("max_tokens").as_i64(gp.max_new_tokens);
                gp.max_new_tokens = int32_t(std::max<int64_t>(0, std::min<int64_t>(mt, 131072)));
            }
            if (req.has("temperature")) gp.temperature = float(req.at("temperature").as_f64(gp.temperature));
            if (req.has("top_p")) gp.top_p = float(req.at("top_p").as_f64(gp.top_p));
            if (req.has("top_k")) {
                int64_t tk = req.at("top_k").as_i64(gp.top_k);
                gp.top_k = int32_t(std::max<int64_t>(0, std::min<int64_t>(tk, 2000000)));
            }
            if (req.has("presence_penalty")) gp.presence_penalty = float(req.at("presence_penalty").as_f64(gp.presence_penalty));
            if (req.has("max_think_tokens")) {
                int64_t mtt = req.at("max_think_tokens").as_i64(0);
                gp.max_think_tokens = int32_t(std::max<int64_t>(0, std::min<int64_t>(mtt, 131072)));
            }
            if (req.has("seed")) {
                int64_t sd = req.at("seed").as_i64(42);
                gp.seed = (sd >= 0) ? uint64_t(sd) : 42ULL;
            }

            std::string sys_msg, user_msg;
            const JVal &msgs = req.at("messages");
            if (msgs.type == JVal::J_ARR) {
                for (const auto &m : msgs.arr) {
                    const std::string &role = m.at("role").as_str();
                    const std::string &content = m.at("content").as_str();
                    if (role == "system") sys_msg = content;
                    else if (role == "user") user_msg = content;
                }
            }
            if (!sys_msg.empty()) {
                if (cuckoo_set_system_prompt(eng, sys_msg.c_str()) < 0) {
                    send_json_resp(cli, 400, "{\"error\":\"" + json_escape(cuckoo_last_error(eng)) + "\"}");
                    sock_close(cli);
                    continue;
                }
                had_req_sys = true;
            } else if (had_req_sys) {
                cuckoo_set_system_prompt(eng, "");
                had_req_sys = false;
            }

            CuckooStats st {};
            if (stream) {
                const char *sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                if (!send_all(cli, sse_hdr, std::strlen(sse_hdr))) { sock_close(cli); continue; }
                struct StreamCtx { sock_t fd; std::string model; } sctx { cli, model_name };
                auto cb = [](const char *piece, size_t len, void *ud) -> int {
                    auto *sc = static_cast<StreamCtx *>(ud);
                    std::string chunk = "data: {\"object\":\"chat.completion.chunk\",\"model\":\"" +
                        json_escape(sc->model) + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                        json_escape(std::string(piece, len)) + "\"}}]}\n\n";
                    return send_all(sc->fd, chunk.data(), chunk.size()) ? 0 : 1;
                };
                int32_t rc_gen = cuckoo_generate(eng, user_msg.c_str(), 0, &gp, cb, &sctx, nullptr, 0, &st);
                if (rc_gen < 0) {
                    std::string err_chunk = "data: {\"error\":\"" + json_escape(cuckoo_last_error(eng)) + "\"}\n\n";
                    send_all(cli, err_chunk.data(), err_chunk.size());
                }
                const char *done_msg = "data: [DONE]\n\n";
                send_all(cli, done_msg, std::strlen(done_msg));
            } else {
                std::string full_out;
                auto cb = [](const char *piece, size_t len, void *ud) -> int {
                    static_cast<std::string *>(ud)->append(piece, len);
                    return 0;
                };
                int32_t rc_gen = cuckoo_generate(eng, user_msg.c_str(), 0, &gp, cb, &full_out, nullptr, 0, &st);
                if (rc_gen < 0) {
                    send_json_resp(cli, 400, "{\"error\":\"" + json_escape(cuckoo_last_error(eng)) + "\"}");
                } else {
                    std::string resp = "{\"object\":\"chat.completion\",\"model\":\"" + json_escape(model_name) +
                        "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                        json_escape(full_out) + "\"},\"finish_reason\":\"stop\"}]," +
                        "\"usage\":{\"prompt_tokens\":" + std::to_string(st.prompt_tokens) +
                        ",\"completion_tokens\":" + std::to_string(st.generated_tokens) +
                        ",\"total_tokens\":" + std::to_string(st.prompt_tokens + st.generated_tokens) +
                        ",\"tokens_per_sec\":" + std::to_string(st.tokens_per_sec) + "}}";
                    send_json_resp(cli, 200, resp);
                }
            }
            sock_close(cli);
            continue;
        }
        send_json_resp(cli, 404, "{\"error\":\"unknown endpoint\"}");
        sock_close(cli);
    }
    sock_close(srv);
    cleanup_wsa();
    return 0;
}

} // namespace cuckoo
