/*
 * cuckoo_bpe.hpp — Standalone zero-dependency Byte-Level BPE tokenizer
 * =============================================================================
 * Loads a standard HuggingFace `tokenizer.json` directly (vocab + merges + added_tokens)
 * and implements:
 *   1) Reversible GPT-2 byte-to-Unicode mapping (`init_byte_tables`) so arbitrary raw
 *      bytes map bijectively onto printable UTF-8 codepoints before BPE merging.
 *   2) Pre-tokenization chunk splitting (`split_chunks`: contractions, digits, word runs,
 *      whitespace/newline lookahead, and punctuation runs) matching Qwen3.5 / GPT-4o rules.
 *   3) Priority-queue-equivalent greedy pair merging (`encode_segment`) and exact longest-match
 *      splitting around special control tokens (`<|im_start|>`, `<|im_end|>`, `<think>`, etc.).
 */
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cuckoo_format.hpp"

namespace cuckoo {

class BpeTokenizer {
public:
    int32_t eos_id = 248046;        // <|im_end|>
    int32_t eot_id = 248044;        // <|endoftext|>
    int32_t im_start_id = 248045;   // <|im_start|>
    int32_t think_open_id = 248068; // <think>
    int32_t think_close_id = 248069;// </think>

    bool load(const std::string &path, std::string &err) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { err = "Failed to open tokenizer: " + path; return false; }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string raw = oss.str();

        JVal root;
        if (!parse_json(raw.data(), raw.size(), root) || root.type != JVal::J_OBJ) {
            err = "Failed to parse tokenizer.json";
            return false;
        }
        init_byte_tables();

        const JVal &model = root.at("model");
        const JVal &vocab = model.at("vocab");
        if (vocab.type != JVal::J_OBJ) { err = "Missing model.vocab"; return false; }

        constexpr int64_t MAX_TOKEN_ID = 2000000;
        int32_t max_id = 0;
        for (const auto &kv : vocab.obj) {
            int64_t id = kv.second.as_i64(-1);
            if (id < 0 || id > MAX_TOKEN_ID) { err = "Out-of-range vocab token ID in tokenizer.json"; return false; }
            if (int32_t(id) > max_id) max_id = int32_t(id);
        }
        const JVal &added = root.at("added_tokens");
        if (added.type == JVal::J_ARR) {
            for (const auto &at : added.arr) {
                int64_t id = at.at("id").as_i64(-1);
                if (id < 0 || id > MAX_TOKEN_ID) { err = "Out-of-range added_token ID in tokenizer.json"; return false; }
                if (int32_t(id) > max_id) max_id = int32_t(id);
            }
        }

        id_to_piece_.assign(size_t(max_id) + 1, "");
        piece_to_id_.clear();
        piece_to_id_.reserve(vocab.obj.size() + 64);

        for (const auto &kv : vocab.obj) {
            int32_t id = int32_t(kv.second.as_i64(-1));
            if (id >= 0 && size_t(id) < id_to_piece_.size()) {
                piece_to_id_[kv.first] = id;
                id_to_piece_[size_t(id)] = decode_gpt2_bytes(kv.first);
            }
        }

        special_tokens_.clear();
        std::memset(special_first_byte_, 0, sizeof(special_first_byte_));
        if (added.type == JVal::J_ARR) {
            for (const auto &at : added.arr) {
                int32_t id = int32_t(at.at("id").as_i64(-1));
                const std::string &c = at.at("content").as_str();
                if (id >= 0 && size_t(id) < id_to_piece_.size() && !c.empty()) {
                    id_to_piece_[size_t(id)] = c;
                    special_tokens_.push_back({c, id});
                    special_first_byte_[static_cast<unsigned char>(c[0])] = 1;
                    if (c == "<|im_end|>") eos_id = id;
                    else if (c == "<|endoftext|>") eot_id = id;
                    else if (c == "<|im_start|>") im_start_id = id;
                    else if (c == "<think>") think_open_id = id;
                    else if (c == "</think>") think_close_id = id;
                }
            }
        }
        // Also check <think> / </think> in base vocab if not in added_tokens
        auto find_lit = [&](const std::string &s, int32_t &dst) {
            for (const auto &sp : special_tokens_) if (sp.first == s) { dst = sp.second; return; }
            auto it = piece_to_id_.find(encode_gpt2_bytes(s));
            if (it != piece_to_id_.end()) dst = it->second;
        };
        find_lit("<think>", think_open_id);
        find_lit("</think>", think_close_id);

        // Sort special tokens longest-first for greedy matching
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto &a, const auto &b) { return a.first.size() > b.first.size(); });

        const JVal &merges = model.at("merges");
        if (merges.type != JVal::J_ARR) { err = "Missing model.merges"; return false; }
        merge_rank_.clear();
        merge_rank_.reserve(merges.arr.size());
        for (size_t i = 0; i < merges.arr.size(); ++i) {
            std::string key;
            if (merges.arr[i].type == JVal::J_STR) {
                key = merges.arr[i].str;
            } else if (merges.arr[i].type == JVal::J_ARR && merges.arr[i].arr.size() == 2) {
                key = merges.arr[i].arr[0].as_str() + " " + merges.arr[i].arr[1].as_str();
            }
            if (!key.empty()) merge_rank_.emplace(std::move(key), int32_t(i));
        }
        return true;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || size_t(id) >= id_to_piece_.size()) return "";
        return id_to_piece_[size_t(id)];
    }

    std::string decode(const std::vector<int32_t> &ids) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id);
        return out;
    }

    std::vector<int32_t> encode(const std::string &text) const {
        std::vector<int32_t> out;
        size_t pos = 0, n = text.size();
        while (pos < n) {
            // Check exact added/special token match at `pos`
            int32_t sp_id = -1;
            size_t sp_len = 0;
            if (special_first_byte_[static_cast<unsigned char>(text[pos])]) {
                for (const auto &sp : special_tokens_) {
                    if (pos + sp.first.size() <= n && std::memcmp(text.data() + pos, sp.first.data(), sp.first.size()) == 0) {
                        sp_id = sp.second;
                        sp_len = sp.first.size();
                        break;
                    }
                }
            }
            if (sp_id >= 0) {
                out.push_back(sp_id);
                pos += sp_len;
                continue;
            }
            // Find next special token boundary
            size_t seg_end = n;
            for (size_t j = pos + 1; j < n; ++j) {
                if (special_first_byte_[static_cast<unsigned char>(text[j])]) {
                    bool hit = false;
                    for (const auto &sp : special_tokens_) {
                        if (j + sp.first.size() <= n && std::memcmp(text.data() + j, sp.first.data(), sp.first.size()) == 0) {
                            hit = true; break;
                        }
                    }
                    if (hit) { seg_end = j; break; }
                }
            }
            encode_segment(text.substr(pos, seg_end - pos), out);
            pos = seg_end;
        }
        return out;
    }

    // Build standard Qwen3.5 chat prompt string for single/multi-turn conversation
    static std::string format_system_prefix(const std::string &sys_prompt) {
        if (sys_prompt.empty()) return "";
        return "<|im_start|>system\n" + sys_prompt + "<|im_end|>\n";
    }

    static std::string format_user_turn(const std::string &user_prompt, bool enable_thinking) {
        std::string s = "<|im_start|>user\n" + user_prompt + "<|im_end|>\n<|im_start|>assistant\n";
        if (enable_thinking) s += "<think>\n";
        else                 s += "<think>\n\n</think>\n\n";
        return s;
    }

private:
    std::string byte_to_u8_[256];
    std::unordered_map<std::string, uint8_t> u8_to_byte_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> merge_rank_;
    std::vector<std::string> id_to_piece_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    uint8_t special_first_byte_[256] = {};

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) s.push_back(char(cp));
        else if (cp < 0x800) { s.push_back(char(0xC0 | (cp >> 6))); s.push_back(char(0x80 | (cp & 0x3F))); }
        else { s.push_back(char(0xE0 | (cp >> 12))); s.push_back(char(0x80 | ((cp >> 6) & 0x3F))); s.push_back(char(0x80 | (cp & 0x3F))); }
        return s;
    }

    void init_byte_tables() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int extra = 0;
        u8_to_byte_.clear();
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? uint32_t(b) : uint32_t(256 + extra++);
            byte_to_u8_[b] = cp_to_utf8(cp);
            u8_to_byte_[byte_to_u8_[b]] = uint8_t(b);
        }
    }

    std::string encode_gpt2_bytes(const std::string &raw) const {
        std::string out;
        out.reserve(raw.size() * 2);
        for (unsigned char b : raw) out += byte_to_u8_[b];
        return out;
    }

    std::string decode_gpt2_bytes(const std::string &gpt2) const {
        std::string out;
        size_t i = 0, n = gpt2.size();
        while (i < n) {
            unsigned char c = static_cast<unsigned char>(gpt2[i]);
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > n) len = n - i;
            std::string sym = gpt2.substr(i, len);
            auto it = u8_to_byte_.find(sym);
            if (it != u8_to_byte_.end()) out.push_back(char(it->second));
            else out += sym;
            i += len;
        }
        return out;
    }

    // Decode next UTF-8 codepoint at s[i]
    static size_t next_cp(const std::string &s, size_t i, uint32_t &cp) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) { cp = c; return 1; }
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
            return 2;
        }
        if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) | (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
            return 3;
        }
        if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07u) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) | ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) | (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
            return 4;
        }
        cp = c;
        return 1;
    }

    static bool is_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp >= 0x0400 && cp <= 0x052F) return true; // Cyrillic
        if (cp >= 0x00C0 && cp <= 0x024F) return true; // Latin Extended
        if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK
        if (cp >= 0x0370 && cp <= 0x03FF) return true; // Greek
        return false;
    }
    static bool is_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }
    static bool is_ws(uint32_t cp) { return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f'; }

    // Qwen3.5 / GPT-4o style pre-tokenizer splitter (handles letters, single digits, contractions, punct, newlines)
    static std::vector<std::string> split_chunks(const std::string &s) {
        std::vector<std::string> res;
        size_t i = 0, n = s.size();
        while (i < n) {
            // Contractions: 's 't 're 've 'm 'll 'd (case-insensitive)
            if (s[i] == '\'' && i + 1 < n) {
                char c1 = char(std::tolower(static_cast<unsigned char>(s[i + 1])));
                char c2 = (i + 2 < n) ? char(std::tolower(static_cast<unsigned char>(s[i + 2]))) : 0;
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { res.push_back(s.substr(i, 2)); i += 2; continue; }
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) { res.push_back(s.substr(i, 3)); i += 3; continue; }
            }
            uint32_t cp = 0;
            size_t len = next_cp(s, i, cp);
            // Single digit \p{N}
            if (is_digit(cp)) {
                res.push_back(s.substr(i, len));
                i += len;
                continue;
            }
            // Optional non-letter/digit/newline prefix + letters: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (is_letter(cp)) {
                size_t j = i + len;
                while (j < n) { uint32_t c2; size_t l2 = next_cp(s, j, c2); if (!is_letter(c2)) break; j += l2; }
                res.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
            if (cp != '\r' && cp != '\n' && i + len < n) {
                uint32_t c2; size_t l2 = next_cp(s, i + len, c2);
                if (is_letter(c2)) {
                    size_t j = i + len + l2;
                    while (j < n) { uint32_t c3; size_t l3 = next_cp(s, j, c3); if (!is_letter(c3)) break; j += l3; }
                    res.push_back(s.substr(i, j - i));
                    i = j;
                    continue;
                }
            }
            // Whitespace & newlines: \s*[\r\n]+ | \s+(?!\S) | \s+
            if (is_ws(cp)) {
                size_t j = i;
                size_t last_nl = std::string::npos;
                while (j < n) {
                    uint32_t c2; size_t l2 = next_cp(s, j, c2);
                    if (!is_ws(c2)) break;
                    if (c2 == '\r' || c2 == '\n') last_nl = j + l2;
                    j += l2;
                }
                if (last_nl != std::string::npos) {
                    res.push_back(s.substr(i, last_nl - i));
                    i = last_nl;
                } else if (j < n && j - i > 1) {
                    // Leave final space attached to next token (matches \s+(?!\S))
                    res.push_back(s.substr(i, j - i - 1));
                    i = j - 1;
                } else {
                    // Check if single space attaches to non-letter/digit punctuation
                    if (cp == ' ' && j < n) {
                        uint32_t c2; size_t l2 = next_cp(s, j, c2);
                        if (!is_ws(c2) && !is_letter(c2) && !is_digit(c2)) {
                            size_t k = j + l2;
                            while (k < n) {
                                uint32_t c3; size_t l3 = next_cp(s, k, c3);
                                if (is_ws(c3) || is_letter(c3) || is_digit(c3)) break;
                                k += l3;
                            }
                            while (k < n && (s[k] == '\r' || s[k] == '\n')) ++k;
                            res.push_back(s.substr(i, k - i));
                            i = k;
                            continue;
                        }
                    }
                    res.push_back(s.substr(i, j - i));
                    i = j;
                }
                continue;
            }
            // Punctuation run + trailing newlines: ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            size_t j = i + len;
            while (j < n) {
                uint32_t c2; size_t l2 = next_cp(s, j, c2);
                if (is_ws(c2) || is_letter(c2) || is_digit(c2)) break;
                j += l2;
            }
            while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
            res.push_back(s.substr(i, j - i));
            i = j;
        }
        return res;
    }

    void encode_segment(const std::string &seg, std::vector<int32_t> &out) const {
        auto chunks = split_chunks(seg);
        for (const auto &ch : chunks) {
            std::vector<std::string> syms;
            syms.reserve(ch.size());
            for (unsigned char b : ch) syms.push_back(byte_to_u8_[b]);
            while (syms.size() > 1) {
                int32_t best_rank = std::numeric_limits<int32_t>::max();
                size_t best_idx = syms.size();
                for (size_t k = 0; k + 1 < syms.size(); ++k) {
                    std::string pair_key = syms[k] + " " + syms[k + 1];
                    auto it = merge_rank_.find(pair_key);
                    if (it != merge_rank_.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx = k;
                    }
                }
                if (best_idx == syms.size()) break;
                syms[best_idx] += syms[best_idx + 1];
                syms.erase(syms.begin() + ptrdiff_t(best_idx + 1));
            }
            for (const auto &sym : syms) {
                auto it = piece_to_id_.find(sym);
                if (it != piece_to_id_.end()) out.push_back(it->second);
            }
        }
    }
};

} // namespace cuckoo
