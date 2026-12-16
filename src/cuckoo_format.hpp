/*
 * cuckoo_format.hpp — Zero-dependency binary weight container (`SPH4CPU` v4) & JSON parser
 * =========================================================================================
 * Binary file layout (little-endian, 64-byte aligned tensor payload for zero-copy mmap):
 *   Offset  0 ..  7 : Magic bytes "SPH4CPU\0" (8 bytes)
 *   Offset  8 .. 11 : uint32_t format version (must be 4)
 *   Offset 12 .. 15 : uint32_t JSON header length in bytes (`hlen`)
 *   Offset 16 ..    : UTF-8 JSON metadata (`arch`, `lut16`, optional `vq256`, `tensors[]`)
 *   Aligned to 64B  : Raw tensor byte buffers (`payload_off = align64(16 + hlen)`)
 *
 * Memory Ownership:
 *   `SphFile` owns an OS read-only memory mapping (`MMapFile`: Win32 `MapViewOfFile` or
 *   POSIX `mmap`). Every `TensorView::ptr` points directly into that mapped region with
 *   zero heap copies and remains valid for the lifetime of `SphFile`.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace cuckoo {

// ---- Minimalist self-contained JSON value & parser (handles headers + tokenizer.json + HTTP) ----
struct JVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::unordered_map<std::string, JVal> obj;

    bool has(const std::string &k) const { return type == J_OBJ && obj.find(k) != obj.end(); }
    const JVal &at(const std::string &k) const {
        static const JVal null_v;
        if (type != J_OBJ) return null_v;
        auto it = obj.find(k);
        return it == obj.end() ? null_v : it->second;
    }
    int64_t as_i64(int64_t def = 0) const {
        if (type != J_NUM || !std::isfinite(num)) return def;
        if (num <= -9223372036854775808.0) return std::numeric_limits<int64_t>::min();
        if (num >=  9223372036854775808.0) return std::numeric_limits<int64_t>::max();
        return static_cast<int64_t>(num);
    }
    double  as_f64(double def = 0.0) const { return (type == J_NUM && std::isfinite(num)) ? num : def; }
    bool    as_bool(bool def = false) const { return type == J_BOOL ? b : def; }
    const std::string &as_str() const { static const std::string empty; return type == J_STR ? str : empty; }
};

class JParser {
    static constexpr int MAX_DEPTH = 64;
    const char *p_;
    const char *end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }
    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp > 0x10FFFFu) cp = 0xFFFDu;
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    bool parse_hex4(uint32_t &out) {
        if (p_ + 4 > end_) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }
    bool parse_str(std::string &out) {
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        while (p_ < end_) {
            char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) return false;
                char e = *p_++;
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 6 <= end_ && p_[0] == '\\' && p_[1] == 'u') {
                            p_ += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
public:
    JParser(const char *data, size_t len) : p_(data), end_(data + len) {}

    bool at_end() {
        skip_ws();
        return p_ == end_;
    }

    bool parse(JVal &v, int depth = 0) {
        if (depth > MAX_DEPTH) return false;
        skip_ws();
        if (p_ >= end_) return false;
        char c = *p_;
        if (c == '"') {
            v.type = JVal::J_STR;
            return parse_str(v.str);
        }
        if (c == '{') {
            ++p_;
            v.type = JVal::J_OBJ;
            v.obj.clear();
            skip_ws();
            if (p_ < end_ && *p_ == '}') { ++p_; return true; }
            while (p_ < end_) {
                skip_ws();
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p_ >= end_ || *p_ != ':') return false;
                ++p_;
                JVal elem;
                if (!parse(elem, depth + 1)) return false;
                v.obj[std::move(k)] = std::move(elem);
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == '}') { ++p_; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p_;
            v.type = JVal::J_ARR;
            v.arr.clear();
            skip_ws();
            if (p_ < end_ && *p_ == ']') { ++p_; return true; }
            while (p_ < end_) {
                JVal elem;
                if (!parse(elem, depth + 1)) return false;
                v.arr.push_back(std::move(elem));
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == ']') { ++p_; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && p_ + 4 <= end_ && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4; v.type = JVal::J_BOOL; v.b = true; return true;
        }
        if (c == 'f' && p_ + 5 <= end_ && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5; v.type = JVal::J_BOOL; v.b = false; return true;
        }
        if (c == 'n' && p_ + 4 <= end_ && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4; v.type = JVal::J_NULL; return true;
        }
        // Strict RFC 8259 JSON number
        const char *start = p_;
        if (*p_ == '-') ++p_;
        const char *int_start = p_;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ == int_start) return false;
        if (p_ < end_ && *p_ == '.') {
            ++p_;
            const char *frac_start = p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
            if (p_ == frac_start) return false;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            const char *exp_start = p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
            if (p_ == exp_start) return false;
        }
        std::string tmp(start, static_cast<size_t>(p_ - start));
        // Locale-independent IEEE-754 float parsing (immune to LC_NUMERIC comma decimal separator!)
        std::istringstream iss(tmp);
        iss.imbue(std::locale::classic());
        double val = 0.0;
        if (!(iss >> val) || !iss.eof() || !std::isfinite(val)) return false;
        v.type = JVal::J_NUM;
        v.num = val;
        return true;
    }
};

inline bool parse_json(const char *data, size_t len, JVal &out) {
    if (!data && len > 0) return false;
    JParser jp(data, len);
    return jp.parse(out) && jp.at_end();
}

// ---- Read-only cross-platform memory-mapped file ----
class MMapFile {
public:
    const uint8_t *data = nullptr;
    size_t size = 0;

    MMapFile() = default;
    ~MMapFile() { close(); }
    MMapFile(const MMapFile &) = delete;
    MMapFile &operator=(const MMapFile &) = delete;

    bool open(const std::string &path, std::string &err) {
        close();
#ifdef _WIN32
        hFile_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (hFile_ == INVALID_HANDLE_VALUE) { err = "CreateFileA failed: " + path; return false; }
        LARGE_INTEGER li;
        if (!GetFileSizeEx(hFile_, &li) || li.QuadPart <= 0) { err = "GetFileSizeEx failed"; close(); return false; }
        size = static_cast<size_t>(li.QuadPart);
        hMap_ = CreateFileMappingA(hFile_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap_) { err = "CreateFileMappingA failed"; close(); return false; }
        data = static_cast<const uint8_t *>(MapViewOfFile(hMap_, FILE_MAP_READ, 0, 0, 0));
        if (!data) { err = "MapViewOfFile failed"; close(); return false; }
        return true;
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) { err = "open failed: " + path; return false; }
        struct stat st {};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) { err = "fstat failed"; close(); return false; }
        size = static_cast<size_t>(st.st_size);
        void *ptr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (ptr == MAP_FAILED) { err = "mmap failed"; close(); return false; }
#ifdef MADV_WILLNEED
        (void)::madvise(ptr, size, MADV_WILLNEED);
#endif
        data = static_cast<const uint8_t *>(ptr);
        return true;
#endif
    }

    void close() {
#ifdef _WIN32
        if (data) { UnmapViewOfFile(data); data = nullptr; }
        if (hMap_) { CloseHandle(hMap_); hMap_ = nullptr; }
        if (hFile_ != INVALID_HANDLE_VALUE) { CloseHandle(hFile_); hFile_ = INVALID_HANDLE_VALUE; }
#else
        if (data) { ::munmap(const_cast<uint8_t *>(data), size); data = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        size = 0;
    }

private:
#ifdef _WIN32
    HANDLE hFile_ = INVALID_HANDLE_VALUE;
    HANDLE hMap_ = nullptr;
#else
    int fd_ = -1;
#endif
};

// ---- Tensor descriptor & SPH4CPU container ----
enum class TensorDType : uint8_t {
    F32 = 0,
    F16 = 1,
    Q4_LUT16_G64 = 2,   // 34 bytes / 64 weights (32B nibbles + 2B fp16 scale)
    Q3_VQ256_G64 = 3,   // 26 bytes / 64 weights (8B signs + 16B vq256 indices + 2B fp16 scale)
    Q8_0_G64     = 4,   // 66 bytes / 64 weights (64B int8 weights + 2B fp16 scale)
};

struct TensorView {
    std::string name;
    TensorDType dtype = TensorDType::F32;
    int32_t rows = 0;       // logical output dim (or 1D length)
    int32_t cols = 0;       // logical input dim (or 1 for 1D)
    bool    q_axis_out = false; // false => packed along cols (dot); true => stored transposed [cols, rows] packed along rows (SAXPY)
    const uint8_t *ptr = nullptr;
    size_t nbytes = 0;
};

struct ArchConfig {
    int32_t n_layers = 32;
    int32_t hidden_size = 2560;
    int32_t intermediate_size = 9216;
    int32_t n_heads = 16;
    int32_t n_kv_heads = 4;
    int32_t head_dim = 256;
    int32_t rotary_dim = 64;
    float   rope_base = 10000000.0f;
    float   rms_eps = 1e-6f;
    int32_t full_attn_interval = 4;
    int32_t dn_key_heads = 16;
    int32_t dn_val_heads = 32;
    int32_t dn_hd = 128;
    int32_t conv_k = 4;
    int32_t vocab_size = 248320;
    bool    tie_word_embeddings = true;
    bool    ln_absorbed = true;
    bool    has_mtp = false;
    bool    w_down_fwht64 = false;
};

struct SphFile {
    MMapFile mmap;
    ArchConfig arch;
    float lut16[16] = {};
    float vq256[256 * 4] = {};
    bool  has_vq256 = false;
    std::unordered_map<std::string, TensorView> tensors;

    bool load(const std::string &path, std::string &err) {
        if (!mmap.open(path, err)) return false;
        if (mmap.size < 16 || std::memcmp(mmap.data, "SPH4CPU\0", 8) != 0) {
            err = "Invalid SPH4CPU magic in " + path;
            return false;
        }
        uint32_t ver = 0, hlen = 0;
        std::memcpy(&ver, mmap.data + 8, 4);
        std::memcpy(&hlen, mmap.data + 12, 4);
        if (ver != 4 || 16ULL + hlen > mmap.size) {
            err = "Unsupported SPH4CPU version or truncated header";
            return false;
        }
        JVal hdr;
        if (!parse_json(reinterpret_cast<const char *>(mmap.data + 16), hlen, hdr) || hdr.type != JVal::J_OBJ) {
            err = "Failed to parse SPH4CPU JSON header";
            return false;
        }
        size_t payload_off = ((16ULL + hlen) + 63ULL) & ~63ULL;
        if (payload_off > mmap.size) { err = "Payload offset out of range"; return false; }

        const JVal &a = hdr.at("arch");
        if (a.type == JVal::J_OBJ) {
            arch.n_layers           = int32_t(a.at("n_layers").as_i64(32));
            arch.hidden_size        = int32_t(a.at("hidden_size").as_i64(2560));
            arch.intermediate_size  = int32_t(a.at("intermediate_size").as_i64(9216));
            arch.n_heads            = int32_t(a.at("n_heads").as_i64(16));
            arch.n_kv_heads         = int32_t(a.at("n_kv_heads").as_i64(4));
            arch.head_dim           = int32_t(a.at("head_dim").as_i64(256));
            arch.rotary_dim         = int32_t(a.at("rotary_dim").as_i64(64));
            arch.rope_base          = float(a.at("rope_base").as_f64(10000000.0));
            arch.rms_eps            = float(a.at("rms_eps").as_f64(1e-6));
            arch.full_attn_interval = int32_t(a.at("full_attn_interval").as_i64(4));
            arch.dn_key_heads       = int32_t(a.at("dn_key_heads").as_i64(16));
            arch.dn_val_heads       = int32_t(a.at("dn_val_heads").as_i64(32));
            arch.dn_hd              = int32_t(a.at("dn_hd").as_i64(128));
            arch.conv_k             = int32_t(a.at("conv_k").as_i64(4));
            arch.vocab_size         = int32_t(a.at("vocab_size").as_i64(248320));
            arch.tie_word_embeddings= a.at("tie_word_embeddings").as_bool(true);
            arch.ln_absorbed        = a.at("ln_absorbed").as_bool(true);
            arch.has_mtp            = a.at("has_mtp").as_bool(false);
            arch.w_down_fwht64      = a.at("w_down_fwht64").as_bool(false);
        }

        has_vq256 = false;
        const JVal &jlut = hdr.at("lut16");
        if (jlut.type == JVal::J_ARR && jlut.arr.size() == 16) {
            for (int i = 0; i < 16; ++i) {
                if (jlut.arr[size_t(i)].type != JVal::J_NUM || !std::isfinite(jlut.arr[size_t(i)].num)) {
                    err = "Non-numeric or non-finite lut16 entry in header";
                    return false;
                }
                lut16[i] = float(jlut.arr[size_t(i)].num);
            }
        }
        const JVal &jvq = hdr.at("vq256");
        if (jvq.type == JVal::J_ARR && jvq.arr.size() == 1024) {
            for (int i = 0; i < 1024; ++i) {
                if (jvq.arr[size_t(i)].type != JVal::J_NUM || !std::isfinite(jvq.arr[size_t(i)].num)) {
                    err = "Non-numeric or non-finite vq256 entry in header";
                    return false;
                }
                vq256[i] = float(jvq.arr[size_t(i)].num);
            }
            has_vq256 = true;
        }

        const JVal &jts = hdr.at("tensors");
        if (jts.type != JVal::J_ARR) { err = "Missing tensors table in header"; return false; }
        tensors.clear();
        for (const auto &jt : jts.arr) {
            if (jt.type != JVal::J_OBJ) { err = "Malformed tensor entry in header"; return false; }
            TensorView tv;
            tv.name = jt.at("name").as_str();
            if (tv.name.empty()) { err = "Empty tensor name in header"; return false; }
            if (tensors.find(tv.name) != tensors.end()) { err = "Duplicate tensor name in header: " + tv.name; return false; }
            const std::string &dt = jt.at("dtype").as_str();
            if (dt == "f32") tv.dtype = TensorDType::F32;
            else if (dt == "f16") tv.dtype = TensorDType::F16;
            else if (dt == "q4_lut16_g64") tv.dtype = TensorDType::Q4_LUT16_G64;
            else if (dt == "q3_vq256_g64") tv.dtype = TensorDType::Q3_VQ256_G64;
            else if (dt == "q8_0_g64")     tv.dtype = TensorDType::Q8_0_G64;
            else { err = "Unknown tensor dtype: " + dt; return false; }

            const JVal &sh = jt.at("shape");
            if (sh.type != JVal::J_ARR || sh.arr.empty()) {
                err = "Missing/invalid tensor shape: " + tv.name;
                return false;
            }
            int64_t r64 = sh.arr[0].as_i64(-1);
            int64_t c64 = (sh.arr.size() >= 2) ? sh.arr[1].as_i64(-1) : 1;
            if (r64 <= 0 || c64 <= 0 || r64 > 10000000 || c64 > 10000000) {
                err = "Invalid tensor dimensions: " + tv.name;
                return false;
            }
            tv.rows = int32_t(r64);
            tv.cols = int32_t(c64);
            tv.q_axis_out = (jt.at("q_axis").as_str() == "out");

            int64_t off64 = jt.at("offset").as_i64(-1);
            int64_t nb64  = jt.at("nbytes").as_i64(-1);
            if (off64 < 0 || nb64 < 0) {
                err = "Negative tensor offset/nbytes: " + tv.name;
                return false;
            }
            size_t off = static_cast<size_t>(off64);
            tv.nbytes = static_cast<size_t>(nb64);
            if (off > mmap.size - payload_off || tv.nbytes > mmap.size - payload_off - off) {
                err = "Tensor out of file bounds: " + tv.name;
                return false;
            }

            // Verify dtype alignment and exact minimum byte payload for logical shape
            uint64_t req_bytes = 0;
            size_t abs_off = payload_off + off;
            if (tv.dtype == TensorDType::F32) {
                if ((abs_off & 3u) != 0) { err = "Unaligned F32 tensor: " + tv.name; return false; }
                req_bytes = uint64_t(r64) * uint64_t(c64) * 4ULL;
            } else if (tv.dtype == TensorDType::F16) {
                if ((abs_off & 1u) != 0) { err = "Unaligned F16 tensor: " + tv.name; return false; }
                req_bytes = uint64_t(r64) * uint64_t(c64) * 2ULL;
            } else {
                uint64_t inner = tv.q_axis_out ? uint64_t(r64) : uint64_t(c64);
                uint64_t outer = tv.q_axis_out ? uint64_t(c64) : uint64_t(r64);
                if (inner == 0 || (inner % 64ULL) != 0) {
                    err = "Quantized inner dim not multiple of 64: " + tv.name;
                    return false;
                }
                uint64_t blk_bytes = (tv.dtype == TensorDType::Q4_LUT16_G64) ? 34ULL
                                   : (tv.dtype == TensorDType::Q8_0_G64)     ? 66ULL
                                                                             : 26ULL;
                if (tv.dtype == TensorDType::Q3_VQ256_G64 && !has_vq256) {
                    err = "Q3_VQ256 tensor requires vq256 codebook in header: " + tv.name;
                    return false;
                }
                req_bytes = outer * (inner / 64ULL) * blk_bytes;
            }
            if (uint64_t(tv.nbytes) < req_bytes) {
                err = "Truncated tensor payload: " + tv.name;
                return false;
            }

            tv.ptr = mmap.data + abs_off;
            tensors[tv.name] = tv;
        }
        return true;
    }

    const TensorView *find(const std::string &name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

} // namespace cuckoo
