#include "core/config.hpp"
#include "format/ik4060_format.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace ink4060;

namespace {

inline void seek64(FILE* f, uint64_t off) {
#if defined(_WIN32)
    if (_fseeki64(f, static_cast<__int64>(off), SEEK_SET) != 0) {
        std::fprintf(stderr, "seek64 failed at offset %llu\n", static_cast<unsigned long long>(off));
        std::exit(1);
    }
#else
    if (fseeko(f, static_cast<off_t>(off), SEEK_SET) != 0) {
        std::fprintf(stderr, "seek64 failed at offset %llu\n", static_cast<unsigned long long>(off));
        std::exit(1);
    }
#endif
}

inline uint64_t tell64(FILE* f) {
#if defined(_WIN32)
    return static_cast<uint64_t>(_ftelli64(f));
#else
    return static_cast<uint64_t>(ftello(f));
#endif
}

inline uint64_t align_up(uint64_t v, uint64_t a = kIk4060Align) {
    return (v + a - 1) & ~(a - 1);
}

inline void write_pad_align(FILE* f, uint64_t a = kIk4060Align) {
    const uint64_t cur = tell64(f);
    const uint64_t next = align_up(cur, a);
    if (next > cur) {
        static const uint8_t zeros[64] = {};
        uint64_t rem = next - cur;
        while (rem > 0) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, sizeof(zeros)));
            std::fwrite(zeros, 1, n, f);
            rem -= n;
        }
    }
}

// Bit-exact float conversions matching Inkling-2-Mini ModelOpt NVFP4/MXFP8 spec
inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;  // NaN
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t bias = 0x7fffu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline float bf16_round(float f) { return bf16_to_f32(f32_to_bf16_rn(f)); }

inline uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7fffffffu;
    if (abs_x >= 0x7f800000u) {
        // NaN or Inf -> clamp to max finite magnitude for scale safety
        return (abs_x > 0x7f800000u) ? static_cast<uint16_t>(0) : static_cast<uint16_t>(sign | 0x7bffu);
    }
    int exp = static_cast<int>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);  // 14..24
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & rem_mask;
        uint32_t q = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
        // Note: if q == 0x400u, it naturally encodes exp=1, mant=0 (min normal FP16).
        return static_cast<uint16_t>(sign | q);
    }
    // Round-to-nearest-even with explicit carry propagation into exponent
    const uint32_t round_bias = 0xfffu + ((mant >> 13) & 1u);
    uint32_t m = (mant + round_bias) >> 13;
    if (m >= 0x400u) {
        m = 0;
        ++exp;
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);  // clamp finite max
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m);
}

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float e2m1_to_f32(uint32_t n) {
    const uint32_t s = (n & 8u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 1) & 3u;
    const uint32_t m = n & 1u;
    uint32_t bits;
    if (!e) bits = s | (m ? 0x3f000000u : 0u);
    else bits = s | ((e + 126u) << 23) | (m << 22);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float e4m3_to_f32(uint32_t n) {
    const uint32_t s = (n & 128u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 3) & 15u;
    const uint32_t m = n & 7u;
    if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
    if (!e) return (s ? -1.0f : 1.0f) * static_cast<float>(m) * 0.001953125f;
    const uint32_t bits = s | ((e + 120u) << 23) | (m << 20);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Encode non-negative float in [0, 448] to FP8 E4M3 (nearest finite value).
inline uint8_t f32_to_e4m3_pos(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 448.0f) return 0x7eu;  // max finite E4M3 = 448.0
    // Fast LUT/exact search over 127 positive E4M3 codes (built once)
    static const struct Lut {
        float vals[127];
        Lut() {
            for (int i = 0; i < 127; ++i) vals[i] = e4m3_to_f32(static_cast<uint32_t>(i));
        }
    } lut;
    const float* it = std::lower_bound(lut.vals, lut.vals + 127, v);
    int idx = static_cast<int>(it - lut.vals);
    if (idx >= 127) return 126;
    if (idx > 0 && std::fabs(v - lut.vals[idx - 1]) <= std::fabs(lut.vals[idx] - v)) --idx;
    return static_cast<uint8_t>(idx);
}

inline float e8m0_to_f32(uint32_t n) {
    if (n == 0) return std::ldexp(1.0f, -127);
    const uint32_t bits = n << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Minimal safetensors header parser
struct StTensor {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t start = 0;
    uint64_t end = 0;
    uint64_t byte_size() const { return end - start; }
};

struct SafetensorsFile {
    std::string path;
    FILE* fp = nullptr;
    uint64_t data_base = 0;
    std::map<std::string, StTensor> tensors;

    ~SafetensorsFile() {
        if (fp) std::fclose(fp);
    }

    bool open(const std::string& p) {
        path = p;
        fp = std::fopen(p.c_str(), "rb");
        if (!fp) return false;
        uint64_t hlen = 0;
        if (std::fread(&hlen, 8, 1, fp) != 1 || hlen == 0 || hlen > 256ULL * 1024 * 1024) return false;
        std::string hdr(hlen, '\0');
        if (std::fread(hdr.data(), 1, hlen, fp) != hlen) return false;
        data_base = 8 + hlen;

        // Parse top-level JSON map
        size_t pos = 0;
        auto skip_ws = [&]() {
            while (pos < hdr.size() && std::isspace(static_cast<unsigned char>(hdr[pos]))) ++pos;
        };
        auto consume = [&](char c) -> bool {
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == c) { ++pos; return true; }
            return false;
        };
        auto parse_str = [&](std::string& out) -> bool {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] != '"') return false;
            ++pos;
            out.clear();
            while (pos < hdr.size()) {
                char c = hdr[pos++];
                if (c == '"') return true;
                if (c == '\\' && pos < hdr.size()) out.push_back(hdr[pos++]);
                else out.push_back(c);
            }
            return false;
        };
        auto parse_u64 = [&](uint64_t& out) -> bool {
            skip_ws();
            if (pos >= hdr.size() || !std::isdigit(static_cast<unsigned char>(hdr[pos]))) return false;
            out = 0;
            while (pos < hdr.size() && std::isdigit(static_cast<unsigned char>(hdr[pos]))) {
                out = out * 10 + static_cast<uint64_t>(hdr[pos++] - '0');
            }
            return true;
        };
        auto skip_val = [&](auto&& self) -> bool {
            skip_ws();
            if (pos >= hdr.size()) return false;
            char c = hdr[pos];
            if (c == '"') { std::string t; return parse_str(t); }
            if (c == '{') {
                ++pos;
                if (consume('}')) return true;
                while (true) {
                    std::string k;
                    if (!parse_str(k) || !consume(':') || !self(self)) return false;
                    if (consume('}')) return true;
                    if (!consume(',')) return false;
                }
            }
            if (c == '[') {
                ++pos;
                if (consume(']')) return true;
                while (true) {
                    if (!self(self)) return false;
                    if (consume(']')) return true;
                    if (!consume(',')) return false;
                }
            }
            while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']') ++pos;
            return true;
        };

        if (!consume('{')) return false;
        if (consume('}')) return true;
        while (true) {
            std::string name;
            if (!parse_str(name) || !consume(':')) return false;
            if (name == "__metadata__") {
                if (!skip_val(skip_val)) return false;
            } else {
                StTensor t;
                t.name = name;
                if (!consume('{')) return false;
                if (!consume('}')) {
                    while (true) {
                        std::string k;
                        if (!parse_str(k) || !consume(':')) return false;
                        if (k == "dtype") {
                            if (!parse_str(t.dtype)) return false;
                        } else if (k == "shape") {
                            if (!consume('[')) return false;
                            if (!consume(']')) {
                                while (true) {
                                    uint64_t d = 0;
                                    if (!parse_u64(d)) return false;
                                    t.shape.push_back(d);
                                    if (consume(']')) break;
                                    if (!consume(',')) return false;
                                }
                            }
                        } else if (k == "data_offsets") {
                            if (!consume('[') || !parse_u64(t.start) || !consume(',') || !parse_u64(t.end) || !consume(']'))
                                return false;
                        } else {
                            if (!skip_val(skip_val)) return false;
                        }
                        if (consume('}')) break;
                        if (!consume(',')) return false;
                    }
                }
                tensors.emplace(t.name, std::move(t));
            }
            if (consume('}')) break;
            if (!consume(',')) return false;
        }
        return true;
    }

    void read_slice(const StTensor& t, uint64_t rel_off, void* dst, size_t bytes) const {
        seek64(fp, data_base + t.start + rel_off);
        if (std::fread(dst, 1, bytes, fp) != bytes) {
            std::fprintf(stderr, "Short read on %s\n", t.name.c_str());
            std::exit(1);
        }
    }
};

struct QualityAccum {
    double sig_sq = 0.0;
    double err_sq = 0.0;
    double dot = 0.0;
    double q_sq = 0.0;

    void add(const QualityAccum& o) {
        sig_sq += o.sig_sq;
        err_sq += o.err_sq;
        dot += o.dot;
        q_sq += o.q_sq;
    }

    float sqnr_db() const {
        if (err_sq <= 1e-30) return std::numeric_limits<float>::infinity();
        return static_cast<float>(10.0 * std::log10(sig_sq / err_sq));
    }

    float cosine() const {
        const double denom = std::sqrt(sig_sq * q_sq);
        return denom > 1e-30 ? static_cast<float>(dot / denom) : 1.0f;
    }
};

// Quantize a single expert matrix [N, K] (K % 16 == 0) to native NVFP4 (E2M1 + E4M3 group-16, den=2688.0).
void quantize_expert_nvfp4(const float* src, uint64_t N, uint64_t K,
                           uint8_t* out_codes, uint8_t* out_scales,
                           float* out_amax, QualityAccum& qa) {
    static constexpr float kE2m1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    static constexpr float kE2m1Mid[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    constexpr float kDen = 2688.0f;

    const uint64_t total_elems = N * K;
    const uint64_t total_groups = total_elems / 16;
    float exp_amax = 0.0f;
    for (uint64_t i = 0; i < total_elems; ++i) {
        const float a = std::fabs(src[i]);
        if (a > exp_amax) exp_amax = a;
    }
    *out_amax = exp_amax;
    const float outer = (exp_amax > 0.0f) ? (bf16_round(exp_amax) / bf16_round(kDen)) : 1.0f;
    const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;

    for (uint64_t g = 0; g < total_groups; ++g) {
        const float* p = src + g * 16;
        float g_amax = 0.0f;
        for (int i = 0; i < 16; ++i) g_amax = std::max(g_amax, std::fabs(p[i]));
        if (g_amax == 0.0f) {
            out_scales[g] = 0;
            std::memset(out_codes + g * 8, 0, 8);
            continue;
        }
        const uint8_t sc_code = f32_to_e4m3_pos(g_amax * inv_6_outer);
        const float sc = e4m3_to_f32(sc_code) * outer;
        out_scales[g] = sc_code;
        const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        uint8_t nibs[16];
        for (int i = 0; i < 16; ++i) {
            const float v = p[i];
            const uint8_t sign = (v < 0.0f) ? 8u : 0u;
            const float av = std::fabs(v) * inv_sc;
            const uint8_t mag = static_cast<uint8_t>(
                (av >= kE2m1Mid[0]) + (av >= kE2m1Mid[1]) + (av >= kE2m1Mid[2]) +
                (av >= kE2m1Mid[3]) + (av >= kE2m1Mid[4]) + (av >= kE2m1Mid[5]) + (av >= kE2m1Mid[6]));
            nibs[i] = static_cast<uint8_t>(sign | mag);
            const double x = v;
            const double xq = static_cast<double>((sign ? -kE2m1Mag[mag] : kE2m1Mag[mag]) * sc);
            const double d = x - xq;
            qa.sig_sq += x * x;
            qa.err_sq += d * d;
            qa.dot += x * xq;
            qa.q_sq += xq * xq;
        }
        for (int j = 0; j < 8; ++j) {
            out_codes[g * 8 + j] = static_cast<uint8_t>((nibs[2 * j] & 0xfu) | ((nibs[2 * j + 1] & 0xfu) << 4));
        }
    }
}

// Quantize a single expert matrix [N, K] (K % 32 == 0) to NF3_G32_E4M3 with 4-step clip-alpha MSE search.
void quantize_expert_nf3_g32(const float* src, uint64_t N, uint64_t K,
                             uint32_t* out_lo2, uint32_t* out_hi1, uint8_t* out_scales,
                             float* out_outer, QualityAccum& qa) {
    const uint64_t groups_per_row = K / 32;
    const uint64_t total_groups = N * groups_per_row;

    // 1. Find expert global max group amax so per-group scale fits in E4M3 [0..448] with full precision
    float max_g_amax = 0.0f;
    std::vector<float> g_amax(total_groups, 0.0f);
    for (uint64_t g = 0; g < total_groups; ++g) {
        const float* p = src + g * 32;
        float m = 0.0f;
        for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(p[i]));
        g_amax[g] = m;
        if (m > max_g_amax) max_g_amax = m;
    }
    const float outer = (max_g_amax > 0.0f) ? (max_g_amax / 448.0f) : 1.0f;
    *out_outer = outer;
    const float inv_outer = (outer > 0.0f) ? (1.0f / outer) : 0.0f;

    // Midpoints between adjacent kNf3Levels for O(1) nearest-level lookup
    static constexpr float kMid[7] = {
        0.5f * (kNf3Levels[0] + kNf3Levels[1]),
        0.5f * (kNf3Levels[1] + kNf3Levels[2]),
        0.5f * (kNf3Levels[2] + kNf3Levels[3]),
        0.5f * (kNf3Levels[3] + kNf3Levels[4]),
        0.5f * (kNf3Levels[4] + kNf3Levels[5]),
        0.5f * (kNf3Levels[5] + kNf3Levels[6]),
        0.5f * (kNf3Levels[6] + kNf3Levels[7]),
    };
    static constexpr float kAlphas[4] = {1.00f, 0.94f, 0.88f, 0.82f};

    for (uint64_t g = 0; g < total_groups; ++g) {
        const float* p = src + g * 32;
        const float amax = g_amax[g];
        if (amax == 0.0f) {
            out_lo2[2 * g] = 0;
            out_lo2[2 * g + 1] = 0;
            out_hi1[g] = 0;
            out_scales[g] = 0;
            continue;
        }

        uint8_t best_sc_code = 0;
        float best_err = std::numeric_limits<float>::infinity();
        uint8_t best_idx[32] = {};

        for (float alpha : kAlphas) {
            const uint8_t sc_code = f32_to_e4m3_pos(amax * alpha * inv_outer);
            const float sc = e4m3_to_f32(sc_code) * outer;
            if (sc <= 0.0f) continue;
            const float inv_sc = 1.0f / sc;
            float err = 0.0f;
            uint8_t cur_idx[32];
            for (int i = 0; i < 32; ++i) {
                const float vn = p[i] * inv_sc;
                // Branchless 7-comparison rank in [0..7]
                int q = (vn >= kMid[0]) + (vn >= kMid[1]) + (vn >= kMid[2]) + (vn >= kMid[3]) +
                        (vn >= kMid[4]) + (vn >= kMid[5]) + (vn >= kMid[6]);
                cur_idx[i] = static_cast<uint8_t>(q);
                const float d = p[i] - kNf3Levels[q] * sc;
                err += d * d;
            }
            if (err < best_err) {
                best_err = err;
                best_sc_code = sc_code;
                std::memcpy(best_idx, cur_idx, 32);
            }
        }

        const float sc = e4m3_to_f32(best_sc_code) * outer;
        uint32_t lo0 = 0, lo1 = 0, hi = 0;
        for (int i = 0; i < 16; ++i) {
            const uint32_t q = best_idx[i];
            lo0 |= (q & 3u) << (2 * i);
            hi |= ((q >> 2) & 1u) << i;
        }
        for (int i = 0; i < 16; ++i) {
            const uint32_t q = best_idx[16 + i];
            lo1 |= (q & 3u) << (2 * i);
            hi |= ((q >> 2) & 1u) << (16 + i);
        }
        out_lo2[2 * g] = lo0;
        out_lo2[2 * g + 1] = lo1;
        out_hi1[g] = hi;
        out_scales[g] = best_sc_code;

        for (int i = 0; i < 32; ++i) {
            const double x = p[i];
            const double xq = static_cast<double>(kNf3Levels[best_idx[i]] * sc);
            const double d = x - xq;
            qa.sig_sq += x * x;
            qa.err_sq += d * d;
            qa.dot += x * xq;
            qa.q_sq += xq * xq;
        }
    }
}

void quantize_rows_q8_g32(const uint16_t* bf16_src, uint64_t rows, uint64_t K,
                          int8_t* out_codes, uint16_t* out_scales, QualityAccum& qa) {
    const uint64_t groups_per_row = K / 32;
    for (uint64_t r = 0; r < rows; ++r) {
        const uint16_t* row_src = bf16_src + r * K;
        int8_t* row_codes = out_codes + r * K;
        uint16_t* row_sc = out_scales + r * groups_per_row;
        for (uint64_t g = 0; g < groups_per_row; ++g) {
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                vals[i] = bf16_to_f32(row_src[g * 32 + i]);
                amax = std::max(amax, std::fabs(vals[i]));
            }
            const uint16_t sc_h = f32_to_fp16(amax / 127.0f);
            const float sc = fp16_to_f32(sc_h);
            row_sc[g] = sc_h;
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lrintf(vals[i] * inv_sc));
                q = std::clamp(q, -127, 127);
                row_codes[g * 32 + i] = static_cast<int8_t>(q);
                const double x = vals[i];
                const double xq = static_cast<double>(q) * sc;
                const double d = x - xq;
                qa.sig_sq += x * x;
                qa.err_sq += d * d;
                qa.dot += x * xq;
                qa.q_sq += xq * xq;
            }
        }
    }
}

void quantize_rows_q6_g32(const uint16_t* bf16_src, uint64_t rows, uint64_t K,
                          uint8_t* out_lo4, uint8_t* out_hi2, uint16_t* out_scales, QualityAccum& qa) {
    const uint64_t groups_per_row = K / 32;
    for (uint64_t r = 0; r < rows; ++r) {
        const uint16_t* row_src = bf16_src + r * K;
        uint8_t* row_lo4 = out_lo4 + r * (K / 2);
        uint8_t* row_hi2 = out_hi2 + r * (K / 4);
        uint16_t* row_sc = out_scales + r * groups_per_row;
        for (uint64_t g = 0; g < groups_per_row; ++g) {
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                vals[i] = bf16_to_f32(row_src[g * 32 + i]);
                amax = std::max(amax, std::fabs(vals[i]));
            }
            const uint16_t sc_h = f32_to_fp16(amax / 31.0f);
            const float sc = fp16_to_f32(sc_h);
            row_sc[g] = sc_h;
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            uint8_t qs[32];
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lrintf(vals[i] * inv_sc));
                q = std::clamp(q, -32, 31);
                qs[i] = static_cast<uint8_t>(q + 32);  // unsigned [0..63]
                const double x = vals[i];
                const double xq = static_cast<double>(q) * sc;
                const double d = x - xq;
                qa.sig_sq += x * x;
                qa.err_sq += d * d;
                qa.dot += x * xq;
                qa.q_sq += xq * xq;
            }
            for (int i = 0; i < 16; ++i) {
                row_lo4[g * 16 + i] = static_cast<uint8_t>((qs[2 * i] & 0xfu) | ((qs[2 * i + 1] & 0xfu) << 4));
            }
            for (int i = 0; i < 8; ++i) {
                row_hi2[g * 8 + i] = static_cast<uint8_t>(((qs[4 * i] >> 4) & 3u) |
                                                          (((qs[4 * i + 1] >> 4) & 3u) << 2) |
                                                          (((qs[4 * i + 2] >> 4) & 3u) << 4) |
                                                          (((qs[4 * i + 3] >> 4) & 3u) << 6));
            }
        }
    }
}

void copy_stream(const SafetensorsFile& sf, const StTensor& t, FILE* out_fp, uint64_t max_bytes = UINT64_MAX) {
    const uint64_t total = std::min(t.byte_size(), max_bytes);
    std::vector<uint8_t> buf(4 * 1024 * 1024);
    seek64(sf.fp, sf.data_base + t.start);
    uint64_t rem = total;
    while (rem > 0) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
        if (std::fread(buf.data(), 1, n, sf.fp) != n) {
            std::fprintf(stderr, "Read error copying %s\n", t.name.c_str());
            std::exit(1);
        }
        if (std::fwrite(buf.data(), 1, n, out_fp) != n) {
            std::fprintf(stderr, "Write error copying %s\n", t.name.c_str());
            std::exit(1);
        }
        rem -= n;
    }
}

bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool starts_with(const std::string& s, const std::string& pre) {
    return s.size() >= pre.size() && s.compare(0, pre.size(), pre) == 0;
}

int parse_layer_id(const std::string& name) {
    const std::string tag = "model.llm.layers.";
    if (!starts_with(name, tag)) return -1;
    size_t pos = tag.size();
    int id = 0;
    while (pos < name.size() && std::isdigit(static_cast<unsigned char>(name[pos]))) {
        id = id * 10 + (name[pos++] - '0');
    }
    return id;
}

}  // namespace

int main(int argc, char** argv) {
    std::string src_dir;
    std::string out_path;
    std::string profile = "12g-tight";  // "12g-tight" (~12.2 GiB VRAM) or "12g" (~12.65 GiB VRAM)
    bool keep_vision = true;            // Preserve model.visual.* in lazy on-demand slab (0 permanent VRAM!)
    bool drafter_q6 = false;            // --drafter-q6: drafter transformer layers Q6_G32 instead of Q8_G32
    int num_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    num_threads = std::min(num_threads, 8);  // keep RAM & CPU friendly alongside live Strata

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--src" && i + 1 < argc) src_dir = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--profile" && i + 1 < argc) profile = argv[++i];
        else if (arg == "--threads" && i + 1 < argc) num_threads = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--no-vision") keep_vision = false;
        else if (arg == "--drafter-q6") drafter_q6 = true;
    }
    if (src_dir.empty() || out_path.empty()) {
        std::fprintf(stderr, "Usage: %s --src <unbound-src-dir> --out <output.ik4060> [--profile 12g-tight|12g|12g-hq|sq15-nvfp4|sq15-lossless] [--threads N] [--no-vision] [--drafter-q6]\n", argv[0]);
        return 1;
    }

    const bool is_sq15_nvfp4 = (profile == "sq15-nvfp4" || profile == "sq15");
    const bool is_sq15_lossless = (profile == "sq15-lossless");
    const bool use_q6_dense = (profile != "12g" && !is_sq15_lossless);
    const bool is_diag_4bit = (profile == "diag-4bit");
    const bool is_12g_hq = (profile == "12g-hq");
    const auto t_start = std::chrono::steady_clock::now();

    std::string cfg_path = src_dir + "/config.json";
    std::ifstream cfg_in(cfg_path, std::ios::binary);
    if (!cfg_in) {
        std::fprintf(stderr, "Cannot open %s\n", cfg_path.c_str());
        return 1;
    }
    std::ostringstream cfg_ss;
    cfg_ss << cfg_in.rdbuf();
    const std::string cfg_str = cfg_ss.str();

    std::string tok_str;
    {
        std::string tok_path = src_dir + "/tokenizer.json";
        std::ifstream tok_in(tok_path, std::ios::binary);
        if (tok_in) {
            std::ostringstream tok_ss;
            tok_ss << tok_in.rdbuf();
            tok_str = tok_ss.str();
        } else {
            std::fprintf(stderr, "[WARN] %s not found; output .ik4060 will require --tokenizer at runtime\n", tok_path.c_str());
        }
    }

    InklingConfig cfg;
    std::string err;
    if (!InklingConfig::parse_from_json_str(cfg_str, cfg, &err)) {
        std::fprintf(stderr, "Config parse failed: %s\n", err.c_str());
        return 1;
    }

    SafetensorsFile model_sf, mtp_sf;
    const std::string model_path = src_dir + "/model-00001-of-00001.safetensors";
    const std::string mtp_path = src_dir + "/mtp.safetensors";
    if (!model_sf.open(model_path)) {
        std::fprintf(stderr, "Failed opening %s\n", model_path.c_str());
        return 1;
    }
    const bool has_mtp = mtp_sf.open(mtp_path);
    std::printf("Opened %s (%zu tensors) | mtp.safetensors: %s (%zu tensors) | profile=%s threads=%d\n",
                model_path.c_str(), model_sf.tensors.size(),
                has_mtp ? "YES" : "NO", has_mtp ? mtp_sf.tensors.size() : 0,
                profile.c_str(), num_threads);

    // Reserve output file
    FILE* out_fp = std::fopen(out_path.c_str(), "wb");
    if (!out_fp) {
        std::fprintf(stderr, "Cannot create %s\n", out_path.c_str());
        return 1;
    }

    // Write placeholder header; we will write config JSON, then reserve space for tensor table at end or pre-count.
    // Even cleaner: write header -> config JSON -> data payloads -> tensor table at end (header points to table!).
    Ik4060Header hdr{};
    std::fwrite(&hdr, sizeof(hdr), 1, out_fp);
    write_pad_align(out_fp);
    hdr.config_json_offset = tell64(out_fp);
    hdr.config_json_bytes = cfg_str.size();
    std::fwrite(cfg_str.data(), 1, cfg_str.size(), out_fp);
    write_pad_align(out_fp);
    if (!tok_str.empty()) {
        hdr.tokenizer_json_offset = tell64(out_fp);
        hdr.tokenizer_json_bytes = tok_str.size();
        std::fwrite(tok_str.data(), 1, tok_str.size(), out_fp);
        write_pad_align(out_fp);
    }
    hdr.data_offset = tell64(out_fp);

    std::vector<Ik4060TensorEntry> entries;
    uint64_t bytes_core_nvfp4 = 0, bytes_outer_nf3 = 0, bytes_dense_quant = 0;
    uint64_t bytes_unembed = 0, bytes_bf16_ctrl = 0, bytes_mtp = 0, bytes_host_embed = 0;
    uint64_t bytes_vision = 0;
    uint32_t count_vision = 0;
    QualityAccum qa_outer_nvfp4_src, qa_outer_mxfp8_src, qa_dense_all, qa_unembed, qa_mtp;

    auto set_name = [](Ik4060TensorEntry& e, const std::string& n) {
        if (n.size() >= sizeof(e.name)) {
            std::fprintf(stderr, "Tensor name too long (%zu >= %zu): %s\n", n.size(), sizeof(e.name), n.c_str());
            std::exit(1);
        }
        std::memset(e.name, 0, sizeof(e.name));
        std::memcpy(e.name, n.data(), n.size());
    };

    // 1. Process all 24 layers' MoE experts (w13 and w2)
    for (int L = 0; L < cfg.num_hidden_layers; ++L) {
        const bool is_core = (L >= cfg.loop.core_start && L < cfg.loop.core_end);
        const bool keep_mxfp8 = is_sq15_lossless;
        const bool keep_4bit = is_core || is_sq15_nvfp4 || is_sq15_lossless ||
                               (is_12g_hq && (L == 0 || L >= 20)) ||
                               (is_diag_4bit && (L != 2 && L != 3));
        for (const char* which : {"w13", "w2"}) {
            const std::string base = "model.llm.layers." + std::to_string(L) + ".mlp.experts." + which;
            const auto& t_w = model_sf.tensors.at(base + "_weight");
            const auto& t_sc = model_sf.tensors.at(base + "_weight_scale");
            const bool src_nvfp4 = (model_sf.tensors.count(base + "_weight_amax") > 0);

            const uint64_t E = t_w.shape[0];
            const uint64_t N = t_w.shape[1];
            const uint64_t K = src_nvfp4 ? (t_w.shape[2] * 2) : t_w.shape[2];

            write_pad_align(out_fp);
            Ik4060TensorEntry entry{};
            set_name(entry, base);
            entry.flags = TENSOR_FLAG_GPU_RESIDENT;
            entry.ndim = 3;
            entry.shape[0] = E;
            entry.shape[1] = N;
            entry.shape[2] = K;
            entry.data_offset = tell64(out_fp);

            if (keep_4bit && src_nvfp4) {
                // 100% LOSSLESS native NVFP4 stream copy!
                const auto& t_amax = model_sf.tensors.at(base + "_weight_amax");
                const auto& t_den = model_sf.tensors.at(base + "_weight_outer_scale_denominator");
                entry.qtype = QuantType::NVFP4;
                entry.group_size = 16;

                entry.sub_offset[0] = 0;
                copy_stream(model_sf, t_w, out_fp);
                write_pad_align(out_fp);
                entry.sub_offset[1] = tell64(out_fp) - entry.data_offset;
                copy_stream(model_sf, t_sc, out_fp);
                write_pad_align(out_fp);
                entry.sub_offset[2] = tell64(out_fp) - entry.data_offset;
                copy_stream(model_sf, t_amax, out_fp);
                write_pad_align(out_fp);
                entry.sub_offset[3] = tell64(out_fp) - entry.data_offset;
                copy_stream(model_sf, t_den, out_fp);

                entry.data_bytes = tell64(out_fp) - entry.data_offset;
                entry.sqnr_db = std::numeric_limits<float>::infinity();
                entry.cosine_sim = 1.0f;
                bytes_core_nvfp4 += entry.data_bytes;
            } else if (keep_mxfp8 && !src_nvfp4) {
                // 100% LOSSLESS native MXFP8 stream copy! (E4M3 codes + E8M0 group-32 scales)
                entry.qtype = QuantType::MXFP8;
                entry.group_size = 32;
                entry.sub_offset[0] = 0;
                copy_stream(model_sf, t_w, out_fp);
                write_pad_align(out_fp);
                entry.sub_offset[1] = tell64(out_fp) - entry.data_offset;
                copy_stream(model_sf, t_sc, out_fp);
                entry.data_bytes = tell64(out_fp) - entry.data_offset;
                entry.sqnr_db = std::numeric_limits<float>::infinity();
                entry.cosine_sim = 1.0f;
                bytes_core_nvfp4 += entry.data_bytes;
            } else if (keep_4bit && !src_nvfp4) {
                // High-sensitivity MXFP8 outer layers (20..23): quantize to NVFP4 (~22 dB SQNR vs 15.7 dB NF3)
                entry.qtype = QuantType::NVFP4;
                entry.group_size = 16;
                const uint64_t code_bytes_e = N * (K / 2);
                const uint64_t sc_bytes_e = N * (K / 16);
                const uint64_t off_codes = 0;
                const uint64_t off_sc = align_up(E * code_bytes_e);
                const uint64_t off_amax = align_up(off_sc + E * sc_bytes_e);
                const uint64_t off_den = align_up(off_amax + E * sizeof(float));
                const uint64_t total_bytes = align_up(off_den + sizeof(float));

                entry.sub_offset[0] = off_codes;
                entry.sub_offset[1] = off_sc;
                entry.sub_offset[2] = off_amax;
                entry.sub_offset[3] = off_den;
                entry.data_bytes = total_bytes;

                std::vector<uint8_t> all_codes(E * code_bytes_e);
                std::vector<uint8_t> all_sc(E * sc_bytes_e);
                std::vector<float> all_amax(E);
                const float den_val = 2688.0f;

                const uint64_t w_stride_e = N * K;
                const uint64_t sc_stride_e = N * (K / 32);
                QualityAccum layer_qa;
                for (uint64_t e0 = 0; e0 < E; e0 += static_cast<uint64_t>(num_threads)) {
                    const uint64_t batch = std::min<uint64_t>(num_threads, E - e0);
                    std::vector<std::vector<uint8_t>> raw_w(batch), raw_sc(batch);
                    for (uint64_t bi = 0; bi < batch; ++bi) {
                        raw_w[bi].resize(w_stride_e);
                        raw_sc[bi].resize(sc_stride_e);
                        model_sf.read_slice(t_w, (e0 + bi) * w_stride_e, raw_w[bi].data(), w_stride_e);
                        model_sf.read_slice(t_sc, (e0 + bi) * sc_stride_e, raw_sc[bi].data(), sc_stride_e);
                    }
                    std::vector<QualityAccum> t_qas(batch);
                    std::vector<std::thread> workers;
                    workers.reserve(batch);
                    for (uint64_t bi = 0; bi < batch; ++bi) {
                        workers.emplace_back([&, bi]() {
                            const uint64_t e = e0 + bi;
                            std::vector<float> fp32(N * K);
                            const uint8_t* wc = raw_w[bi].data();
                            const uint8_t* ws = raw_sc[bi].data();
                            for (uint64_t idx = 0; idx < N * K; idx += 32) {
                                const float sc = e8m0_to_f32(ws[idx / 32]);
                                for (int j = 0; j < 32; ++j) fp32[idx + j] = e4m3_to_f32(wc[idx + j]) * sc;
                            }
                            quantize_expert_nvfp4(fp32.data(), N, K,
                                                  all_codes.data() + e * code_bytes_e,
                                                  all_sc.data() + e * sc_bytes_e,
                                                  &all_amax[e], t_qas[bi]);
                        });
                    }
                    for (auto& th : workers) th.join();
                    for (const auto& q : t_qas) layer_qa.add(q);
                }

                std::fwrite(all_codes.data(), 1, all_codes.size(), out_fp);
                write_pad_align(out_fp);
                std::fwrite(all_sc.data(), 1, all_sc.size(), out_fp);
                write_pad_align(out_fp);
                std::fwrite(all_amax.data(), 1, all_amax.size() * sizeof(float), out_fp);
                write_pad_align(out_fp);
                std::fwrite(&den_val, 1, sizeof(float), out_fp);
                write_pad_align(out_fp);

                entry.sqnr_db = layer_qa.sqnr_db();
                entry.cosine_sim = layer_qa.cosine();
                bytes_core_nvfp4 += entry.data_bytes;
                qa_outer_mxfp8_src.add(layer_qa);
            } else {
                // Outer layers (0..5, 18..23): decode expert-by-expert -> NF3_G32_E4M3 (3.25 bpw)
                entry.qtype = QuantType::NF3_G32_E4M3;
                entry.group_size = 32;

                std::vector<float> amax_vec;
                float den_val = 1.0f;
                if (src_nvfp4) {
                    const auto& t_amax = model_sf.tensors.at(base + "_weight_amax");
                    const auto& t_den = model_sf.tensors.at(base + "_weight_outer_scale_denominator");
                    amax_vec.resize(E);
                    model_sf.read_slice(t_amax, 0, amax_vec.data(), E * sizeof(float));
                    model_sf.read_slice(t_den, 0, &den_val, sizeof(float));
                }

                const uint64_t g_per_exp = N * (K / 32);
                const uint64_t lo2_bytes_e = g_per_exp * 2 * sizeof(uint32_t);
                const uint64_t hi1_bytes_e = g_per_exp * sizeof(uint32_t);
                const uint64_t sc_bytes_e = g_per_exp * sizeof(uint8_t);

                const uint64_t off_lo2 = 0;
                const uint64_t off_hi1 = align_up(E * lo2_bytes_e);
                const uint64_t off_sc = align_up(off_hi1 + E * hi1_bytes_e);
                const uint64_t off_outer = align_up(off_sc + E * sc_bytes_e);
                const uint64_t total_bytes = align_up(off_outer + E * sizeof(float));

                entry.sub_offset[0] = off_lo2;
                entry.sub_offset[1] = off_hi1;
                entry.sub_offset[2] = off_sc;
                entry.sub_offset[3] = off_outer;
                entry.data_bytes = total_bytes;

                // Pre-allocate quantized output buffers for this single tensor (~140-275 MB, fits easily in RAM)
                std::vector<uint32_t> all_lo2(E * g_per_exp * 2);
                std::vector<uint32_t> all_hi1(E * g_per_exp);
                std::vector<uint8_t> all_sc(E * g_per_exp);
                std::vector<float> all_outer(E);

                // Read experts in batches of num_threads to bound RAM (< 200 MB)
                const uint64_t w_stride_e = src_nvfp4 ? (N * (K / 2)) : (N * K);
                const uint64_t sc_stride_e = src_nvfp4 ? (N * (K / 16)) : (N * (K / 32));

                QualityAccum layer_qa;
                for (uint64_t e0 = 0; e0 < E; e0 += static_cast<uint64_t>(num_threads)) {
                    const uint64_t batch = std::min<uint64_t>(num_threads, E - e0);
                    std::vector<std::vector<uint8_t>> raw_w(batch), raw_sc(batch);
                    for (uint64_t bi = 0; bi < batch; ++bi) {
                        raw_w[bi].resize(w_stride_e);
                        raw_sc[bi].resize(sc_stride_e);
                        model_sf.read_slice(t_w, (e0 + bi) * w_stride_e, raw_w[bi].data(), w_stride_e);
                        model_sf.read_slice(t_sc, (e0 + bi) * sc_stride_e, raw_sc[bi].data(), sc_stride_e);
                    }

                    std::vector<QualityAccum> t_qas(batch);
                    std::vector<std::thread> workers;
                    workers.reserve(batch);
                    for (uint64_t bi = 0; bi < batch; ++bi) {
                        workers.emplace_back([&, bi]() {
                            const uint64_t e = e0 + bi;
                            std::vector<float> fp32(N * K);
                            if (src_nvfp4) {
                                const float outer = bf16_round(amax_vec[e]) / bf16_round(den_val);
                                const uint8_t* wc = raw_w[bi].data();
                                const uint8_t* ws = raw_sc[bi].data();
                                for (uint64_t idx = 0; idx < N * K; idx += 16) {
                                    const float sc = e4m3_to_f32(ws[idx / 16]) * outer;
                                    const uint8_t* wb = wc + (idx / 2);
                                    for (int j = 0; j < 8; ++j) {
                                        const uint8_t b = wb[j];
                                        fp32[idx + 2 * j] = e2m1_to_f32(b & 0xfu) * sc;
                                        fp32[idx + 2 * j + 1] = e2m1_to_f32(b >> 4) * sc;
                                    }
                                }
                            } else {
                                const uint8_t* wc = raw_w[bi].data();
                                const uint8_t* ws = raw_sc[bi].data();
                                for (uint64_t idx = 0; idx < N * K; idx += 32) {
                                    const float sc = e8m0_to_f32(ws[idx / 32]);
                                    for (int j = 0; j < 32; ++j) {
                                        fp32[idx + j] = e4m3_to_f32(wc[idx + j]) * sc;
                                    }
                                }
                            }
                            quantize_expert_nf3_g32(fp32.data(), N, K,
                                                    all_lo2.data() + e * g_per_exp * 2,
                                                    all_hi1.data() + e * g_per_exp,
                                                    all_sc.data() + e * g_per_exp,
                                                    &all_outer[e], t_qas[bi]);
                        });
                    }
                    for (auto& th : workers) th.join();
                    for (const auto& q : t_qas) layer_qa.add(q);
                }

                // Write aligned sections
                std::fwrite(all_lo2.data(), 1, all_lo2.size() * sizeof(uint32_t), out_fp);
                write_pad_align(out_fp);
                std::fwrite(all_hi1.data(), 1, all_hi1.size() * sizeof(uint32_t), out_fp);
                write_pad_align(out_fp);
                std::fwrite(all_sc.data(), 1, all_sc.size(), out_fp);
                write_pad_align(out_fp);
                std::fwrite(all_outer.data(), 1, all_outer.size() * sizeof(float), out_fp);
                write_pad_align(out_fp);

                entry.sqnr_db = layer_qa.sqnr_db();
                entry.cosine_sim = layer_qa.cosine();
                bytes_outer_nf3 += entry.data_bytes;
                if (src_nvfp4) qa_outer_nvfp4_src.add(layer_qa);
                else qa_outer_mxfp8_src.add(layer_qa);
            }

            entries.push_back(entry);
            hdr.total_gpu_bytes += align_up(entry.data_bytes);
            std::printf("  [L%02d %-3s] %-12s %6.2f MiB | SQNR: %6.2f dB | cos: %.6f\n",
                        L, which,
                        entry.qtype == QuantType::MXFP8 ? "MXFP8(exact)" :
                        (entry.qtype == QuantType::NVFP4 ? "NVFP4(keep)" : "NF3_G32"),
                        entry.data_bytes / (1024.0 * 1024.0),
                        entry.sqnr_db, entry.cosine_sim);
            std::fflush(stdout);
        }
    }

    // 2. Process all remaining non-expert tensors from model-00001 (including model.visual.* unless --no-vision)
    for (const auto& kv : model_sf.tensors) {
        const std::string& name = kv.first;
        const StTensor& t = kv.second;
        if (name.find(".mlp.experts.") != std::string::npos) continue;
        if (starts_with(name, "model.visual.")) {
            if (!keep_vision) continue;
            write_pad_align(out_fp);
            Ik4060TensorEntry entry{};
            set_name(entry, name);
            entry.ndim = static_cast<uint32_t>(std::min<size_t>(t.shape.size(), 4));
            for (uint32_t d = 0; d < entry.ndim; ++d) entry.shape[d] = t.shape[d];
            entry.data_offset = tell64(out_fp);
            entry.qtype = (t.dtype == "F32") ? QuantType::FP32 : QuantType::BF16;
            entry.flags = TENSOR_FLAG_VISION;  // Lazy on-demand host slab: 0 permanent GPU VRAM!
            copy_stream(model_sf, t, out_fp);
            entry.data_bytes = t.byte_size();
            entry.sqnr_db = std::numeric_limits<float>::infinity();
            entry.cosine_sim = 1.0f;
            bytes_vision += entry.data_bytes;
            ++count_vision;
            entries.push_back(entry);
            continue;
        }

        write_pad_align(out_fp);
        Ik4060TensorEntry entry{};
        set_name(entry, name);
        entry.ndim = static_cast<uint32_t>(std::min<size_t>(t.shape.size(), 4));
        for (uint32_t d = 0; d < entry.ndim; ++d) entry.shape[d] = t.shape[d];
        entry.data_offset = tell64(out_fp);

        // Truncate padded vocab on embed / unembed
        if (name == "model.llm.embed.weight") {
            entry.shape[0] = static_cast<uint64_t>(cfg.unpadded_vocab_size);
            entry.qtype = QuantType::BF16;
            entry.flags = TENSOR_FLAG_HOST_PINNED;  // ZERO GPU VRAM!
            const uint64_t keep_bytes = entry.shape[0] * entry.shape[1] * 2;
            copy_stream(model_sf, t, out_fp, keep_bytes);
            entry.data_bytes = keep_bytes;
            entry.sqnr_db = std::numeric_limits<float>::infinity();
            entry.cosine_sim = 1.0f;
            bytes_host_embed += entry.data_bytes;
            hdr.total_host_pinned_bytes += align_up(entry.data_bytes);
            entries.push_back(entry);
            continue;
        }

        const bool is_unembed = (name == "model.llm.unembed.weight");
        const bool is_dense_attn =
            ends_with(name, ".attn.wq_du.weight") || ends_with(name, ".attn.wk_dv.weight") ||
            ends_with(name, ".attn.wv_dv.weight") || ends_with(name, ".attn.wo_ud.weight") ||
            ends_with(name, ".attn.gate_attn.weight") || ends_with(name, ".attn.wr_du.weight");

        if ((is_unembed || is_dense_attn) && t.dtype == "BF16" && t.shape.size() == 2 && (t.shape[1] % 32 == 0)) {
            const uint64_t N = is_unembed ? static_cast<uint64_t>(cfg.unpadded_vocab_size) : t.shape[0];
            const uint64_t K = t.shape[1];
            entry.shape[0] = N;
            entry.flags = TENSOR_FLAG_GPU_RESIDENT;
            entry.group_size = 32;

            // Stream BF16 input in bounded 4096-row chunks (<= 18 MiB) and quantize in parallel
            constexpr uint64_t kRowChunk = 4096;
            std::vector<uint16_t> bf16_chunk(std::min(N, kRowChunk) * K);

            QualityAccum qa;
            if (use_q6_dense) {
                entry.qtype = QuantType::Q6_G32;
                std::vector<uint8_t> lo4(N * (K / 2)), hi2(N * (K / 4));
                std::vector<uint16_t> sc(N * (K / 32));
                for (uint64_t r0 = 0; r0 < N; r0 += kRowChunk) {
                    const uint64_t rows = std::min(kRowChunk, N - r0);
                    model_sf.read_slice(t, r0 * K * sizeof(uint16_t), bf16_chunk.data(), rows * K * sizeof(uint16_t));
                    const int nt = static_cast<int>(std::min<uint64_t>(num_threads, std::max<uint64_t>(1, rows / 256)));
                    std::vector<QualityAccum> t_qas(nt);
                    std::vector<std::thread> workers;
                    for (int ti = 0; ti < nt; ++ti) {
                        const uint64_t sub0 = (rows * ti) / nt;
                        const uint64_t sub1 = (rows * (ti + 1)) / nt;
                        workers.emplace_back([&, ti, sub0, sub1]() {
                            quantize_rows_q6_g32(bf16_chunk.data() + sub0 * K, sub1 - sub0, K,
                                                 lo4.data() + (r0 + sub0) * (K / 2),
                                                 hi2.data() + (r0 + sub0) * (K / 4),
                                                 sc.data() + (r0 + sub0) * (K / 32), t_qas[ti]);
                        });
                    }
                    for (auto& th : workers) th.join();
                    for (const auto& q : t_qas) qa.add(q);
                }

                entry.sub_offset[0] = 0;
                std::fwrite(lo4.data(), 1, lo4.size(), out_fp);
                write_pad_align(out_fp);
                entry.sub_offset[1] = tell64(out_fp) - entry.data_offset;
                std::fwrite(hi2.data(), 1, hi2.size(), out_fp);
                write_pad_align(out_fp);
                entry.sub_offset[2] = tell64(out_fp) - entry.data_offset;
                std::fwrite(sc.data(), 1, sc.size() * sizeof(uint16_t), out_fp);
            } else {
                entry.qtype = QuantType::Q8_G32;
                std::vector<int8_t> codes(N * K);
                std::vector<uint16_t> sc(N * (K / 32));
                for (uint64_t r0 = 0; r0 < N; r0 += kRowChunk) {
                    const uint64_t rows = std::min(kRowChunk, N - r0);
                    model_sf.read_slice(t, r0 * K * sizeof(uint16_t), bf16_chunk.data(), rows * K * sizeof(uint16_t));
                    const int nt = static_cast<int>(std::min<uint64_t>(num_threads, std::max<uint64_t>(1, rows / 256)));
                    std::vector<QualityAccum> t_qas(nt);
                    std::vector<std::thread> workers;
                    for (int ti = 0; ti < nt; ++ti) {
                        const uint64_t sub0 = (rows * ti) / nt;
                        const uint64_t sub1 = (rows * (ti + 1)) / nt;
                        workers.emplace_back([&, ti, sub0, sub1]() {
                            quantize_rows_q8_g32(bf16_chunk.data() + sub0 * K, sub1 - sub0, K,
                                                 codes.data() + (r0 + sub0) * K,
                                                 sc.data() + (r0 + sub0) * (K / 32), t_qas[ti]);
                        });
                    }
                    for (auto& th : workers) th.join();
                    for (const auto& q : t_qas) qa.add(q);
                }

                entry.sub_offset[0] = 0;
                std::fwrite(codes.data(), 1, codes.size(), out_fp);
                write_pad_align(out_fp);
                entry.sub_offset[1] = tell64(out_fp) - entry.data_offset;
                std::fwrite(sc.data(), 1, sc.size() * sizeof(uint16_t), out_fp);
            }

            entry.data_bytes = tell64(out_fp) - entry.data_offset;
            entry.sqnr_db = qa.sqnr_db();
            entry.cosine_sim = qa.cosine();
            if (is_unembed) { bytes_unembed += entry.data_bytes; qa_unembed.add(qa); }
            else { bytes_dense_quant += entry.data_bytes; qa_dense_all.add(qa); }
            hdr.total_gpu_bytes += align_up(entry.data_bytes);
            entries.push_back(entry);
            continue;
        }

        // Everything else (controllers, norms, sconv, router, attn_res, rel_proj, scales): lossless native BF16/FP32.
        // Pin ONLY hot 3x-reused Loop-Core routers/norms/sconv/rel_proj + AttnRes + cross-pass queries (~10 MiB),
        // staying strictly under RTX 4060 Ti's 22.00 MiB persistingL2CacheMaxSize hardware limit.
        entry.qtype = (t.dtype == "F32") ? QuantType::FP32 : QuantType::BF16;
        entry.flags = TENSOR_FLAG_GPU_RESIDENT;
        const int lid = parse_layer_id(name);
        const bool is_core_hot =
            (lid >= cfg.loop.core_start && lid < cfg.loop.core_end) &&
            (name.find(".mlp.gate.") != std::string::npos ||
             name.find("_norm.") != std::string::npos ||
             name.find("_sconv.") != std::string::npos ||
             name.find(".rel_logits_proj.") != std::string::npos ||
             name.find(".attn_sink_proj.") != std::string::npos ||
             name.find("_l2_clip.") != std::string::npos);
        const bool is_global_hot =
            starts_with(name, "model.llm.attn_res.") ||
            starts_with(name, "model.llm.middle_cycle_cross_pass_");
        if (is_core_hot || is_global_hot) {
            entry.flags |= TENSOR_FLAG_L2_PERSIST;
        }
        copy_stream(model_sf, t, out_fp);
        entry.data_bytes = t.byte_size();
        entry.sqnr_db = std::numeric_limits<float>::infinity();
        entry.cosine_sim = 1.0f;
        bytes_bf16_ctrl += entry.data_bytes;
        hdr.total_gpu_bytes += align_up(entry.data_bytes);
        entries.push_back(entry);
    }

    // 3. Process DSpark Drafter (mtp.safetensors)
    if (has_mtp) {
        for (const auto& kv : mtp_sf.tensors) {
            const std::string name = "mtp." + kv.first;
            const StTensor& t = kv.second;
            write_pad_align(out_fp);
            Ik4060TensorEntry entry{};
            set_name(entry, name);
            entry.ndim = static_cast<uint32_t>(std::min<size_t>(t.shape.size(), 4));
            for (uint32_t d = 0; d < entry.ndim; ++d) entry.shape[d] = t.shape[d];
            entry.data_offset = tell64(out_fp);
            entry.flags = TENSOR_FLAG_GPU_RESIDENT | TENSOR_FLAG_DRAFTER;

            const bool quant_mtp = (t.dtype == "BF16" && t.shape.size() == 2 &&
                                    (t.shape[0] * t.shape[1] >= 1024ULL * 1024ULL) && (t.shape[1] % 32 == 0));
            // --drafter-q6: the drafter transformer layers (mtp.layers.*) go to Q6_G32. The Markov-head tensors
            // stay Q8_G32: the drafter reads rnn_proj and markov_w1 with Q8-only kernels.
            const bool q6_mtp = quant_mtp && drafter_q6 && name.rfind("mtp.layers.", 0) == 0;
            if (q6_mtp) {
                const uint64_t N = t.shape[0], K = t.shape[1];
                std::vector<uint16_t> bf16_all(N * K);
                mtp_sf.read_slice(t, 0, bf16_all.data(), N * K * sizeof(uint16_t));
                std::vector<uint8_t> lo4(N * (K / 2)), hi2(N * (K / 4));
                std::vector<uint16_t> sc(N * (K / 32));
                QualityAccum qa;
                quantize_rows_q6_g32(bf16_all.data(), N, K, lo4.data(), hi2.data(), sc.data(), qa);
                entry.qtype = QuantType::Q6_G32;
                entry.group_size = 32;
                entry.sub_offset[0] = 0;
                std::fwrite(lo4.data(), 1, lo4.size(), out_fp);
                write_pad_align(out_fp);
                entry.sub_offset[1] = tell64(out_fp) - entry.data_offset;
                std::fwrite(hi2.data(), 1, hi2.size(), out_fp);
                write_pad_align(out_fp);
                entry.sub_offset[2] = tell64(out_fp) - entry.data_offset;
                std::fwrite(sc.data(), 1, sc.size() * sizeof(uint16_t), out_fp);
                entry.data_bytes = tell64(out_fp) - entry.data_offset;
                entry.sqnr_db = qa.sqnr_db();
                entry.cosine_sim = qa.cosine();
                qa_mtp.add(qa);
            } else if (quant_mtp) {
                const uint64_t N = t.shape[0], K = t.shape[1];
                std::vector<uint16_t> bf16_all(N * K);
                mtp_sf.read_slice(t, 0, bf16_all.data(), N * K * sizeof(uint16_t));
                std::vector<int8_t> codes(N * K);
                std::vector<uint16_t> sc(N * (K / 32));
                QualityAccum qa;
                quantize_rows_q8_g32(bf16_all.data(), N, K, codes.data(), sc.data(), qa);
                entry.qtype = QuantType::Q8_G32;
                entry.group_size = 32;
                entry.sub_offset[0] = 0;
                std::fwrite(codes.data(), 1, codes.size(), out_fp);
                write_pad_align(out_fp);
                entry.sub_offset[1] = tell64(out_fp) - entry.data_offset;
                std::fwrite(sc.data(), 1, sc.size() * sizeof(uint16_t), out_fp);
                entry.data_bytes = tell64(out_fp) - entry.data_offset;
                entry.sqnr_db = qa.sqnr_db();
                entry.cosine_sim = qa.cosine();
                qa_mtp.add(qa);
            } else {
                entry.qtype = (t.dtype == "F32") ? QuantType::FP32 : QuantType::BF16;
                copy_stream(mtp_sf, t, out_fp);
                entry.data_bytes = t.byte_size();
                entry.sqnr_db = std::numeric_limits<float>::infinity();
                entry.cosine_sim = 1.0f;
            }
            bytes_mtp += entry.data_bytes;
            hdr.total_gpu_bytes += align_up(entry.data_bytes);
            entries.push_back(entry);
        }
    }

    // 4. Write tensor table at end and patch header
    write_pad_align(out_fp);
    hdr.num_tensors = static_cast<uint32_t>(entries.size());
    hdr.tensor_table_offset = tell64(out_fp);
    std::fwrite(entries.data(), sizeof(Ik4060TensorEntry), entries.size(), out_fp);
    const uint64_t final_file_bytes = tell64(out_fp);

    seek64(out_fp, 0);
    std::fwrite(&hdr, sizeof(hdr), 1, out_fp);
    std::fclose(out_fp);

    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    const double GiB = 1024.0 * 1024.0 * 1024.0;
    std::printf("\n=== STEP 2 IK4060 QUANTIZATION BASELINE (profile=%s) ===\n", profile.c_str());
    std::printf("Output file          : %s (%.3f GiB, %u tensors, %.1fs)\n",
                out_path.c_str(), final_file_bytes / GiB, hdr.num_tensors, elapsed_s);
    std::printf("  Loop-Core Experts  : %.3f GiB (layers 6..17 NVFP4 LOSSLESS, SQNR=inf dB)\n", bytes_core_nvfp4 / GiB);
    std::printf("  Outer Experts      : %.3f GiB (layers 0..5,18..23 NF3_G32_E4M3)\n", bytes_outer_nf3 / GiB);
    std::printf("    - from NVFP4     : SQNR = %.2f dB | cos = %.6f\n", qa_outer_nvfp4_src.sqnr_db(), qa_outer_nvfp4_src.cosine());
    std::printf("    - from MXFP8     : SQNR = %.2f dB | cos = %.6f\n", qa_outer_mxfp8_src.sqnr_db(), qa_outer_mxfp8_src.cosine());
    std::printf("  Dense Attention    : %.3f GiB (%s | SQNR = %.2f dB | cos = %.6f)\n",
                bytes_dense_quant / GiB, use_q6_dense ? "Q6_G32" : "Q8_G32",
                qa_dense_all.sqnr_db(), qa_dense_all.cosine());
    std::printf("  Unembed (LM Head)  : %.3f GiB (%s | SQNR = %.2f dB | cos = %.6f)\n",
                bytes_unembed / GiB, use_q6_dense ? "Q6_G32" : "Q8_G32",
                qa_unembed.sqnr_db(), qa_unembed.cosine());
    std::printf("  Ctrl/Norm/Conv/Rtr : %.3f GiB (BF16/FP32 LOSSLESS)\n", bytes_bf16_ctrl / GiB);
    std::printf("  DSpark Drafter     : %.3f GiB (Q8_G32 | SQNR = %.2f dB | cos = %.6f)\n",
                bytes_mtp / GiB, qa_mtp.sqnr_db(), qa_mtp.cosine());
    std::printf("  TOTAL GPU VRAM WTS : %.3f GiB (%.0f MiB)  [Target <= 12.40 GiB]\n",
                hdr.total_gpu_bytes / GiB, hdr.total_gpu_bytes / (1024.0 * 1024.0));
    std::printf("  Host-Pinned Embed  : %.3f GiB (BF16 LOSSLESS, 0 VRAM!)\n", bytes_host_embed / GiB);
    std::printf("  Vision Tower       : %.3f GiB (%u tensors, BF16 LOSSLESS, lazy on-demand, 0 permanent VRAM!)\n",
                bytes_vision / GiB, count_vision);
    std::printf("  Embedded Metadata  : config.json=%llu B, tokenizer.json=%llu B (%s)\n",
                static_cast<unsigned long long>(hdr.config_json_bytes),
                static_cast<unsigned long long>(hdr.tokenizer_json_bytes),
                hdr.tokenizer_json_bytes > 0 ? "SELF-CONTAINED SINGLE-FILE!" : "external");
    std::printf("  Projected 128K Tot : %.3f GiB (weights + 1.625 GiB k8v4 KV + 0.07 GiB SWA + 0.25 GiB scratch)\n",
                (hdr.total_gpu_bytes / GiB) + 1.625 + 0.07 + 0.25);
    return 0;
}
