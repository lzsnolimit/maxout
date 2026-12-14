#pragma once

// =============================================================================
// Synthetic tiny Qwen4 model for tests (header-only, standard C++ only)
// =============================================================================
// write_tiny_model() writes a complete model directory that the real loader (Qwen4Exl3Weights::load), the PLE
// reader (PleNvmeReader::open), the tokenizer (Qwen4Tokenizer::load), the runner, the bench and the server accept:
//
//   config.json                  layer count, layer types, vocabulary size, expert count, token ids
//   tiktoken.model               byte-pair vocabulary (256 bytes, " x", "xy", "xyz", ... lower-case strings)
//   tokenizer_config.json        special tokens (<|endoftext|>, <|im_start|>, <|im_end|>, <think>, <tool_call>, ...)
//   model.safetensors            trunk weights (EXL3 trellis groups and dense F16/BF16 tensors)
//   mtp2.safetensors             MTP head (only with TinyModelOptions::with_mtp)
//   ngram_embedding.safetensors  PLE n-gram table (packed NG8 rows in shards)
//
// What is real and what is small:
//   - All widths are the widths of the production model, because the kernels and the runner hard-code them:
//     hidden 2048, 4 streams, HC low rank 256, GDN 16/32 heads x 128, QSA 16 heads x 256 with 2 KV heads, indexer
//     4 x 128, MoE width 512 with top 8, router with 256 rows, PLE 16 heads x 128, embedding rows of 776 words.
//   - Bit rates are those of the production model: K=6 for the dense EXL3 matrices and lm_head, K=2.5 for the trunk
//     experts, K=2 for the MTP experts, K=4 for the MTP input projections.
//   - Small: the layer count (default 3: linear, linear, full), the vocabulary (default 16,384), the
//     number of experts (default 16) and the PLE table (default 16,384 rows).
//
// Rules that the product code sets (the generator returns an error when an option breaks one):
//   - Layer 0 must be a linear-attention layer (the decode emitters use the GDN weights of layer 0).
//   - The PLE layer id is 2 (layer index 1): the decode rounds read the PLE weights of layers()[1].
//   - At least one full-attention layer is necessary (KV pool, indexer).
//   - vocab_size must be a multiple of 128 (lm_head output blocks of the 128-wide Hadamard transform).
//   - The special tokens are the last 276 ids. eos = vocab_size - 276, <|im_start|> = eos + 1, <|im_end|> = eos + 2.
//
// Expert count: the router kernels always rank 256 logits and the device expert table has `num_experts` entries.
// The router weight has 256 rows. Rows [0, n/2) are random, row n/2 + i is the exact negative of row i, and rows
// [n, 256) are zero (n = num_experts). For each i, one of the logits i and n/2 + i is >= 0, and a zero row has the
// logit 0. Ties go to the lower index. So the top 8 are always in [0, n) when n >= 16, for each input (also for a
// zero input). Each token uses 8 of the n experts; experts i and n/2 + i are never active together.
//
// Weights: random (fixed seed, each tensor has its own stream, so the bytes of a tensor depend only on the seed,
// the tensor name and its shape). Each trellis is random bits (each bit pattern is a valid mul1 code; the decoded
// values have mean 0 and standard deviation 1). The scale vectors suh/svh set the gain of a matrix. Norm weights
// are near 0 where the kernel adds 1, and near 1 for the GDN output norm.
// lm_head: `favoured_tokens` ids get a larger output scale (`favoured_boost`). The greedy output then stays mostly
// in a small set of ordinary text tokens. This gives the MTP head and the suffix drafter a realistic mix of
// accepted and rejected drafts although the weights are random.
//
// Use:
//   qwen4::tiny::TinyModelOptions opt;
//   qwen4::tiny::TinyModelInfo info;
//   std::string err;
//   auto dir = std::filesystem::temp_directory_path() / "qwen4_tiny_<unique>";
//   if (!qwen4::tiny::write_tiny_model(dir, opt, &err, &info)) { ... }
//   ... runner.init(dir.string(), /*kv_capacity_tokens=*/4096, /*load_mtp=*/true, 128, &err, /*max_slots=*/4);
//   std::filesystem::remove_all(dir);   // after the runner is shut down (the PLE reader keeps the file open)
//
// Set QWEN4_PLE_RAM_MIB to a small value (for example 16) before Qwen4CudaRunner::init: the default host cache of
// the PLE reader is 544 MiB of RAM.
//
// Measured with the default options (RTX 4060 Ti, 4 slots, --kv-tokens 4096..16384):
//   - directory 336 MiB (model 270, MTP 64, n-gram table 2), written in 0.3 s (0.7 s without optimization);
//   - weight slab 334 MiB; a runner, bench or server process uses about 0.55 to 0.62 GiB of VRAM.
//   - "LLLF" adds 59 MiB; 16 more experts add 16 MiB for each layer and for the MTP head.
//
// Limits:
//   - The model is not trained: tests compare engine paths with each other. Greedy tokens are equal between the
//     plain, MTP, tree and multi-slot paths. Logits of different prefill chunk sizes are close, not bit-equal.
//   - With QWEN4_CUDA_REF=1 the tokens of a multi-slot round can differ from the single-stream tokens (seen once
//     for one slot of a 4-slot round; random weights have small top-2 margins).
//   - A prefill chunk of more than 256 tokens that is not a whole number of 256-token groups (seen with 257, 300,
//     319 tokens in one chunk at position 0) did not give the same logit bits in each run (differences up to 0.09
//     for logits with a standard deviation of 3). For bit-equal results use QWEN4_PREFILL_CHUNK=128 or 256, or
//     compare with a tolerance.
//   - Ids of the production vocabulary (for example the fixed ids of `qwen4_cuda_bench --debug-layers`) are out of
//     range here. Text of the tests must go through the tokenizer of the tiny directory.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <system_error>
#include <vector>

namespace qwen4::tiny {

struct TinyModelOptions {
    uint64_t seed = 20261214;
    // One character for each trunk layer: 'L' = linear attention (GDN), 'F' = full attention (QSA).
    std::string layer_pattern = "LLF";
    int vocab_size = 16384;         // multiple of 128, >= 1024; the last 276 ids are special tokens
    int num_experts = 16;           // even, 16..256 (see the header comment)
    bool with_mtp = true;           // write mtp2.safetensors and set mtp_num_hidden_layers = 1
    int ple_rows_per_head = 1024;   // multiple of ple_shards, >= 64; the table has 16 x this many rows
    int ple_shards = 4;             // 1..128
    // lm_head output scale. Favoured ids are 256 + (37 * i) % 702 for i < favoured_tokens (two-letter and
    // space-letter text tokens) and the ids of extra_favoured_ids (for example <|im_end|> to make turns end).
    int favoured_tokens = 6;
    float favoured_boost = 6.0f;
    std::vector<int> extra_favoured_ids;
    // Gains (standard deviation of a branch output for a unit input).
    float embed_scale = 1.0f;
    float attn_gain = 2.0f;         // GDN out_proj and QSA o_proj
    float moe_gain = 2.0f;          // down_proj of the experts and of the shared expert
    float ple_gain = 1.0f;          // PLE value_proj
    float lm_gain = 6.0f;           // lm_head
    // Indexer budget of the full-attention layers (tokens). Above it the sparse block selection runs. The
    // production value is 2048; it must be a multiple of 4 * 16 and at most 2048.
    int indexer_budget = 2048;
};

struct TinyModelInfo {
    int vocab_size = 0;
    int num_base_tokens = 0;        // ids [0, num_base_tokens) are text tokens
    int eos_id = 0;
    int im_start_id = 0;
    int im_end_id = 0;
    int think_open_id = 0;
    int think_close_id = 0;
    int tool_call_open_id = 0;
    int tool_call_close_id = 0;
    int num_layers = 0;
    int num_linear_layers = 0;
    int num_full_layers = 0;
    std::vector<int> favoured_ids;
    uint64_t model_file_bytes = 0;
    uint64_t mtp_file_bytes = 0;
    uint64_t ngram_file_bytes = 0;
    uint64_t total_bytes = 0;       // all files of the directory
    int64_t ple_total_rows = 0;
};

namespace detail {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    // Uniform in [0, 1).
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
};

inline uint64_t name_seed(uint64_t seed, const std::string& name) {
    uint64_t h = 14695981039346656037ULL ^ seed;
    for (unsigned char c : name) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

// IEEE binary16 bits of a float, round to nearest even, clamped to the largest finite value.
inline uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127;
    uint32_t man = x & 0x7fffffu;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7bffu);
    if (exp >= -14) {
        uint32_t h = (static_cast<uint32_t>(exp + 15) << 10) | (man >> 13);
        const uint32_t rem = man & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
        if (h >= 0x7c00u) h = 0x7bffu;
        return static_cast<uint16_t>(sign | h);
    }
    if (exp >= -25) {
        man |= 0x800000u;
        const int shift = -exp - 1;   // 13 + (-14 - exp)
        uint32_t m = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u))) ++m;
        return static_cast<uint16_t>(sign | m);
    }
    return sign;
}

// bfloat16 bits of a float, round to nearest even.
inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

// 65,536 samples of the standard normal distribution (fixed). A dense tensor takes its values from this table
// with random indices: one table lookup for each element.
inline const std::vector<float>& normal_table() {
    static const std::vector<float> table = []() {
        std::vector<float> t(65536);
        Rng rng(0x51A7E5EEDULL);
        for (size_t i = 0; i < t.size(); i += 2) {
            double u1 = rng.uniform();
            const double u2 = rng.uniform();
            if (u1 < 1e-12) u1 = 1e-12;
            const double r = std::sqrt(-2.0 * std::log(u1));
            const double a = 6.283185307179586 * u2;
            t[i] = static_cast<float>(r * std::cos(a));
            t[i + 1] = static_cast<float>(r * std::sin(a));
        }
        return t;
    }();
    return table;
}

using Fill = std::function<void(uint8_t* dst, uint64_t nbytes, Rng& rng)>;

inline void put_u16(uint8_t* dst, uint64_t idx, uint16_t v) {
    dst[idx * 2] = static_cast<uint8_t>(v & 0xffu);
    dst[idx * 2 + 1] = static_cast<uint8_t>(v >> 8);
}

inline Fill fill_random_bits() {
    return [](uint8_t* dst, uint64_t nbytes, Rng& rng) {
        uint64_t i = 0;
        for (; i + 8 <= nbytes; i += 8) {
            const uint64_t r = rng.next();
            std::memcpy(dst + i, &r, 8);
        }
        if (i < nbytes) {
            const uint64_t r = rng.next();
            std::memcpy(dst + i, &r, static_cast<size_t>(nbytes - i));
        }
    };
}

// Normal values (mean, sigma) as F16 or BF16.
inline Fill fill_normal(float mean, float sigma, bool bf16) {
    return [mean, sigma, bf16](uint8_t* dst, uint64_t nbytes, Rng& rng) {
        const std::vector<float>& base = normal_table();
        std::vector<uint16_t> lut(65536);
        for (size_t i = 0; i < lut.size(); ++i) {
            const float v = mean + sigma * base[i];
            lut[i] = bf16 ? f32_to_bf16(v) : f32_to_f16(v);
        }
        const uint64_t n = nbytes / 2;
        uint64_t i = 0;
        while (i < n) {
            uint64_t r = rng.next();
            for (int k = 0; k < 4 && i < n; ++k, ++i) {
                put_u16(dst, i, lut[r & 0xffffu]);
                r >>= 16;
            }
        }
    };
}

// Scale vector of an EXL3 matrix: sign * U(0.75, 1.25) * scale * mult[i] as F16.
inline Fill fill_scale(float scale, std::vector<float> mult = {}) {
    return [scale, mult = std::move(mult)](uint8_t* dst, uint64_t nbytes, Rng& rng) {
        const uint64_t n = nbytes / 2;
        for (uint64_t i = 0; i < n; ++i) {
            const uint64_t r = rng.next();
            const float mag = 0.75f + 0.5f * static_cast<float>((r >> 40) & 0xffffffu) * (1.0f / 16777216.0f);
            const float sgn = (r & 1u) ? -1.0f : 1.0f;
            const float m = mult.empty() ? 1.0f : mult[static_cast<size_t>(i)];
            put_u16(dst, i, f32_to_f16(sgn * mag * scale * m));
        }
    };
}

struct Tensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t nbytes = 0;
    Fill fill;
};

class StFile {
public:
    void add(std::string name, const char* dtype, std::vector<int64_t> shape, int elem_bytes, Fill fill) {
        Tensor t;
        t.name = std::move(name);
        t.dtype = dtype;
        uint64_t n = 1;
        for (int64_t d : shape) n *= static_cast<uint64_t>(d);
        t.shape = std::move(shape);
        t.nbytes = n * static_cast<uint64_t>(elem_bytes);
        t.fill = std::move(fill);
        tensors_.push_back(std::move(t));
    }

    void add_f16(const std::string& name, std::vector<int64_t> shape, float mean, float sigma) {
        add(name, "F16", std::move(shape), 2, fill_normal(mean, sigma, false));
    }
    void add_bf16(const std::string& name, std::vector<int64_t> shape, float mean, float sigma) {
        add(name, "BF16", std::move(shape), 2, fill_normal(mean, sigma, true));
    }

    // EXL3 group `prefix`.{trellis, suh, svh}. Output gain: a unit-variance input gives outputs of standard
    // deviation `gain` (times out_mult[j] when given).
    void add_exl3(const std::string& prefix, int in_features, int out_features, int k_x2, float gain,
                  std::vector<float> out_mult = {}) {
        add(prefix + ".trellis", "I16", {in_features / 16, out_features / 16, k_x2 * 8}, 2, fill_random_bits());
        add(prefix + ".suh", "F16", {in_features}, 2, fill_scale(1.0f));
        add(prefix + ".svh", "F16", {out_features}, 2,
            fill_scale(gain / std::sqrt(static_cast<float>(in_features)), std::move(out_mult)));
    }

    // Writes the file. `sector_align`: the data starts at a multiple of 4,096 bytes (PLE table).
    bool write(const std::filesystem::path& path, uint64_t seed, bool sector_align, uint64_t* out_bytes,
               std::string* err) const {
        std::string hdr = "{";
        uint64_t off = 0;
        for (size_t i = 0; i < tensors_.size(); ++i) {
            const Tensor& t = tensors_[i];
            if (i) hdr += ",";
            hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
            for (size_t d = 0; d < t.shape.size(); ++d) {
                if (d) hdr += ",";
                hdr += std::to_string(t.shape[d]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.nbytes) + "]}";
            off += t.nbytes;
        }
        hdr += "}";
        const size_t align = sector_align ? 4096 : 8;
        while ((8 + hdr.size()) % align != 0) hdr += ' ';

        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            if (err) *err = "cannot create " + path.string();
            return false;
        }
        const uint64_t hdr_len = hdr.size();
        uint8_t len_le[8];
        for (int i = 0; i < 8; ++i) len_le[i] = static_cast<uint8_t>((hdr_len >> (8 * i)) & 0xffu);
        ofs.write(reinterpret_cast<const char*>(len_le), 8);
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        std::vector<uint8_t> buf;
        for (const Tensor& t : tensors_) {
            buf.assign(static_cast<size_t>(t.nbytes), 0);
            Rng rng(name_seed(seed, t.name));
            if (t.fill) t.fill(buf.data(), t.nbytes, rng);
            ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        }
        ofs.flush();
        if (!ofs) {
            if (err) *err = "write failed: " + path.string();
            return false;
        }
        ofs.close();
        if (out_bytes) *out_bytes = 8 + hdr_len + off;
        return true;
    }

    uint64_t data_bytes() const {
        uint64_t n = 0;
        for (const Tensor& t : tensors_) n += t.nbytes;
        return n;
    }

private:
    std::vector<Tensor> tensors_;
};

inline bool write_text(const std::filesystem::path& path, const std::string& text, std::string* err) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "cannot create " + path.string();
        return false;
    }
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    ofs.flush();
    if (!ofs) {
        if (err) *err = "write failed: " + path.string();
        return false;
    }
    return true;
}

inline std::string base64(const std::string& in) {
    static const char* kTab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    for (; i + 3 <= in.size(); i += 3) {
        const uint32_t v = (static_cast<uint8_t>(in[i]) << 16) | (static_cast<uint8_t>(in[i + 1]) << 8) |
                           static_cast<uint8_t>(in[i + 2]);
        out += kTab[(v >> 18) & 63];
        out += kTab[(v >> 12) & 63];
        out += kTab[(v >> 6) & 63];
        out += kTab[v & 63];
    }
    if (i + 1 == in.size()) {
        const uint32_t v = static_cast<uint8_t>(in[i]) << 16;
        out += kTab[(v >> 18) & 63];
        out += kTab[(v >> 12) & 63];
        out += "==";
    } else if (i + 2 == in.size()) {
        const uint32_t v = (static_cast<uint8_t>(in[i]) << 16) | (static_cast<uint8_t>(in[i + 1]) << 8);
        out += kTab[(v >> 18) & 63];
        out += kTab[(v >> 12) & 63];
        out += kTab[(v >> 6) & 63];
        out += '=';
    }
    return out;
}

// Text tokens in rank order: 256 single bytes, 26 x " x", 676 x "xy", then "xyz", "xyzw", ... (lower case).
// A lower-case word is then encoded as tokens of up to 3 letters (or more for a large vocabulary).
inline std::vector<std::string> base_token_list(int count) {
    std::vector<std::string> toks;
    toks.reserve(static_cast<size_t>(count));
    for (int b = 0; b < 256 && static_cast<int>(toks.size()) < count; ++b) toks.emplace_back(1, static_cast<char>(b));
    for (int a = 0; a < 26 && static_cast<int>(toks.size()) < count; ++a) {
        toks.push_back(std::string(" ") + static_cast<char>('a' + a));
    }
    for (int len = 2; static_cast<int>(toks.size()) < count && len <= 6; ++len) {
        std::string s(static_cast<size_t>(len), 'a');
        while (static_cast<int>(toks.size()) < count) {
            toks.push_back(s);
            int p = len - 1;
            while (p >= 0 && s[static_cast<size_t>(p)] == 'z') {
                s[static_cast<size_t>(p)] = 'a';
                --p;
            }
            if (p < 0) break;
            ++s[static_cast<size_t>(p)];
        }
    }
    return toks;
}

inline void add_hc(StFile& f, const std::string& prefix, bool with_inject) {
    f.add_f16(prefix + ".hc_norm.weight", {8192}, 0.0f, 0.05f);
    f.add_f16(prefix + ".input_mix_weight_down.weight", {256, 8192}, 0.0f, 0.044f);
    f.add_f16(prefix + ".input_mix_weight_up.weight", {8192, 256}, 0.0f, 0.125f);
    if (with_inject) f.add_f16(prefix + ".block_inject_weight.weight", {4, 8192}, 0.0f, 0.044f);
}

inline void add_qsa(StFile& f, const std::string& prefix, float attn_gain) {
    f.add_exl3(prefix + ".q_proj", 2048, 8192, 12, 1.0f);
    f.add_exl3(prefix + ".k_proj", 2048, 512, 12, 1.0f);
    f.add_exl3(prefix + ".v_proj", 2048, 512, 12, 1.0f);
    f.add_exl3(prefix + ".o_proj", 4096, 2048, 12, attn_gain);
    f.add_bf16(prefix + ".q_norm.weight", {256}, 0.0f, 0.05f);
    f.add_bf16(prefix + ".k_norm.weight", {256}, 0.0f, 0.05f);
    f.add_exl3(prefix + ".indexer.index_qk_proj", 2048, 640, 12, 1.0f);
    f.add_bf16(prefix + ".indexer.q_layernorm.weight", {128}, 0.0f, 0.05f);
    f.add_bf16(prefix + ".indexer.k_layernorm.weight", {128}, 0.0f, 0.05f);
}

inline void add_gdn(StFile& f, const std::string& prefix, float attn_gain) {
    f.add_exl3(prefix + ".in_proj_qkv", 2048, 8192, 12, 1.5f);
    f.add_exl3(prefix + ".in_proj_z", 2048, 4096, 12, 1.5f);
    f.add_exl3(prefix + ".out_proj", 4096, 2048, 12, attn_gain);
    f.add_f16(prefix + ".in_proj_a.weight", {32, 2048}, 0.0f, 0.05f);
    f.add_f16(prefix + ".in_proj_b.weight", {32, 2048}, 0.0f, 0.05f);
    f.add_bf16(prefix + ".conv1d.weight", {8192, 1, 4}, 0.0f, 0.5f);
    f.add_bf16(prefix + ".norm.weight", {128}, 1.0f, 0.05f);
    f.add_bf16(prefix + ".A_log", {32}, -1.0f, 0.5f);
    f.add_bf16(prefix + ".dt_bias", {32}, 0.0f, 0.5f);
}

// Router weight [256, 2048] F16 with the pair structure of the header comment.
inline Fill fill_router(int num_experts, float sigma) {
    return [num_experts, sigma](uint8_t* dst, uint64_t nbytes, Rng& rng) {
        std::memset(dst, 0, static_cast<size_t>(nbytes));
        const std::vector<float>& base = normal_table();
        const int half_n = num_experts / 2;
        for (int e = 0; e < half_n; ++e) {
            for (int d = 0; d < 2048; ++d) {
                const uint16_t v = f32_to_f16(sigma * base[rng.next() & 0xffffu]);
                put_u16(dst, static_cast<uint64_t>(e) * 2048 + d, v);
                put_u16(dst, static_cast<uint64_t>(e + half_n) * 2048 + d, static_cast<uint16_t>(v ^ 0x8000u));
            }
        }
    };
}

inline void add_moe(StFile& f, const std::string& prefix, int num_experts, int expert_k_x2, float moe_gain) {
    f.add(prefix + ".gate.weight", "F16", {256, 2048}, 2, fill_router(num_experts, 0.1f));
    f.add_f16(prefix + ".shared_expert_gate.weight", {1, 2048}, 0.0f, 0.05f);
    f.add_exl3(prefix + ".shared_expert.gate_proj", 2048, 512, 12, 2.0f);
    f.add_exl3(prefix + ".shared_expert.up_proj", 2048, 512, 12, 2.0f);
    f.add_exl3(prefix + ".shared_expert.down_proj", 512, 2048, 12, moe_gain);
    for (int e = 0; e < num_experts; ++e) {
        const std::string ep = prefix + ".experts." + std::to_string(e);
        f.add_exl3(ep + ".gate_proj", 2048, 512, expert_k_x2, 2.0f);
        f.add_exl3(ep + ".up_proj", 2048, 512, expert_k_x2, 2.0f);
        f.add_exl3(ep + ".down_proj", 512, 2048, expert_k_x2, moe_gain);
    }
}

}  // namespace detail

inline bool write_tiny_model(const std::filesystem::path& dir, const TinyModelOptions& opt, std::string* err,
                             TinyModelInfo* info = nullptr) {
    using namespace detail;
    auto fail = [&](const std::string& m) {
        if (err) *err = "tiny model: " + m;
        return false;
    };
    constexpr int kSpecials = 276;
    const int n_layers = static_cast<int>(opt.layer_pattern.size());
    int n_full = 0;
    for (char c : opt.layer_pattern) {
        if (c != 'L' && c != 'F') return fail("layer_pattern must contain only 'L' and 'F'");
        if (c == 'F') ++n_full;
    }
    if (n_layers < 2 || opt.layer_pattern[0] != 'L') return fail("layer 0 must be 'L' and 2 layers are the minimum");
    if (n_full < 1) return fail("at least one 'F' layer is necessary");
    if (opt.vocab_size < 1024 || opt.vocab_size % 128 != 0) return fail("vocab_size must be a multiple of 128, >= 1024");
    if (opt.num_experts < 16 || opt.num_experts > 256 || opt.num_experts % 2 != 0) {
        return fail("num_experts must be even and in 16..256");
    }
    if (opt.ple_shards < 1 || opt.ple_shards > 128 || opt.ple_rows_per_head < 64 ||
        opt.ple_rows_per_head % opt.ple_shards != 0) {
        return fail("ple_rows_per_head must be >= 64 and a multiple of ple_shards (1..128)");
    }
    if (opt.indexer_budget < 64 || opt.indexer_budget > 2048 || opt.indexer_budget % 64 != 0) {
        return fail("indexer_budget must be a multiple of 64 in 64..2048");
    }
    const int num_base = opt.vocab_size - kSpecials;
    const std::vector<std::string> base_tokens = base_token_list(num_base);
    if (static_cast<int>(base_tokens.size()) != num_base) return fail("vocab_size is too large for the token list");

    TinyModelInfo ti;
    ti.vocab_size = opt.vocab_size;
    ti.num_base_tokens = num_base;
    ti.eos_id = num_base;
    ti.im_start_id = num_base + 1;
    ti.im_end_id = num_base + 2;
    ti.think_open_id = num_base + 3;
    ti.think_close_id = num_base + 4;
    ti.tool_call_open_id = num_base + 5;
    ti.tool_call_close_id = num_base + 6;
    ti.num_layers = n_layers;
    ti.num_full_layers = n_full;
    ti.num_linear_layers = n_layers - n_full;
    for (int i = 0; i < opt.favoured_tokens; ++i) {
        const int id = 256 + (37 * i) % 702;
        if (id < num_base) ti.favoured_ids.push_back(id);
    }
    for (int id : opt.extra_favoured_ids) {
        if (id < 0 || id >= opt.vocab_size) return fail("extra_favoured_ids: id out of range");
        ti.favoured_ids.push_back(id);
    }

    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return fail("cannot create directory " + dir.string());

    // ---- config.json ----
    {
        std::string c = "{\n  \"architectures\": [\"Qwen4TinyTestModel\"],\n  \"text_config\": {\n";
        c += "    \"hidden_size\": 2048,\n";
        c += "    \"num_hidden_layers\": " + std::to_string(n_layers) + ",\n";
        c += "    \"vocab_size\": " + std::to_string(opt.vocab_size) + ",\n";
        c += "    \"eos_token_id\": " + std::to_string(ti.eos_id) + ",\n";
        c += "    \"bos_token_id\": " + std::to_string(ti.eos_id) + ",\n";
        c += "    \"rms_norm_eps\": 0.000001,\n";
        c += "    \"hc_count\": 4,\n    \"hc_lowrank\": 256,\n    \"full_attention_interval\": 4,\n";
        c += "    \"layer_types\": [";
        for (int l = 0; l < n_layers; ++l) {
            if (l) c += ", ";
            c += (opt.layer_pattern[static_cast<size_t>(l)] == 'L') ? "\"linear_attention\"" : "\"full_attention\"";
        }
        c += "],\n";
        c += "    \"linear_num_key_heads\": 16,\n    \"linear_key_head_dim\": 128,\n";
        c += "    \"linear_num_value_heads\": 32,\n    \"linear_value_head_dim\": 128,\n";
        c += "    \"linear_conv_kernel_dim\": 4,\n    \"output_gate_type\": \"sigmoid\",\n";
        c += "    \"num_attention_heads\": 16,\n    \"num_key_value_heads\": 2,\n    \"head_dim\": 256,\n";
        c += "    \"rope_parameters\": {\"rope_theta\": 10000000.0, \"partial_rotary_factor\": 0.25, "
             "\"mrope_section\": [11, 11, 10]},\n";
        c += "    \"indexer_n_heads\": 4,\n    \"indexer_kv_heads\": 1,\n    \"indexer_head_dim\": 128,\n";
        c += "    \"indexer_compress_ratio\": 4,\n";
        c += "    \"indexer_budget\": " + std::to_string(opt.indexer_budget) + ",\n";
        c += "    \"num_experts\": " + std::to_string(opt.num_experts) + ",\n";
        c += "    \"num_experts_per_tok\": 8,\n    \"moe_intermediate_size\": 512,\n";
        c += "    \"shared_expert_intermediate_size\": 512,\n    \"norm_topk_prob\": true,\n";
        c += "    \"ple_layer_ids\": [2],\n    \"ple_embed_dim\": 2048,\n    \"ple_conv_kernel_size\": 4,\n";
        c += "    \"ngram_size\": 3,\n    \"heads_per_ngram\": 8,\n";
        c += "    \"ngram_vocab_size_base\": " + std::to_string(opt.ple_rows_per_head) + ",\n";
        c += "    \"split_ngram_parts\": " + std::to_string(opt.ple_shards) + ",\n";
        c += "    \"mtp_num_hidden_layers\": " + std::string(opt.with_mtp ? "1" : "0") + ",\n";
        c += "    \"mtp\": {\"num_hidden_layers\": " + std::string(opt.with_mtp ? "1" : "0") +
             ", \"rope_theta\": 10000000.0},\n";
        c += "    \"tie_word_embeddings\": false\n  }\n}\n";
        if (!write_text(dir / "config.json", c, err)) return false;
    }

    // ---- tokenizer ----
    {
        std::string t;
        t.reserve(static_cast<size_t>(num_base) * 12);
        for (int r = 0; r < num_base; ++r) {
            t += base64(base_tokens[static_cast<size_t>(r)]);
            t += ' ';
            t += std::to_string(r);
            t += '\n';
        }
        if (!write_text(dir / "tiktoken.model", t, err)) return false;

        const char* names[] = {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
                               "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"};
        std::string j = "{\n  \"added_tokens_decoder\": {\n";
        for (int i = 0; i < 9; ++i) {
            j += "    \"" + std::to_string(num_base + i) + "\": {\"content\": \"" + names[i] + "\", \"special\": " +
                 (i < 3 ? "true" : "false") + "}";
            j += (i + 1 < 9) ? ",\n" : "\n";
        }
        j += "  },\n  \"eos_token\": \"<|im_end|>\",\n  \"pad_token\": \"<|endoftext|>\"\n}\n";
        if (!write_text(dir / "tokenizer_config.json", j, err)) return false;
    }

    // ---- model.safetensors ----
    {
        StFile f;
        const std::string lm = "model.language_model.";
        const float embed_scale = opt.embed_scale;
        // Row = 8 groups of 97 words: word 0 = F16 scale, words 1..96 = K=6 ring (random bits).
        f.add(lm + "embed_tokens.trellis", "I16", {opt.vocab_size, 776}, 2,
              [embed_scale](uint8_t* dst, uint64_t nbytes, Rng& rng) {
                  fill_random_bits()(dst, nbytes, rng);
                  const uint64_t groups = nbytes / (97 * 2);
                  for (uint64_t g = 0; g < groups; ++g) {
                      const float s = embed_scale * (0.8f + 0.4f * static_cast<float>(rng.uniform()));
                      put_u16(dst, g * 97, f32_to_f16(s));
                  }
              });
        f.add(lm + "embed_tokens.signs", "F16", {8, 256}, 2, [](uint8_t* dst, uint64_t nbytes, Rng& rng) {
            for (uint64_t i = 0; i < nbytes / 2; ++i) put_u16(dst, i, (rng.next() & 1u) ? 0x3c00u : 0xbc00u);
        });
        for (int l = 0; l < n_layers; ++l) {
            const std::string lp = lm + "layers." + std::to_string(l);
            add_hc(f, lp + ".attn_hyper_connection", true);
            add_hc(f, lp + ".mlp_hyper_connection", true);
            if (l == 1) {
                f.add_f16(lp + ".ple.key_proj.weight", {8192, 2048}, 0.0f, 0.0221f);
                f.add_f16(lp + ".ple.value_proj.weight", {2048, 2048}, 0.0f, 0.0221f * opt.ple_gain);
                f.add_f16(lp + ".ple.conv1d.weight", {8192, 1, 4}, 0.0f, 0.2f);
                f.add_bf16(lp + ".ple.norm_conv.weight", {8192}, 0.0f, 0.05f);
                f.add_bf16(lp + ".ple.norm_key.weight", {8192}, 0.0f, 0.05f);
                f.add_bf16(lp + ".ple.norm_query.weight", {8192}, 0.0f, 0.05f);
            }
            if (opt.layer_pattern[static_cast<size_t>(l)] == 'L') {
                add_gdn(f, lp + ".linear_attn", opt.attn_gain);
            } else {
                add_qsa(f, lp + ".self_attn", opt.attn_gain);
            }
            add_moe(f, lp + ".mlp", opt.num_experts, 5, opt.moe_gain);
        }
        add_hc(f, lm + "hyper_connection_mixer", false);
        std::vector<float> mult(static_cast<size_t>(opt.vocab_size), 1.0f);
        for (int id : ti.favoured_ids) mult[static_cast<size_t>(id)] = opt.favoured_boost;
        f.add_exl3("lm_head", 2048, opt.vocab_size, 12, opt.lm_gain, std::move(mult));
        if (!f.write(dir / "model.safetensors", opt.seed, false, &ti.model_file_bytes, err)) return false;
    }

    // ---- mtp2.safetensors ----
    if (opt.with_mtp) {
        StFile f;
        f.add_bf16("mtp.pre_fc_norm_embedding.weight", {2048}, 0.0f, 0.05f);
        f.add_f16("mtp.pre_fc_norm_hidden.weight", {8192}, 0.0f, 0.05f);
        f.add_exl3("mtp.fc_embedding", 2048, 2048, 8, 1.0f);
        f.add_exl3("mtp.fc_hidden", 2048, 2048, 8, 1.0f);
        add_hc(f, "mtp.layers.0.attn_hyper_connection", true);
        add_hc(f, "mtp.layers.0.mlp_hyper_connection", true);
        add_qsa(f, "mtp.layers.0.self_attn", opt.attn_gain);
        add_moe(f, "mtp.layers.0.mlp", opt.num_experts, 4, opt.moe_gain);
        add_hc(f, "mtp.hyper_connection_mixer", false);
        if (!f.write(dir / "mtp2.safetensors", opt.seed, false, &ti.mtp_file_bytes, err)) return false;
    }

    // ---- ngram_embedding.safetensors ----
    {
        StFile f;
        const std::string p = "model.language_model.ngram_embedding.";
        const int64_t rph = opt.ple_rows_per_head;
        f.add_f16(p + "head_bias", {16, 128}, 0.0f, 0.1f);
        // Head sizes differ (rph +/- an odd number, sum 16 * rph) so that the heads of one n-gram use different rows.
        std::vector<int64_t> sizes(16), offsets(16);
        int64_t total = 0;
        for (int h = 0; h < 16; ++h) {
            const int64_t d = 15 - 2 * (h / 2);
            sizes[static_cast<size_t>(h)] = rph + ((h % 2 == 0) ? d : -d);
            offsets[static_cast<size_t>(h)] = total;
            total += sizes[static_cast<size_t>(h)];
        }
        ti.ple_total_rows = total;
        auto i64_fill = [](std::vector<int64_t> v) {
            return [v = std::move(v)](uint8_t* dst, uint64_t, Rng&) {
                std::memcpy(dst, v.data(), v.size() * sizeof(int64_t));
            };
        };
        f.add(p + "head_offsets", "I64", {16}, 8, i64_fill(offsets));
        f.add(p + "head_vocab_sizes", "I64", {16}, 8, i64_fill(sizes));
        Rng mrng(name_seed(opt.seed, "layer_multipliers"));
        std::vector<int64_t> mults(3);
        for (auto& m : mults) m = static_cast<int64_t>((mrng.next() >> 34) | 1u);
        f.add(p + "layer_multipliers", "I64", {3}, 8, i64_fill(mults));
        const int64_t shard_rows = total / opt.ple_shards;
        for (int s = 0; s < opt.ple_shards; ++s) {
            // Row = 65 words: word 0 = F16 scale, words 1..64 = K=8 ring (random bits).
            f.add(p + "shard_" + std::to_string(s) + ".trellis", "I16", {shard_rows, 65}, 2,
                  [](uint8_t* dst, uint64_t nbytes, Rng& rng) {
                      fill_random_bits()(dst, nbytes, rng);
                      for (uint64_t r = 0; r < nbytes / 130; ++r) {
                          put_u16(dst, r * 65, f32_to_f16(0.8f + 0.4f * static_cast<float>(rng.uniform())));
                      }
                  });
        }
        // The reader reads whole 4,096-byte sectors (1 or 2) without buffering. This tensor keeps the last read
        // inside the file and makes the file size a multiple of the sector size.
        const uint64_t data = f.data_bytes();
        const uint64_t pad = 8192 + (4096 - (data % 4096)) % 4096;
        f.add(p + "tail_padding", "U8", {static_cast<int64_t>(pad)}, 1, nullptr);
        if (!f.write(dir / "ngram_embedding.safetensors", opt.seed, true, &ti.ngram_file_bytes, err)) return false;
    }

    ti.total_bytes = 0;
    for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
        if (de.is_regular_file(ec)) ti.total_bytes += static_cast<uint64_t>(de.file_size(ec));
    }
    if (info) *info = ti;
    return true;
}

}  // namespace qwen4::tiny
