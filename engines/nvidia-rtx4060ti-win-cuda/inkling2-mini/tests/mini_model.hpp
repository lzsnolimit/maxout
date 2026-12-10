#pragma once

// Miniature full-topology model file for the GPU test programs (tests/test_e2e_mini.cu, tests/test_drafter_mini.cu):
// the writer of the .ik4060 container, the 48-visit model builder and, on request, a small DSpark drafter
// (mtp_config and the mtp.* tensors that DSparkDrafter::bind_weights needs). Test code only, header only.

#include "core/config.hpp"
#include "format/ik4060_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace ink4060;

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float bfr(float f) { return bf16_to_f32(f32_to_bf16(f)); }

inline uint16_t f32_to_fp16(float f) {
    __half h = __float2half_rn(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

inline float fp16_to_f32(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

inline float e2m1_host(uint32_t n) {
    const uint32_t s = (n & 8u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 1) & 3u;
    const uint32_t m = n & 1u;
    uint32_t bits = !e ? (s | (m ? 0x3f000000u : 0u)) : (s | ((e + 126u) << 23) | (m << 22));
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float e4m3_host(uint32_t n) {
    const uint32_t s = (n & 128u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 3) & 15u;
    const uint32_t m = n & 7u;
    if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
    if (!e) return (s ? -1.0f : 1.0f) * static_cast<float>(m) * 0.001953125f;
    uint32_t bits = s | ((e + 120u) << 23) | (m << 20);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint8_t f32_to_e4m3_pos(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 448.0f) return 0x7eu;
    static float vals[127];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 127; ++i) vals[i] = e4m3_host(static_cast<uint32_t>(i));
        init = true;
    }
    int idx = static_cast<int>(std::lower_bound(vals, vals + 127, v) - vals);
    if (idx >= 127) return 126;
    if (idx > 0 && std::fabs(v - vals[idx - 1]) <= std::fabs(vals[idx] - v)) --idx;
    return static_cast<uint8_t>(idx);
}

inline uint64_t align_up64(uint64_t v) { return (v + 63ULL) & ~63ULL; }

struct Rng {
    uint64_t s = 0x123456789abcdef0ULL;
    uint64_t next() {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        const float u = static_cast<float>(next() >> 40) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

// In-memory store of dequantized FP32 weights for independent CPU reference verification
struct CpuWeights {
    std::unordered_map<std::string, std::vector<float>> f32;
};

struct Ik4060Writer {
    FILE* fp = nullptr;
    std::vector<Ik4060TensorEntry> entries;
    Ik4060Header hdr{};

    uint64_t tell() const {
#if defined(_WIN32)
        return static_cast<uint64_t>(_ftelli64(fp));
#else
        return static_cast<uint64_t>(ftello(fp));
#endif
    }
    void pad64() {
        uint64_t cur = tell();
        uint64_t nxt = align_up64(cur);
        if (nxt > cur) {
            uint8_t zeros[64] = {};
            std::fwrite(zeros, 1, static_cast<size_t>(nxt - cur), fp);
        }
    }
    static void set_name(Ik4060TensorEntry& e, const std::string& n) {
        std::memset(e.name, 0, sizeof(e.name));
        std::memcpy(e.name, n.data(), std::min(n.size(), sizeof(e.name) - 1));
    }

    void write_bf16(const std::string& name, const std::vector<uint64_t>& shape,
                    const std::vector<float>& vals, uint32_t flags, CpuWeights& cw) {
        pad64();
        Ik4060TensorEntry e{};
        set_name(e, name);
        e.qtype = QuantType::BF16;
        e.flags = flags;
        e.ndim = static_cast<uint32_t>(shape.size());
        for (size_t i = 0; i < shape.size(); ++i) e.shape[i] = shape[i];
        e.data_offset = tell();
        std::vector<uint16_t> buf(vals.size());
        std::vector<float> deq(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            buf[i] = f32_to_bf16(vals[i]);
            deq[i] = bf16_to_f32(buf[i]);
        }
        std::fwrite(buf.data(), sizeof(uint16_t), buf.size(), fp);
        e.data_bytes = buf.size() * sizeof(uint16_t);
        if (flags & TENSOR_FLAG_HOST_PINNED) hdr.total_host_pinned_bytes += align_up64(e.data_bytes);
        else hdr.total_gpu_bytes += align_up64(e.data_bytes);
        entries.push_back(e);
        cw.f32[name] = std::move(deq);
    }

    void write_fp32(const std::string& name, const std::vector<uint64_t>& shape,
                    const std::vector<float>& vals, uint32_t flags, CpuWeights& cw) {
        pad64();
        Ik4060TensorEntry e{};
        set_name(e, name);
        e.qtype = QuantType::FP32;
        e.flags = flags;
        e.ndim = static_cast<uint32_t>(shape.size());
        for (size_t i = 0; i < shape.size(); ++i) e.shape[i] = shape[i];
        e.data_offset = tell();
        std::fwrite(vals.data(), sizeof(float), vals.size(), fp);
        e.data_bytes = vals.size() * sizeof(float);
        hdr.total_gpu_bytes += align_up64(e.data_bytes);
        entries.push_back(e);
        cw.f32[name] = vals;
    }

    void write_q6_g32(const std::string& name, uint64_t N, uint64_t K,
                      const std::vector<float>& vals, uint32_t flags, CpuWeights& cw) {
        pad64();
        Ik4060TensorEntry e{};
        set_name(e, name);
        e.qtype = QuantType::Q6_G32;
        e.flags = flags;
        e.ndim = 2;
        e.group_size = 32;
        e.shape[0] = N;
        e.shape[1] = K;
        e.data_offset = tell();

        std::vector<uint8_t> lo4(N * (K / 2), 0), hi2(N * (K / 4), 0);
        std::vector<uint16_t> sc(N * (K / 32), 0);
        std::vector<float> deq(N * K, 0.0f);

        for (uint64_t r = 0; r < N; ++r) {
            for (uint64_t g = 0; g < K / 32; ++g) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(vals[r * K + g * 32 + i]));
                uint16_t sch = f32_to_fp16(amax / 31.0f);
                float scf = fp16_to_f32(sch);
                sc[r * (K / 32) + g] = sch;
                float inv = (scf > 0.0f) ? (1.0f / scf) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    int q = std::max(-31, std::min(31, static_cast<int>(std::lrintf(vals[r * K + g * 32 + i] * inv))));
                    uint32_t uq = static_cast<uint32_t>(q + 32);
                    const uint64_t idx = g * 32 + i;
                    lo4[r * (K / 2) + (idx >> 1)] |= static_cast<uint8_t>((uq & 0xfu) << ((idx & 1) ? 4 : 0));
                    hi2[r * (K / 4) + (idx >> 2)] |= static_cast<uint8_t>(((uq >> 4) & 0x3u) << (2 * (idx & 3)));
                    deq[r * K + idx] = static_cast<float>(q) * scf;
                }
            }
        }
        e.sub_offset[0] = 0;
        std::fwrite(lo4.data(), 1, lo4.size(), fp);
        pad64();
        e.sub_offset[1] = tell() - e.data_offset;
        std::fwrite(hi2.data(), 1, hi2.size(), fp);
        pad64();
        e.sub_offset[2] = tell() - e.data_offset;
        std::fwrite(sc.data(), sizeof(uint16_t), sc.size(), fp);
        e.data_bytes = tell() - e.data_offset;
        hdr.total_gpu_bytes += align_up64(e.data_bytes);
        entries.push_back(e);
        cw.f32[name] = std::move(deq);
    }

    // Q8_G32: int8 codes [N, K] and one FP16 scale for each group of 32 (the format of the large drafter tensors).
    void write_q8_g32(const std::string& name, uint64_t N, uint64_t K,
                      const std::vector<float>& vals, uint32_t flags, CpuWeights& cw) {
        pad64();
        Ik4060TensorEntry e{};
        set_name(e, name);
        e.qtype = QuantType::Q8_G32;
        e.flags = flags;
        e.ndim = 2;
        e.group_size = 32;
        e.shape[0] = N;
        e.shape[1] = K;
        e.data_offset = tell();
        std::vector<int8_t> codes(N * K, 0);
        std::vector<uint16_t> sc(N * (K / 32), 0);
        std::vector<float> deq(N * K, 0.0f);
        for (uint64_t r = 0; r < N; ++r) {
            for (uint64_t g = 0; g < K / 32; ++g) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(vals[r * K + g * 32 + i]));
                const uint16_t sch = f32_to_fp16(amax / 127.0f);
                const float scf = fp16_to_f32(sch);
                sc[r * (K / 32) + g] = sch;
                const float inv = (scf > 0.0f) ? (1.0f / scf) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(vals[r * K + g * 32 + i] * inv))));
                    codes[r * K + g * 32 + i] = static_cast<int8_t>(q);
                    deq[r * K + g * 32 + i] = static_cast<float>(q) * scf;
                }
            }
        }
        e.sub_offset[0] = 0;
        std::fwrite(codes.data(), 1, codes.size(), fp);
        pad64();
        e.sub_offset[1] = tell() - e.data_offset;
        std::fwrite(sc.data(), sizeof(uint16_t), sc.size(), fp);
        e.data_bytes = tell() - e.data_offset;
        hdr.total_gpu_bytes += align_up64(e.data_bytes);
        entries.push_back(e);
        cw.f32[name] = std::move(deq);
    }

    void write_nvfp4(const std::string& name, uint64_t E, uint64_t N, uint64_t K,
                     Rng& rng, float scale_mag, CpuWeights& cw) {
        pad64();
        Ik4060TensorEntry e{};
        set_name(e, name);
        e.qtype = QuantType::NVFP4;
        e.flags = TENSOR_FLAG_GPU_RESIDENT;
        e.ndim = 3;
        e.group_size = 16;
        e.shape[0] = E;
        e.shape[1] = N;
        e.shape[2] = K;
        e.data_offset = tell();

        std::vector<uint8_t> codes(E * N * (K / 2));
        std::vector<uint8_t> scales(E * N * (K / 16));
        std::vector<float> amax(E);
        float den = 6.0f * 448.0f;
        std::vector<float> deq(E * N * K);

        for (uint64_t exp = 0; exp < E; ++exp) {
            amax[exp] = bfr(scale_mag * (0.8f + 0.4f * rng.uniform(0.0f, 1.0f)));
            const float outer = bfr(amax[exp]) / bfr(den);
            for (uint64_t r = 0; r < N; ++r) {
                for (uint64_t g = 0; g < K / 16; ++g) {
                    uint8_t scb = f32_to_e4m3_pos(rng.uniform(0.5f, 3.0f));
                    scales[(exp * N + r) * (K / 16) + g] = scb;
                    const float scf = e4m3_host(scb) * outer;
                    for (int j = 0; j < 8; ++j) {
                        uint8_t lo = static_cast<uint8_t>(rng.next() & 15u);
                        uint8_t hi = static_cast<uint8_t>(rng.next() & 15u);
                        codes[(exp * N + r) * (K / 2) + g * 8 + j] = static_cast<uint8_t>(lo | (hi << 4));
                        deq[(exp * N + r) * K + g * 16 + 2 * j] = e2m1_host(lo) * scf;
                        deq[(exp * N + r) * K + g * 16 + 2 * j + 1] = e2m1_host(hi) * scf;
                    }
                }
            }
        }
        e.sub_offset[0] = 0;
        std::fwrite(codes.data(), 1, codes.size(), fp);
        pad64();
        e.sub_offset[1] = tell() - e.data_offset;
        std::fwrite(scales.data(), 1, scales.size(), fp);
        pad64();
        e.sub_offset[2] = tell() - e.data_offset;
        std::fwrite(amax.data(), sizeof(float), amax.size(), fp);
        pad64();
        e.sub_offset[3] = tell() - e.data_offset;
        std::fwrite(&den, sizeof(float), 1, fp);
        e.data_bytes = tell() - e.data_offset;
        hdr.total_gpu_bytes += align_up64(e.data_bytes);
        entries.push_back(e);
        cw.f32[name] = std::move(deq);
    }

    void write_nf3(const std::string& name, uint64_t E, uint64_t N, uint64_t K,
                   Rng& rng, float scale_mag, CpuWeights& cw) {
        pad64();
        Ik4060TensorEntry e{};
        set_name(e, name);
        e.qtype = QuantType::NF3_G32_E4M3;
        e.flags = TENSOR_FLAG_GPU_RESIDENT;
        e.ndim = 3;
        e.group_size = 32;
        e.shape[0] = E;
        e.shape[1] = N;
        e.shape[2] = K;
        e.data_offset = tell();

        const uint64_t gpr = K / 32;
        std::vector<uint32_t> lo2(E * N * gpr * 2, 0);
        std::vector<uint32_t> hi1(E * N * gpr, 0);
        std::vector<uint8_t> scales(E * N * gpr, 0);
        std::vector<float> outer(E);
        std::vector<float> deq(E * N * K);

        for (uint64_t exp = 0; exp < E; ++exp) {
            outer[exp] = scale_mag * (0.8f + 0.4f * rng.uniform(0.0f, 1.0f));
            for (uint64_t r = 0; r < N; ++r) {
                for (uint64_t g = 0; g < gpr; ++g) {
                    const uint64_t gidx = (exp * N + r) * gpr + g;
                    uint8_t scb = f32_to_e4m3_pos(rng.uniform(0.25f, 2.0f));
                    scales[gidx] = scb;
                    const float scf = e4m3_host(scb) * outer[exp];
                    uint32_t l0 = 0, l1 = 0, h = 0;
                    for (int i = 0; i < 32; ++i) {
                        uint32_t q = static_cast<uint32_t>(rng.next() & 7u);
                        if (i < 16) l0 |= (q & 3u) << (2 * i);
                        else l1 |= (q & 3u) << (2 * (i - 16));
                        if (q & 4u) h |= (1u << i);
                        deq[(exp * N + r) * K + g * 32 + i] = kNf3Levels[q] * scf;
                    }
                    lo2[gidx * 2 + 0] = l0;
                    lo2[gidx * 2 + 1] = l1;
                    hi1[gidx] = h;
                }
            }
        }
        e.sub_offset[0] = 0;
        std::fwrite(lo2.data(), sizeof(uint32_t), lo2.size(), fp);
        pad64();
        e.sub_offset[1] = tell() - e.data_offset;
        std::fwrite(hi1.data(), sizeof(uint32_t), hi1.size(), fp);
        pad64();
        e.sub_offset[2] = tell() - e.data_offset;
        std::fwrite(scales.data(), 1, scales.size(), fp);
        pad64();
        e.sub_offset[3] = tell() - e.data_offset;
        std::fwrite(outer.data(), sizeof(float), outer.size(), fp);
        e.data_bytes = tell() - e.data_offset;
        hdr.total_gpu_bytes += align_up64(e.data_bytes);
        entries.push_back(e);
        cw.f32[name] = std::move(deq);
    }
};

// Build a miniature FULL-TOPOLOGY 48-visit Inkling-2-Mini .ik4060 model:
// 24 physical layers, core 6..17 x 3 passes = 48 visits, global {5,11,17,23}, 8 AttnRes blocks!
// with_drafter: the file also has a small DSpark drafter (3 layers, block of 8, taps of visits 5, 23, 41 and the
// output), with the tensor formats of the production file (Q6_G32 layer linears, Q8_G32 Markov head matrices).
// Without it the file is the one of before.
//   bigrams == nullptr: random drafter weights. The drafts depend on the context of the drafter (its KV and the
//     recurrent context), and the target rejects nearly all of them.
//   bigrams: a Markov head that knows up to 256 (token -> next token) pairs, so that the target accepts drafts
//     (the pairs of the greedy text that a test recorded before). Token t of pair j has the one-hot code j in
//     markov_w1; rnn_proj sends the code to the latent (no context term), and column j of hidden_out is the unembed
//     row of the next token, so the folded head has its largest logit at that token. A token with no pair gets the
//     logits of the transformer (a draft that the target rejects). The first pair of a token wins.
using MiniBigrams = std::vector<std::pair<int32_t, int32_t>>;
bool build_mini_48visit_model(const std::string& path, InklingConfig& out_cfg, CpuWeights& cw, bool with_drafter = false,
                              const MiniBigrams* bigrams = nullptr) {
    std::string cfg_json = R"({
  "model_type": "inkling2_loop",
  "eos_token_id": 510,
  "text_config": {
    "hidden_size": 256,
    "num_hidden_layers": 24,
    "vocab_size": 512,
    "unpadded_vocab_size": 512,
    "model_max_length": 4096,
    "num_attention_heads": 6,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "d_rel": 16,
    "rel_extent": 64,
    "log_scaling_n_floor": 16,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-6,
    "use_value_norm_no_gamma": true,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
    "sconv_kernel_size": 4,
    "final_logit_softcapping": 30.0,
    "sliding_window_size": 32,
    "n_layers_per_attn_res_block": 6,
    "attn_res_normalize_values": true,
    "n_routed_experts": 16,
    "num_experts_per_tok": 4,
    "n_shared_experts": 0,
    "intermediate_size": 128,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "use_gate_bias": true,
    "loop_config": {
      "core_start": 6,
      "core_end": 18,
      "num_passes": 3,
      "gate_rank": 8,
      "is_varloop": false
    }
  })";
    if (with_drafter) {
        cfg_json += R"(,
  "mtp_config": {
    "hidden_size": 256,
    "num_hidden_layers": 3,
    "num_attention_heads": 6,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "intermediate_size": 512,
    "sliding_window_size": 64,
    "block_size": 8,
    "markov_rank": 256,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-6,
    "local_layer_ids": [0, 2],
    "target_layer_ids": [5, 23, 41, 48]
  })";
    }
    cfg_json += "\n}";
    std::string err;
    if (!InklingConfig::parse_from_json_str(cfg_json, out_cfg, &err)) {
        std::fprintf(stderr, "parse mini config failed: %s\n", err.c_str());
        return false;
    }

    Ik4060Writer wr{};
    wr.fp = std::fopen(path.c_str(), "wb");
    if (!wr.fp) return false;

    // Reserve header space
    std::fwrite(&wr.hdr, sizeof(wr.hdr), 1, wr.fp);
    wr.pad64();
    wr.hdr.config_json_offset = wr.tell();
    wr.hdr.config_json_bytes = cfg_json.size();
    std::fwrite(cfg_json.data(), 1, cfg_json.size(), wr.fp);
    wr.pad64();
    wr.hdr.data_offset = wr.tell();

    Rng rng;
    auto rand_vec = [&](size_t n, float mag) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = rng.uniform(-mag, mag);
        return v;
    };
    auto norm_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = rng.uniform(0.8f, 1.2f);
        return v;
    };

    const uint64_t C = out_cfg.hidden_size;
    const uint64_t Q = out_cfg.q_width();
    const uint64_t KV = out_cfg.kv_width();
    const uint64_t H = out_cfg.num_attention_heads;
    const uint64_t KVH = out_cfg.num_key_value_heads;
    const uint64_t DREL = out_cfg.d_rel;
    const uint64_t REXT = out_cfg.rel_extent;
    const uint64_t E = out_cfg.n_routed_experts;
    const uint64_t M = out_cfg.intermediate_size;
    const uint64_t RANK = out_cfg.loop.gate_rank;
    const uint64_t VOCAB = out_cfg.unpadded_vocab_size;
    const uint64_t CORE = out_cfg.loop.core_end - out_cfg.loop.core_start;

    std::unordered_set<int> local_set(out_cfg.local_layer_ids.begin(), out_cfg.local_layer_ids.end());

    // Global tensors
    wr.write_bf16("model.llm.embed.weight", {VOCAB, C}, rand_vec(VOCAB * C, 0.5f), TENSOR_FLAG_HOST_PINNED, cw);
    wr.write_bf16("model.llm.embed_norm.weight", {C}, norm_vec(C), TENSOR_FLAG_GPU_RESIDENT, cw);
    wr.write_fp32("model.llm.attn_res.output_query", {C}, rand_vec(C, 0.2f), TENSOR_FLAG_GPU_RESIDENT | TENSOR_FLAG_L2_PERSIST, cw);
    wr.write_fp32("model.llm.middle_cycle_cross_pass_queries", {2 * CORE, C}, rand_vec(2 * CORE * C, 0.2f),
                  TENSOR_FLAG_GPU_RESIDENT | TENSOR_FLAG_L2_PERSIST, cw);
    wr.write_fp32("model.llm.middle_cycle_cross_pass_kv_queries", {2 * CORE, C}, rand_vec(2 * CORE * C, 0.2f),
                  TENSOR_FLAG_GPU_RESIDENT | TENSOR_FLAG_L2_PERSIST, cw);
    wr.write_bf16("model.llm.norm.weight", {C}, norm_vec(C), TENSOR_FLAG_GPU_RESIDENT, cw);
    wr.write_q6_g32("model.llm.unembed.weight", VOCAB, C, rand_vec(VOCAB * C, 0.25f), TENSOR_FLAG_GPU_RESIDENT, cw);

    for (int i = 0; i < out_cfg.num_hidden_layers - 1; ++i) {
        const bool next_global = (local_set.find(i + 1) == local_set.end());
        if (next_global) {
            wr.write_fp32("model.llm.attn_res.attn_queries." + std::to_string(i), {3, C}, rand_vec(3 * C, 0.2f),
                          TENSOR_FLAG_GPU_RESIDENT | TENSOR_FLAG_L2_PERSIST, cw);
        } else {
            wr.write_fp32("model.llm.attn_res.attn_queries." + std::to_string(i), {C}, rand_vec(C, 0.2f),
                          TENSOR_FLAG_GPU_RESIDENT | TENSOR_FLAG_L2_PERSIST, cw);
        }
    }
    for (int i = 0; i < out_cfg.num_hidden_layers; ++i) {
        wr.write_fp32("model.llm.attn_res.mlp_queries." + std::to_string(i), {C}, rand_vec(C, 0.2f),
                      TENSOR_FLAG_GPU_RESIDENT | TENSOR_FLAG_L2_PERSIST, cw);
    }

    // 24 physical layers
    for (int L = 0; L < out_cfg.num_hidden_layers; ++L) {
        const std::string p = "model.llm.layers." + std::to_string(L);
        const bool is_global = (local_set.find(L) == local_set.end());
        const bool is_core = (L >= out_cfg.loop.core_start && L < out_cfg.loop.core_end);
        const uint32_t l2_flag = TENSOR_FLAG_GPU_RESIDENT | (is_core ? TENSOR_FLAG_L2_PERSIST : 0u);

        wr.write_q6_g32(p + ".attn.wq_du.weight", Q, C, rand_vec(Q * C, 0.08f), TENSOR_FLAG_GPU_RESIDENT, cw);
        wr.write_q6_g32(p + ".attn.wk_dv.weight", KV, C, rand_vec(KV * C, 0.08f), TENSOR_FLAG_GPU_RESIDENT, cw);
        wr.write_q6_g32(p + ".attn.wv_dv.weight", KV, C, rand_vec(KV * C, 0.08f), TENSOR_FLAG_GPU_RESIDENT, cw);
        wr.write_q6_g32(p + ".attn.wo_ud.weight", C, Q, rand_vec(C * Q, 0.05f), TENSOR_FLAG_GPU_RESIDENT, cw);
        wr.write_q6_g32(p + ".attn.gate_attn.weight", Q, C, rand_vec(Q * C, 0.08f), TENSOR_FLAG_GPU_RESIDENT, cw);
        wr.write_q6_g32(p + ".attn.wr_du.weight", H * DREL, C, rand_vec(H * DREL * C, 0.08f), TENSOR_FLAG_GPU_RESIDENT, cw);

        wr.write_bf16(p + ".attn.attn_sink_proj.weight", {H, C}, rand_vec(H * C, 0.05f), l2_flag, cw);
        wr.write_bf16(p + ".attn.q_l2_clip.scale", {H, 128}, norm_vec(H * 128), l2_flag, cw);
        wr.write_bf16(p + ".attn.rel_l2_clip.scale", {H, DREL}, norm_vec(H * DREL), l2_flag, cw);
        wr.write_bf16(p + ".attn.rel_logits_proj.proj", {DREL, REXT}, rand_vec(DREL * REXT, 0.05f), l2_flag, cw);
        wr.write_bf16(p + ".attn_sconv.weight", {C, 1, 4}, rand_vec(C * 4, 0.25f), l2_flag, cw);
        wr.write_bf16(p + ".mlp_sconv.weight", {C, 1, 4}, rand_vec(C * 4, 0.25f), l2_flag, cw);

        if (is_global) {
            wr.write_bf16(p + ".q_input_norm.weight", {C}, norm_vec(C), l2_flag, cw);
            wr.write_bf16(p + ".k_input_norm.weight", {C}, norm_vec(C), l2_flag, cw);
            wr.write_bf16(p + ".v_input_norm.weight", {C}, norm_vec(C), l2_flag, cw);
            wr.write_bf16(p + ".attn.k_sconv.static_w", {4, KV}, rand_vec(4 * KV, 0.25f), l2_flag, cw);
            wr.write_bf16(p + ".attn.k_sconv.weight_proj", {KVH * 4, C}, rand_vec(KVH * 4 * C, 0.05f), l2_flag, cw);
            wr.write_bf16(p + ".attn.v_sconv.static_w", {4, KV}, rand_vec(4 * KV, 0.25f), l2_flag, cw);
            wr.write_bf16(p + ".attn.v_sconv.weight_proj", {KVH * 4, C}, rand_vec(KVH * 4 * C, 0.05f), l2_flag, cw);
        } else {
            wr.write_bf16(p + ".attn_norm.weight", {C}, norm_vec(C), l2_flag, cw);
            wr.write_bf16(p + ".attn.k_sconv.weight", {KV, 1, 4}, rand_vec(KV * 4, 0.25f), l2_flag, cw);
            wr.write_bf16(p + ".attn.v_sconv.weight", {KV, 1, 4}, rand_vec(KV * 4, 0.25f), l2_flag, cw);
        }

        wr.write_bf16(p + ".mlp_norm.weight", {C}, norm_vec(C), l2_flag, cw);
        wr.write_bf16(p + ".mlp.gate.weight", {E, C}, rand_vec(E * C, 0.1f), l2_flag, cw);
        wr.write_fp32(p + ".mlp.gate.bias", {E}, rand_vec(E, 0.8f), l2_flag, cw);

        if (is_core) {
            wr.write_nvfp4(p + ".mlp.experts.w13", E, 2 * M, C, rng, 1.5f, cw);
            wr.write_nvfp4(p + ".mlp.experts.w2", E, C, M, rng, 1.5f, cw);
            for (const char* role : {"attn", "k", "v", "mlp"}) {
                const std::string cp = p + ".controllers." + role;
                wr.write_bf16(cp + ".down_weight", {RANK, 2 * C}, rand_vec(RANK * 2 * C, 0.05f), TENSOR_FLAG_GPU_RESIDENT, cw);
                wr.write_bf16(cp + ".forget_weight", {C, RANK}, rand_vec(C * RANK, 0.05f), TENSOR_FLAG_GPU_RESIDENT, cw);
                wr.write_bf16(cp + ".gain_weight", {C, RANK}, rand_vec(C * RANK, 0.05f), TENSOR_FLAG_GPU_RESIDENT, cw);
            }
        } else {
            wr.write_nf3(p + ".mlp.experts.w13", E, 2 * M, C, rng, 0.04f, cw);
            wr.write_nf3(p + ".mlp.experts.w2", E, C, M, rng, 0.04f, cw);
        }
    }

    if (with_drafter) {
        // The tensors of DSparkDrafter::bind_weights. Shapes follow the kernels: head dimension 128, 3 query heads
        // for each KV head, Markov rank 256 (the persistent top-1 kernel), fuse rows = layers + the Markov head.
        const MtpConfig& m = out_cfg.mtp;
        const uint32_t df = TENSOR_FLAG_GPU_RESIDENT | TENSOR_FLAG_DRAFTER;
        const uint64_t DC = m.hidden_size;
        const uint64_t DQ = static_cast<uint64_t>(m.num_attention_heads) * m.head_dim;
        const uint64_t DKV = static_cast<uint64_t>(m.num_key_value_heads) * m.head_dim;
        const uint64_t DIM = m.intermediate_size;
        const uint64_t R = m.markov_rank;
        const uint64_t HD = m.head_dim;
        const uint64_t TAPS = m.target_layer_ids.size();
        wr.write_bf16("mtp.fuse_weight", {static_cast<uint64_t>(m.num_hidden_layers) + 1, TAPS},
                      rand_vec((m.num_hidden_layers + 1) * TAPS, 0.5f), df, cw);
        wr.write_bf16("mtp.mask_embed", {DC}, rand_vec(DC, 0.5f), df, cw);
        wr.write_bf16("mtp.norm.weight", {DC}, norm_vec(DC), df, cw);
        wr.write_bf16("mtp.markov_head.dflare_norm.weight", {DC}, norm_vec(DC), df, cw);
        const uint64_t RK = 2 * R + 2 * DC;   // rnn_proj columns: state, markov_w1 of the last token, hidden, recurrent context
        std::vector<float> rnn_w = rand_vec(3 * R * RK, 0.05f), rnn_b = rand_vec(3 * R, 0.1f);
        std::vector<float> ho_w = rand_vec(DC * R, 0.1f), ho_b = rand_vec(DC, 0.1f), w1 = rand_vec(VOCAB * R, 0.5f);
        if (bigrams) {
            std::fill(rnn_w.begin(), rnn_w.end(), 0.0f);
            std::fill(rnn_b.begin(), rnn_b.end(), 0.0f);
            std::fill(ho_w.begin(), ho_w.end(), 0.0f);
            std::fill(ho_b.begin(), ho_b.end(), 0.0f);
            std::fill(w1.begin(), w1.end(), 0.0f);
            // output part of the gate: o_in[j] = 8 x markov_w1[last token][j]; the latent is tanh(o_in)
            for (uint64_t j = 0; j < R; ++j) rnn_w[(2 * R + j) * RK + (R + j)] = 8.0f;
            const std::vector<float>& unembed = cw.f32.at("model.llm.unembed.weight");   // dequantized, [VOCAB, C]
            std::vector<char> has_code(VOCAB, 0);
            uint64_t j = 0;
            for (const auto& bg : *bigrams) {
                const uint64_t t = static_cast<uint64_t>(bg.first), nx = static_cast<uint64_t>(bg.second);
                if (j >= R || t >= VOCAB || nx >= VOCAB || has_code[t] || DC != C) continue;
                has_code[t] = 1;
                w1[t * R + j] = 4.0f;
                for (uint64_t c = 0; c < DC; ++c) ho_w[c * R + j] = 12.0f * unembed[nx * C + c];
                ++j;
            }
        }
        wr.write_q8_g32("mtp.markov_head.rnn_proj.weight", 3 * R, RK, rnn_w, df, cw);
        wr.write_bf16("mtp.markov_head.rnn_proj.bias", {3 * R}, rnn_b, df, cw);
        wr.write_bf16("mtp.markov_head.hidden_out.weight", {DC, R}, ho_w, df, cw);
        wr.write_bf16("mtp.markov_head.hidden_out.bias", {DC}, ho_b, df, cw);
        wr.write_q8_g32("mtp.markov_head.markov_w1.weight", VOCAB, R, w1, df, cw);
        for (int L = 0; L < m.num_hidden_layers; ++L) {
            const std::string p = "mtp.layers." + std::to_string(L);
            wr.write_bf16(p + ".dflare_norm.weight", {DC}, norm_vec(DC), df, cw);
            wr.write_bf16(p + ".input_layernorm.weight", {DC}, norm_vec(DC), df, cw);
            wr.write_bf16(p + ".post_attention_layernorm.weight", {DC}, norm_vec(DC), df, cw);
            wr.write_q6_g32(p + ".self_attn.q_proj.weight", DQ, DC, rand_vec(DQ * DC, 0.08f), df, cw);
            wr.write_q6_g32(p + ".self_attn.k_proj.weight", DKV, DC, rand_vec(DKV * DC, 0.08f), df, cw);
            wr.write_q6_g32(p + ".self_attn.v_proj.weight", DKV, DC, rand_vec(DKV * DC, 0.08f), df, cw);
            wr.write_q6_g32(p + ".self_attn.o_proj.weight", DC, DQ, rand_vec(DC * DQ, 0.05f), df, cw);
            wr.write_q6_g32(p + ".self_attn.k_proj_ctx.weight", DKV, DC, rand_vec(DKV * DC, 0.08f), df, cw);
            wr.write_q6_g32(p + ".self_attn.v_proj_ctx.weight", DKV, DC, rand_vec(DKV * DC, 0.08f), df, cw);
            wr.write_bf16(p + ".self_attn.q_norm.weight", {HD}, norm_vec(HD), df, cw);
            wr.write_bf16(p + ".self_attn.k_norm.weight", {HD}, norm_vec(HD), df, cw);
            wr.write_bf16(p + ".self_attn.k_norm_ctx.weight", {HD}, norm_vec(HD), df, cw);
            wr.write_q6_g32(p + ".mlp.gate_proj.weight", DIM, DC, rand_vec(DIM * DC, 0.08f), df, cw);
            wr.write_q6_g32(p + ".mlp.up_proj.weight", DIM, DC, rand_vec(DIM * DC, 0.08f), df, cw);
            wr.write_q6_g32(p + ".mlp.down_proj.weight", DC, DIM, rand_vec(DC * DIM, 0.05f), df, cw);
        }
    }

    wr.pad64();
    wr.hdr.num_tensors = static_cast<uint32_t>(wr.entries.size());
    wr.hdr.tensor_table_offset = wr.tell();
    std::fwrite(wr.entries.data(), sizeof(Ik4060TensorEntry), wr.entries.size(), wr.fp);
#if defined(_WIN32)
    _fseeki64(wr.fp, 0, SEEK_SET);
#else
    fseeko(wr.fp, 0, SEEK_SET);
#endif
    std::fwrite(&wr.hdr, sizeof(wr.hdr), 1, wr.fp);
    std::fclose(wr.fp);
    return true;
}

}  // namespace
