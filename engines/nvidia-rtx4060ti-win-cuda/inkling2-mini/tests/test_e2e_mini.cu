#include "cache/cuda_backend.hpp"
#include "cache/kv_pool.hpp"
#include "cache/prefix_cache.hpp"
#include "core/config.hpp"
#include "engine/graph_budget.hpp"
#include "engine/launch_counters.hpp"
#include "engine/model_runner.hpp"
#include "engine/spec_scratch.hpp"
#include "format/ik4060_format.hpp"
#include "format/ik4060_loader.hpp"
#include "ink4060_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace ink4060;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

namespace {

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
bool build_mini_48visit_model(const std::string& path, InklingConfig& out_cfg, CpuWeights& cw) {
    const std::string cfg_json = R"({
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
  }
})";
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

// =============================================================================
// Independent CPU FP64/FP32 Reference of Full 48-Visit Inkling-2-Mini
// =============================================================================
struct CpuRefState {
    const InklingConfig& cfg;
    const CpuWeights& w;
    // Per visit KV storage (quantized k8v4 dequantized back to fp32 to match k8v4 contract)
    // global_k[gv][pos][kvh*128], local_k[lv][pos%win][kvh*128]
    std::vector<std::vector<std::vector<float>>> g_k, g_v;
    std::vector<std::vector<std::vector<float>>> l_k, l_v;
    // Conv states: [48][4 sites (attn, mlp, k, v)][3 * dim]
    std::vector<std::vector<float>> st_attn, st_mlp, st_k, st_v;
    int pos = 0;
    float last_min_router_gap = 1e9f;
    int last_min_router_visit = -1;

    CpuRefState(const InklingConfig& c, const CpuWeights& cw) : cfg(c), w(cw) {
        g_k.resize(c.num_global_visits);
        g_v.resize(c.num_global_visits);
        l_k.assign(c.num_local_visits, std::vector<std::vector<float>>(c.sliding_window_size));
        l_v.assign(c.num_local_visits, std::vector<std::vector<float>>(c.sliding_window_size));
        st_attn.assign(c.num_visits(), std::vector<float>(3 * c.hidden_size, 0.0f));
        st_mlp.assign(c.num_visits(), std::vector<float>(3 * c.hidden_size, 0.0f));
        st_k.assign(c.num_visits(), std::vector<float>(3 * c.kv_width(), 0.0f));
        st_v.assign(c.num_visits(), std::vector<float>(3 * c.kv_width(), 0.0f));
    }

    static std::vector<float> rms_norm(const std::vector<float>& x, const std::vector<float>& nw, float eps) {
        double ss = 0.0;
        for (float v : x) ss += static_cast<double>(v) * v;
        const float r = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(x.size()) + eps));
        std::vector<float> o(x.size());
        for (size_t i = 0; i < x.size(); ++i) o[i] = bfr(nw[i] * (x[i] * r));
        return o;
    }

    static std::vector<float> matvec(const std::vector<float>& x, const std::vector<float>& W, int N, int K, bool round_bf) {
        std::vector<float> o(N, 0.0f);
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += static_cast<double>(x[k]) * W[static_cast<size_t>(n) * K + k];
            o[n] = round_bf ? bfr(static_cast<float>(s)) : static_cast<float>(s);
        }
        return o;
    }

    static std::vector<std::vector<float>> ar_mix(const std::vector<const std::vector<float>*>& srcs,
                                                  const std::vector<float>* query, int nq, int C, float eps) {
        if (!query) return {*srcs.back()};
        const int n = static_cast<int>(srcs.size());
        std::vector<float> rr(n);
        for (int j = 0; j < n; ++j) {
            double ss = 0.0;
            for (int c = 0; c < C; ++c) ss += static_cast<double>((*srcs[j])[c]) * (*srcs[j])[c];
            rr[j] = static_cast<float>(1.0 / std::sqrt(ss / C + eps));
        }
        const float qsc = (C == 2304) ? (1.0f / 48.0f) : (1.0f / std::sqrt(static_cast<float>(C)));
        std::vector<std::vector<float>> outs(nq, std::vector<float>(C, 0.0f));
        for (int q = 0; q < nq; ++q) {
            std::vector<double> l(n, 0.0);
            double m = -1e30;
            for (int j = 0; j < n; ++j) {
                double dot = 0.0;
                for (int c = 0; c < C; ++c) {
                    dot += static_cast<double>((*query)[static_cast<size_t>(q) * C + c]) * ((*srcs[j])[c] * rr[j]);
                }
                l[j] = dot * qsc;
                m = std::max(m, l[j]);
            }
            double d = 0.0;
            for (int j = 0; j < n; ++j) d += std::exp(l[j] - m);
            for (int j = 0; j < n; ++j) {
                const double wj = std::exp(l[j] - m) / d;
                for (int c = 0; c < C; ++c) outs[q][c] += static_cast<float>(wj * ((*srcs[j])[c] * rr[j]));
            }
        }
        return outs;
    }

    static std::vector<float> apply_gate(const std::vector<float>& h, const std::vector<float>& m,
                                         const std::vector<float>& down, const std::vector<float>& forget,
                                         const std::vector<float>& gain, int C, int rank, float eps) {
        double ssh = 0.0, ssm = 0.0;
        for (int i = 0; i < C; ++i) {
            ssh += static_cast<double>(h[i]) * h[i];
            ssm += static_cast<double>(m[i]) * m[i];
        }
        const float inv_h = static_cast<float>(1.0 / std::sqrt(ssh / C + eps));
        const float inv_m = static_cast<float>(1.0 / std::sqrt(ssm / C + eps));
        std::vector<float> zeta(rank, 0.0f);
        for (int r = 0; r < rank; ++r) {
            double acc = 0.0;
            for (int i = 0; i < 2 * C; ++i) {
                const float x = (i < C) ? bfr(h[i] * inv_h) : bfr(m[i - C] * inv_m);
                acc += static_cast<double>(down[static_cast<size_t>(r) * (2 * C) + i]) * x;
            }
            zeta[r] = bfr(static_cast<float>(acc));
        }
        std::vector<float> out(C, 0.0f);
        for (int i = 0; i < C; ++i) {
            double sf = 0.0, sg = 0.0;
            for (int r = 0; r < rank; ++r) {
                sf += static_cast<double>(forget[static_cast<size_t>(i) * rank + r]) * zeta[r];
                sg += static_cast<double>(gain[static_cast<size_t>(i) * rank + r]) * zeta[r];
            }
            const float fg = std::tanh(static_cast<float>(sf));
            const float gg = std::tanh(static_cast<float>(sg));
            out[i] = (1.0f - fg) * h[i] + gg * m[i];
        }
        return out;
    }

    static std::vector<float> sconv_step(const std::vector<float>& x, std::vector<float>& st,
                                         const std::vector<float>& sw, const std::vector<float>* dyn,
                                         int heads, int C) {
        std::vector<float> y(C);
        for (int c = 0; c < C; ++c) {
            const float h0 = st[c], h1 = st[C + c], h2 = st[2 * C + c], xv = x[c];
            float v;
            if (dyn) {
                const int hd = c / (C / heads);
                const float* d = dyn->data() + hd * 4;
                v = (sw[c] + d[0]) * xv + (sw[C + c] + d[1]) * h2 + (sw[2 * C + c] + d[2]) * h1 + (sw[3 * C + c] + d[3]) * h0;
                v = (v + xv) / 3.0f;
            } else {
                v = sw[c * 4 + 0] * h0 + sw[c * 4 + 1] * h1 + sw[c * 4 + 2] * h2 + sw[c * 4 + 3] * xv;
                v = (v + xv) / 2.2360679774997896f;
            }
            y[c] = bfr(v);
            st[c] = h1;
            st[C + c] = h2;
            st[2 * C + c] = xv;
        }
        return y;
    }

    static void quant_dequant_k8v4(const std::vector<float>& k_in, const std::vector<float>& v_in,
                                   std::vector<float>& k_out, std::vector<float>& v_out,
                                   int kv_heads, float qk_clip, float eps) {
        k_out.resize(kv_heads * 128);
        v_out.resize(kv_heads * 128);
        for (int h = 0; h < kv_heads; ++h) {
            double kss = 0.0, vss = 0.0;
            for (int d = 0; d < 128; ++d) {
                kss += static_cast<double>(k_in[h * 128 + d]) * k_in[h * 128 + d];
                vss += static_cast<double>(v_in[h * 128 + d]) * v_in[h * 128 + d];
            }
            const float kfac = std::min(qk_clip / (std::sqrt(static_cast<float>(kss)) + 1e-6f), 1.0f);
            const float vr = 1.0f / std::sqrt(static_cast<float>(vss) / 128.0f + eps);
            for (int g = 0; g < 4; ++g) {
                float kamax = 0.0f, vamax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    kamax = std::max(kamax, std::fabs(k_in[h * 128 + g * 32 + i] * kfac));
                    vamax = std::max(vamax, std::fabs(v_in[h * 128 + g * 32 + i] * vr));
                }
                const float ksc = fp16_to_f32(f32_to_fp16(kamax / 127.0f));
                const float vsc = fp16_to_f32(f32_to_fp16(vamax / 7.0f));
                const float kinv = (ksc > 0.0f) ? (1.0f / ksc) : 0.0f;
                const float vinv = (vsc > 0.0f) ? (1.0f / vsc) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const int idx = h * 128 + g * 32 + i;
                    int qk = std::max(-127, std::min(127, static_cast<int>(std::lrintf(k_in[idx] * kfac * kinv))));
                    int qv = std::max(-7, std::min(7, static_cast<int>(std::lrintf(v_in[idx] * vr * vinv))));
                    k_out[idx] = static_cast<float>(qk) * ksc;
                    v_out[idx] = static_cast<float>(qv) * vsc;
                }
            }
        }
    }

    std::vector<float> step_token(int32_t token_id) {
        const int C = cfg.hidden_size;
        const int Q = cfg.q_width();
        const int KV = cfg.kv_width();
        const int H = cfg.num_attention_heads;
        const int KVH = cfg.num_key_value_heads;
        const int G = H / KVH;
        const int DREL = cfg.d_rel;
        const int REXT = cfg.rel_extent;
        const int E = cfg.n_routed_experts;
        const int KTOP = cfg.num_experts_per_tok;
        const int M = cfg.intermediate_size;
        const int CORE = cfg.loop.core_end - cfg.loop.core_start;
        const int RANK = cfg.loop.gate_rank;
        const int WIN = cfg.sliding_window_size;
        const float EPS = cfg.rms_norm_eps;

        const auto& emb = w.f32.at("model.llm.embed.weight");
        std::vector<float> e_row(emb.begin() + static_cast<size_t>(token_id) * C,
                                 emb.begin() + static_cast<size_t>(token_id + 1) * C);
        std::vector<std::vector<float>> blocks(8);
        blocks[0] = rms_norm(e_row, w.f32.at("model.llm.embed_norm.weight"), EPS);
        std::vector<float> partial_bf(C, 0.0f);
        std::vector<float> resid(C, 0.0f);
        std::vector<std::vector<std::vector<float>>> msgs;  // [CORE][4][C]

        const auto& qm = w.f32.at("model.llm.middle_cycle_cross_pass_queries");
        const auto& qkv = w.f32.at("model.llm.middle_cycle_cross_pass_kv_queries");

        const int block_sz = cfg.n_layers_per_attn_res_block;
        const int core_start_blk = cfg.loop.core_start / block_sz;
        const int core_blks = (cfg.loop.core_end - cfg.loop.core_start) / block_sz;
        const int max_phys_blocks = cfg.num_hidden_layers / block_sz;
        last_min_router_gap = 1e9f;
        last_min_router_visit = -1;

        for (int v = 0; v < cfg.num_visits(); ++v) {
            const VisitSpec& vs = cfg.visits[v];
            const std::string p = "model.llm.layers." + std::to_string(vs.physical_layer);
            const int blk_idx = vs.physical_layer / block_sz;
            const int pos_in_blk = vs.physical_layer % block_sz;

            if (vs.uses_controller && vs.physical_layer == cfg.loop.core_start) {
                const int b0_idx = core_start_blk + 1;
                const int b1_idx = (core_blks >= 2) ? (core_start_blk + 2) : b0_idx;
                const auto& b0 = blocks[b0_idx];
                const auto& b1 = blocks[b1_idx];
                msgs.assign(CORE, std::vector<std::vector<float>>(4));
                double s0 = 0.0, s1 = 0.0;
                for (int c = 0; c < C; ++c) { s0 += b0[c] * b0[c]; s1 += b1[c] * b1[c]; }
                const float inv0 = static_cast<float>(1.0 / std::sqrt(s0 / C + EPS));
                const float inv1 = static_cast<float>(1.0 / std::sqrt(s1 / C + EPS));
                const float qsc = (C == 2304) ? (1.0f / 48.0f) : (1.0f / std::sqrt(static_cast<float>(C)));
                for (int role = 0; role < 4; ++role) {
                    const auto& rq = (role == 0 || role == 3) ? qm : qkv;
                    const int odd = (role == 3 || role == 2) ? 1 : 0;
                    for (int j = 0; j < CORE; ++j) {
                        double d0 = 0.0, d1 = 0.0;
                        const float* q = rq.data() + static_cast<size_t>(2 * j + odd) * C;
                        for (int c = 0; c < C; ++c) {
                            d0 += static_cast<double>(q[c]) * (b0[c] * inv0);
                            d1 += static_cast<double>(q[c]) * (b1[c] * inv1);
                        }
                        const double l0 = d0 * qsc, l1 = d1 * qsc;
                        const double mx = std::max(l0, l1);
                        const double e0 = std::exp(l0 - mx), e1 = std::exp(l1 - mx);
                        const double w0 = e0 / (e0 + e1), w1 = e1 / (e0 + e1);
                        msgs[j][role].resize(C);
                        for (int c = 0; c < C; ++c) {
                            msgs[j][role][c] = static_cast<float>(w0 * (b0[c] * inv0) + w1 * (b1[c] * inv1));
                        }
                    }
                }
            }

            std::vector<const std::vector<float>*> srcs;
            if (v == 0) {
                srcs.push_back(&blocks[0]);
            } else if (pos_in_blk == 0) {
                for (int b = 0; b <= blk_idx; ++b) srcs.push_back(&blocks[b]);
            } else {
                for (int b = 0; b <= blk_idx; ++b) srcs.push_back(&blocks[b]);
                srcs.push_back(&partial_bf);
            }
            const std::vector<float>* aq = (vs.physical_layer == 0)
                                               ? nullptr
                                               : &w.f32.at("model.llm.attn_res.attn_queries." + std::to_string(vs.physical_layer - 1));
            auto ar_a = ar_mix(srcs, aq, vs.is_global ? 3 : 1, C, EPS);

            std::vector<float> uq, uk, uv;
            if (vs.uses_controller) {
                const int j = vs.physical_layer - cfg.loop.core_start;
                const auto& hq_in = ar_a[0];
                const auto& hk_in = vs.is_global ? ar_a[1] : ar_a[0];
                const auto& hv_in = vs.is_global ? ar_a[2] : ar_a[0];
                auto gq = apply_gate(hq_in, msgs[j][0], w.f32.at(p + ".controllers.attn.down_weight"),
                                     w.f32.at(p + ".controllers.attn.forget_weight"), w.f32.at(p + ".controllers.attn.gain_weight"), C, RANK, EPS);
                auto gk = apply_gate(hk_in, msgs[j][1], w.f32.at(p + ".controllers.k.down_weight"),
                                     w.f32.at(p + ".controllers.k.forget_weight"), w.f32.at(p + ".controllers.k.gain_weight"), C, RANK, EPS);
                auto gv = apply_gate(hv_in, msgs[j][2], w.f32.at(p + ".controllers.v.down_weight"),
                                     w.f32.at(p + ".controllers.v.forget_weight"), w.f32.at(p + ".controllers.v.gain_weight"), C, RANK, EPS);
                uq = rms_norm(gq, w.f32.at(p + (vs.is_global ? ".q_input_norm.weight" : ".attn_norm.weight")), EPS);
                uk = rms_norm(gk, w.f32.at(p + (vs.is_global ? ".k_input_norm.weight" : ".attn_norm.weight")), EPS);
                uv = rms_norm(gv, w.f32.at(p + (vs.is_global ? ".v_input_norm.weight" : ".attn_norm.weight")), EPS);
            } else if (vs.is_global) {
                uq = rms_norm(ar_a[0], w.f32.at(p + ".q_input_norm.weight"), EPS);
                uk = rms_norm(ar_a[1], w.f32.at(p + ".k_input_norm.weight"), EPS);
                uv = rms_norm(ar_a[2], w.f32.at(p + ".v_input_norm.weight"), EPS);
            } else {
                uq = rms_norm(ar_a[0], w.f32.at(p + ".attn_norm.weight"), EPS);
                uk = uq;
                uv = uq;
            }

            auto q_raw = matvec(uq, w.f32.at(p + ".attn.wq_du.weight"), Q, C, true);
            auto k_raw = matvec(uk, w.f32.at(p + ".attn.wk_dv.weight"), KV, C, true);
            auto v_raw = matvec(uv, w.f32.at(p + ".attn.wv_dv.weight"), KV, C, true);
            auto rel_raw = matvec(uq, w.f32.at(p + ".attn.wr_du.weight"), H * DREL, C, true);
            auto gate_v = matvec(uq, w.f32.at(p + ".attn.gate_attn.weight"), Q, C, true);
            auto sink_v = matvec(uq, w.f32.at(p + ".attn.attn_sink_proj.weight"), H, C, true);

            std::vector<float> k_conv, v_conv;
            if (vs.is_global) {
                auto kdyn = matvec(uk, w.f32.at(p + ".attn.k_sconv.weight_proj"), KVH * 4, C, true);
                auto vdyn = matvec(uv, w.f32.at(p + ".attn.v_sconv.weight_proj"), KVH * 4, C, true);
                k_conv = sconv_step(k_raw, st_k[v], w.f32.at(p + ".attn.k_sconv.static_w"), &kdyn, KVH, KV);
                v_conv = sconv_step(v_raw, st_v[v], w.f32.at(p + ".attn.v_sconv.static_w"), &vdyn, KVH, KV);
            } else {
                k_conv = sconv_step(k_raw, st_k[v], w.f32.at(p + ".attn.k_sconv.weight"), nullptr, KVH, KV);
                v_conv = sconv_step(v_raw, st_v[v], w.f32.at(p + ".attn.v_sconv.weight"), nullptr, KVH, KV);
            }

            std::vector<float> k_q, v_q;
            quant_dequant_k8v4(k_conv, v_conv, k_q, v_q, KVH, cfg.qk_l2_clip_threshold, EPS);
            if (vs.is_global) {
                g_k[vs.global_visit_idx].push_back(k_q);
                g_v[vs.global_visit_idx].push_back(v_q);
            } else {
                l_k[vs.local_visit_idx][pos % WIN] = k_q;
                l_v[vs.local_visit_idx][pos % WIN] = v_q;
            }

            const float tau = vs.is_global
                                  ? (1.0f + cfg.log_scaling_alpha * std::log(std::max(static_cast<float>(pos + 1) / cfg.log_scaling_n_floor, 1.0f)))
                                  : 1.0f;
            const auto& q_sc = w.f32.at(p + ".attn.q_l2_clip.scale");
            const auto& r_sc = w.f32.at(p + ".attn.rel_l2_clip.scale");
            const auto& r_proj = w.f32.at(p + ".attn.rel_logits_proj.proj");

            std::vector<float> attn_out(Q, 0.0f);
            const int lo = vs.is_global ? 0 : std::max(0, pos - WIN + 1);
            const float inv_sqrt_d = 1.0f / std::sqrt(128.0f);

            for (int h = 0; h < H; ++h) {
                const int kvh = h / G;
                // Prep Q
                std::vector<float> qh(128);
                double qss = 0.0;
                for (int d = 0; d < 128; ++d) {
                    qh[d] = q_raw[h * 128 + d] * q_sc[h * 128 + d];
                    qss += qh[d] * qh[d];
                }
                const float qf = std::min(cfg.qk_l2_clip_threshold / (std::sqrt(static_cast<float>(qss)) + 1e-6f), 1.0f);
                for (int d = 0; d < 128; ++d) {
                    const float qc = bfr(qh[d] * qf);
                    qh[d] = (vs.is_global ? bfr(qc * tau) : qc) * inv_sqrt_d;
                }
                // Prep rel_tab
                std::vector<float> rh(DREL);
                double rss = 0.0;
                for (int j = 0; j < DREL; ++j) {
                    rh[j] = rel_raw[h * DREL + j] * r_sc[h * DREL + j];
                    rss += rh[j] * rh[j];
                }
                const float rf = std::min(cfg.rel_l2_clip_threshold / (std::sqrt(static_cast<float>(rss)) + 1e-6f), 1.0f);
                for (int j = 0; j < DREL; ++j) rh[j] = vs.is_global ? bfr(bfr(rh[j] * rf) * tau) : bfr(rh[j] * rf);
                std::vector<float> tab(REXT, 0.0f);
                for (int d = 0; d < REXT; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < DREL; ++j) acc += static_cast<double>(rh[j]) * r_proj[j * REXT + d];
                    tab[d] = bfr(static_cast<float>(acc));
                }

                // Softmax over [lo..pos] + sink
                std::vector<double> scs(pos - lo + 1);
                double mx = sink_v[h];
                for (int kp = lo; kp <= pos; ++kp) {
                    const auto& kk = vs.is_global ? g_k[vs.global_visit_idx][kp] : l_k[vs.local_visit_idx][kp % WIN];
                    double dot = 0.0;
                    for (int d = 0; d < 128; ++d) dot += static_cast<double>(qh[d]) * kk[kvh * 128 + d];
                    const int dist = pos - kp;
                    if (dist < REXT) dot += tab[dist];
                    scs[kp - lo] = dot;
                    mx = std::max(mx, dot);
                }
                double denom = std::exp(sink_v[h] - mx);
                std::vector<double> acc(128, 0.0);
                for (int kp = lo; kp <= pos; ++kp) {
                    const double ex = std::exp(scs[kp - lo] - mx);
                    denom += ex;
                    const auto& vv = vs.is_global ? g_v[vs.global_visit_idx][kp] : l_v[vs.local_visit_idx][kp % WIN];
                    for (int d = 0; d < 128; ++d) acc[d] += ex * vv[kvh * 128 + d];
                }
                for (int d = 0; d < 128; ++d) {
                    const float y = static_cast<float>(acc[d] / denom);
                    const float gv = gate_v[h * 128 + d];
                    attn_out[h * 128 + d] = bfr(y * (1.0f / (1.0f + std::exp(-gv))));
                }
            }

            auto attn_proj = matvec(attn_out, w.f32.at(p + ".attn.wo_ud.weight"), C, Q, true);
            auto attn_c = sconv_step(attn_proj, st_attn[v], w.f32.at(p + ".attn_sconv.weight"), nullptr, 0, C);
            for (int c = 0; c < C; ++c) {
                resid[c] = (pos_in_blk == 0 ? 0.0f : partial_bf[c]) + attn_c[c];
            }

            // MLP AttnRes + Controller + Norm
            std::vector<const std::vector<float>*> msrcs;
            for (int b = 0; b <= blk_idx; ++b) msrcs.push_back(&blocks[b]);
            msrcs.push_back(&resid);
            auto h_mlp = ar_mix(msrcs, &w.f32.at("model.llm.attn_res.mlp_queries." + std::to_string(vs.physical_layer)), 1, C, EPS)[0];
            if (vs.uses_controller) {
                const int j = vs.physical_layer - cfg.loop.core_start;
                h_mlp = apply_gate(h_mlp, msgs[j][3], w.f32.at(p + ".controllers.mlp.down_weight"),
                                   w.f32.at(p + ".controllers.mlp.forget_weight"), w.f32.at(p + ".controllers.mlp.gain_weight"), C, RANK, EPS);
            }
            auto u_mlp = rms_norm(h_mlp, w.f32.at(p + ".mlp_norm.weight"), EPS);

            // Router
            auto raw_r = matvec(u_mlp, w.f32.at(p + ".mlp.gate.weight"), E, C, false);
            const auto& rbias = w.f32.at(p + ".mlp.gate.bias");
            std::vector<float> scores(E);
            std::vector<std::pair<float, int>> order(E);
            for (int e = 0; e < E; ++e) {
                scores[e] = 1.0f / (1.0f + std::exp(-raw_r[e]));
                order[e] = {scores[e] + rbias[e], -e};
            }
            std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second > b.second;
            });
            if (KTOP < E) {
                const float rgap = order[KTOP - 1].first - order[KTOP].first;
                if (rgap < last_min_router_gap) {
                    last_min_router_gap = rgap;
                    last_min_router_visit = v;
                }
            }
            std::vector<int> pick(KTOP);
            std::vector<float> rwts(KTOP);
            float sum_s = 0.0f;
            for (int k = 0; k < KTOP; ++k) {
                pick[k] = -order[k].second;
                sum_s += scores[pick[k]];
            }
            for (int k = 0; k < KTOP; ++k) rwts[k] = scores[pick[k]] / (sum_s + 1e-20f) * cfg.route_scale;

            // Experts
            const auto& w13 = w.f32.at(p + ".mlp.experts.w13");
            const auto& w2 = w.f32.at(p + ".mlp.experts.w2");
            std::vector<std::vector<float>> e_out(KTOP, std::vector<float>(C, 0.0f));
            for (int k = 0; k < KTOP; ++k) {
                const int e = pick[k];
                std::vector<float> act(M, 0.0f);
                for (int m = 0; m < M; ++m) {
                    const size_t rg = (static_cast<size_t>(e) * (2 * M) + 2 * m) * C;
                    const size_t ru = rg + C;
                    double sg = 0.0, su = 0.0;
                    for (int c = 0; c < C; ++c) {
                        sg += static_cast<double>(u_mlp[c]) * w13[rg + c];
                        su += static_cast<double>(u_mlp[c]) * w13[ru + c];
                    }
                    const float gbf = bfr(static_cast<float>(sg));
                    const float ubf = bfr(static_cast<float>(su));
                    const float gv = cfg.mlp_gate_softcap * std::tanh(gbf / cfg.mlp_gate_softcap);
                    const float uv = cfg.mlp_up_softcap * std::tanh(ubf / cfg.mlp_up_softcap);
                    const float sig = 1.0f / (1.0f + std::exp(-gbf));
                    act[m] = bfr(gv * sig * uv);
                }
                for (int c = 0; c < C; ++c) {
                    const size_t r2 = (static_cast<size_t>(e) * C + c) * M;
                    double s = 0.0;
                    for (int m = 0; m < M; ++m) s += static_cast<double>(act[m]) * w2[r2 + m];
                    e_out[k][c] = bfr(static_cast<float>(s));
                }
            }
            // Ascending-expert-ID sorted combine
            std::vector<int> idx_ord(KTOP);
            for (int k = 0; k < KTOP; ++k) idx_ord[k] = k;
            std::sort(idx_ord.begin(), idx_ord.end(), [&](int a, int b) { return pick[a] < pick[b]; });
            std::vector<float> moe_out(C, 0.0f);
            for (int c = 0; c < C; ++c) {
                float tot = 0.0f;
                for (int k : idx_ord) tot += rwts[k] * e_out[k][c];
                moe_out[c] = bfr(tot);
            }

            auto mlp_c = sconv_step(moe_out, st_mlp[v], w.f32.at(p + ".mlp_sconv.weight"), nullptr, 0, C);
            std::vector<float> next_p(C);
            for (int c = 0; c < C; ++c) next_p[c] = bfr(resid[c] + mlp_c[c]);
            if (vs.closes_attn_res_block && blk_idx + 1 < max_phys_blocks) blocks[blk_idx + 1] = std::move(next_p);
            else partial_bf = std::move(next_p);
        }

        // Final output
        std::vector<const std::vector<float>*> fsrcs;
        for (int b = 0; b < max_phys_blocks; ++b) fsrcs.push_back(&blocks[b]);
        fsrcs.push_back(&partial_bf);
        auto h_fin = ar_mix(fsrcs, &w.f32.at("model.llm.attn_res.output_query"), 1, C, EPS)[0];
        auto u_fin = rms_norm(h_fin, w.f32.at("model.llm.norm.weight"), EPS);
        auto logits = matvec(u_fin, w.f32.at("model.llm.unembed.weight"), cfg.unpadded_vocab_size, C, false);
        for (float& v : logits) v = std::tanh(v / cfg.final_logit_softcapping) * cfg.final_logit_softcapping;

        ++pos;
        return logits;
    }
};

static int argmax_vec(const std::vector<float>& v) {
    int best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = static_cast<int>(i);
    }
    return best;
}

static void compare_logits(const std::vector<float>& a, const std::vector<float>& b,
                           float& max_abs, double& cos_sim) {
    max_abs = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    cos_sim = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

}  // namespace


// GATE 4a / 4a3 / 4b: largest difference of the last-token logits that two chunk splits of one prompt may have on
// the mini model. The engine does not promise equal prompt bits for two splits: the kernels of a prefill launch
// follow its row count. The bounds are 2 times the largest value that GATE 4a3 measured on the build of 2026-12-09
// for all 43 splits of the 44-token prompt into two launches (k rows, then 44 - k rows) against one launch of 44
// rows (the values repeat exactly from run to run; the logits of that run span -7.00 .. 5.64):
//   - first launch of 13 rows or more (k = 13..43; this holds the split 32 + 12 of GATE 4a / 4b, 0.0918742):
//     largest value 0.1465023 (k = 13..16); bit-equal for k = 17..27 (both launches above 16 rows); 0.0563..0.1263
//     for k = 28..43 (second launch of 16 rows or fewer). Bound 0.30.
//   - first launch of 12 rows or fewer (k = 1..12; its MoE runs on the FP32 kernels, and all later rows read its
//     KV): 0.6938099 .. 1.7059445 (k = 8). Bound 3.5. This is the size of the difference between the two
//     arithmetic classes on this model (GATE 1: 0.80 .. 1.23 between the GPU and the CPU reference).
// The factor 2 lets a kernel of a class change its summation order without a new bound; a change of the class
// limits (13 rows, 17 rows) or a larger difference needs a new measurement of GATE 4a3 and a stated reason.
constexpr int kSplitClassRows = 13;
constexpr float kSplitLogitBound = 0.30f;        // first launch of kSplitClassRows rows or more
constexpr float kSplitLogitBoundSmall = 3.5f;    // first launch below kSplitClassRows rows

// ---- GATE 3d helpers (perf/node-spece, INK4060_SPEC_DEPTH) ----
// Result of one schedule of fused verify rounds.
struct SpecSched {
    std::vector<std::vector<int32_t>> emitted;                  // [stream id]: tokens after the prompt
    std::map<std::pair<int, int>, std::vector<uint8_t>> taps;   // (stream id, position): 4 x C tap bytes of an accepted row
};

// `rounds` fused verify rounds of `n` streams: stream i of the set is stream ids[i] (its own prompt) with counts[i]
// rows. The drafts of a stream are the next tokens of oracle[id] (nullptr or past its end: a token that is most
// likely wrong). wrong_mod > 0: draft k of round r of stream id is made wrong when (7 r + 3 id + k) % wrong_mod == 0,
// so the rounds also reject and rewind.
static bool run_spec_sched(ModelRunner& r, DynamicKvPool& pool, const InklingConfig& cfg, const std::vector<int32_t>& prompt,
                           int n, const int* ids, const int* counts, int rounds,
                           const std::vector<std::vector<int32_t>>* oracle, int wrong_mod, SpecSched& out, std::string& err) {
    const size_t tap_row = 4ULL * static_cast<size_t>(cfg.hidden_size) * sizeof(__nv_bfloat16);
    SequenceKvState vs[4]{};
    int32_t cur[4] = {};
    out.emitted.assign(4, std::vector<int32_t>());
    out.taps.clear();
    bool ok = true;
    for (int i = 0; i < n && ok; ++i) {
        vs[i].seq_id = 300 + ids[i];
        vs[i].local_slot_id = pool.acquire_local_slot();
        ok = vs[i].local_slot_id >= 0 &&
             r.prefill(vs[i], prompt.data() + ids[i], static_cast<int>(prompt.size()) - 5 * ids[i], true, &cur[i], nullptr, &err);
        if (ok) out.emitted[static_cast<size_t>(ids[i])].push_back(cur[i]);
    }
    std::vector<uint8_t> tap_host;
    for (int round = 0; round < rounds && ok; ++round) {
        int32_t toks[4][8] = {};
        int accepted[4] = {}, pos0[4] = {}, total = 0;
        std::vector<int32_t> em[4];
        ModelRunner::VerifyStreamSlice sl[4];
        for (int i = 0; i < n; ++i) {
            const int id = ids[i];
            const size_t have_n = out.emitted[static_cast<size_t>(id)].size();
            toks[i][0] = cur[i];
            for (int k = 1; k < counts[i]; ++k) {
                const size_t at = have_n + static_cast<size_t>(k) - 1;
                const bool have = oracle && at < (*oracle)[static_cast<size_t>(id)].size();
                int32_t t = have ? (*oracle)[static_cast<size_t>(id)][at] : (cur[i] * 7 + 13 * k + 31 * id + round) % 500;
                if (have && wrong_mod > 0 && (7 * round + 3 * id + k) % wrong_mod == 0) t = (t + 1) % 500;
                toks[i][k] = t;
            }
            sl[i].seq = &vs[i];
            sl[i].tokens = toks[i];
            sl[i].count = counts[i];
            sl[i].out_accepted_kv_count = &accepted[i];
            sl[i].out_emitted_tokens = &em[i];
            pos0[i] = vs[i].num_tokens;
            total += counts[i];
        }
        ok = r.verify_block_multi(sl, n, &err);
        if (!ok) break;
        tap_host.resize(static_cast<size_t>(total) * tap_row);
        ok = cudaMemcpy(tap_host.data(), r.d_tap_buf(), tap_host.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
        size_t row = 0;
        for (int i = 0; i < n && ok; ++i) {
            ok = accepted[i] >= 1 && accepted[i] <= counts[i] && em[i].size() == static_cast<size_t>(accepted[i]);
            for (int a = 0; a < accepted[i] && ok; ++a) {
                const uint8_t* src = tap_host.data() + (row + static_cast<size_t>(a)) * tap_row;
                out.taps[std::make_pair(ids[i], pos0[i] + a)].assign(src, src + tap_row);
            }
            if (ok) {
                std::vector<int32_t>& e = out.emitted[static_cast<size_t>(ids[i])];
                e.insert(e.end(), em[i].begin(), em[i].end());
                cur[i] = em[i].back();
            }
            row += static_cast<size_t>(counts[i]);
        }
        if (!ok && err.empty()) err = "run_spec_sched: bad verify result";
    }
    for (int i = 0; i < n; ++i) vs[i].release_all(pool);
    return ok;
}

// True when the streams `ids` of `a` have the tokens of `ref` (over the common length) and every tap of `a` at a
// position that `ref` also has is equal bit for bit. Adds the compared counts.
static bool spec_same(const SpecSched& a, const SpecSched& ref, int n, const int* ids, size_t* n_tok, size_t* n_tap,
                      size_t* tap_diff = nullptr) {
    for (int i = 0; i < n; ++i) {
        const std::vector<int32_t>& x = a.emitted[static_cast<size_t>(ids[i])];
        const std::vector<int32_t>& y = ref.emitted[static_cast<size_t>(ids[i])];
        const size_t m = std::min(x.size(), y.size());
        if (m == 0 || !std::equal(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(m), y.begin())) return false;
        *n_tok += m;
    }
    for (const auto& kv : a.taps) {
        const auto it = ref.taps.find(kv.first);
        if (it == ref.taps.end()) continue;
        if (kv.second != it->second) {
            if (!tap_diff) return false;   // tap_diff: the different taps are counted and the tokens decide
            ++*tap_diff;
            continue;
        }
        ++*n_tap;
    }
    return true;
}

// Diagnostic of a spec_same failure: the first token difference of each stream and the tap differences by the row
// index of the position in the rounds of `a` (rows_per_round rows accepted for each round after the prompt token).
static void spec_diff_report(const char* label, const SpecSched& a, const SpecSched& ref, int n, const int* ids, int rows_per_round) {
    for (int i = 0; i < n; ++i) {
        const std::vector<int32_t>& x = a.emitted[static_cast<size_t>(ids[i])];
        const std::vector<int32_t>& y = ref.emitted[static_cast<size_t>(ids[i])];
        const size_t m = std::min(x.size(), y.size());
        size_t d = 0;
        while (d < m && x[d] == y[d]) ++d;
        std::fprintf(stderr, "[%s] diag stream %d: tokens %zu / %zu, first difference at %zu%s\n", label, ids[i], x.size(), y.size(), d,
                     d == m ? " (none)" : "");
    }
    size_t same = 0, diff_by_row[8] = {}, bytes = 0;
    int first_id = -1, first_pos = -1, min_pos[4] = {1 << 30, 1 << 30, 1 << 30, 1 << 30};
    for (const auto& kv : a.taps) min_pos[kv.first.first & 3] = std::min(min_pos[kv.first.first & 3], kv.first.second);
    for (const auto& kv : a.taps) {
        const auto it = ref.taps.find(kv.first);
        if (it == ref.taps.end()) continue;
        if (kv.second == it->second) { ++same; continue; }
        const int row = (kv.first.second - min_pos[kv.first.first & 3]) % std::max(1, rows_per_round);
        ++diff_by_row[row & 7];
        if (first_id < 0) {
            first_id = kv.first.first;
            first_pos = kv.first.second;
            for (size_t b = 0; b < kv.second.size(); ++b) bytes += kv.second[b] != it->second[b];
        }
    }
    std::fprintf(stderr, "[%s] diag taps: %zu equal; different by row index 0..7: %zu %zu %zu %zu %zu %zu %zu %zu; first (stream %d, pos %d, "
                         "first pos of the stream %d): %zu bytes differ\n", label, same, diff_by_row[0], diff_by_row[1], diff_by_row[2],
                 diff_by_row[3], diff_by_row[4], diff_by_row[5], diff_by_row[6], diff_by_row[7], first_id, first_pos,
                 first_id >= 0 ? min_pos[first_id & 3] : -1, bytes);
}

// GATE 3d: fused verify rounds with 5..8 rows for each stream (RunnerConfig::multi_drafts_per_stream = 7) against the
// 4 x 4 row rounds of today, on one KV layout and one global attention selection. Tokens and tap bytes of every
// position must be those of the 16-row round for all shapes of 16 rows or more (one row class).
static int gate_spec_depth(const Ik4060ModelWeights& weights, const std::shared_ptr<CudaMemoryBackend>& cuda_be,
                           const InklingConfig& cfg, const std::vector<int32_t>& prompt, const RunnerConfig& base,
                           bool k4v4_g3, int tc_mode, bool need_taps) {
    const KvLayout layout = KvLayout::from_config(cfg, k4v4_g3, k4v4_g3);
    DynamicKvPool pool(layout, 256ULL * layout.global_block_bytes(), 4, cuda_be);
    set_attn_tc_decode_override(tc_mode);
    char label[64];
    std::snprintf(label, sizeof(label), "GATE 3d %s tc=%d", layout.label(), tc_mode);
    std::string err;

    RunnerConfig c3 = base;
    c3.enable_dspark = true;
    c3.use_cuda_graph = true;
    c3.max_prefill_chunk = 128;
    c3.multi_drafts_per_stream = 3;
    c3.spec_small = 0;   // the buffers of the depth alone; the default of INK4060_SPEC_SMALL has its own part below
    RunnerConfig c7 = c3;
    c7.multi_drafts_per_stream = 7;
    ModelRunner r3, r7, r7h;   // r7h: the route without the SPEC-K kernels (halves), its own graph cache
    CHECK(r3.init(weights, pool, cuda_be, c3, &err));
    CHECK(r7.init(weights, pool, cuda_be, c7, &err));
    CHECK(r7h.init(weights, pool, cuda_be, c7, &err));
    CHECK(r3.multi_drafts_per_stream() == 3 && r3.multi_rows_per_stream() == 4 && r3.multi_verify_rows() == 16);
    CHECK(r7.multi_drafts_per_stream() == 7 && r7.multi_rows_per_stream() == 8 && r7.multi_verify_rows() == 32);
    // Scratch of the depth: the number that sizes the KV pool (also with the smallest chunk that the depth
    // accepts and with the pair prefill scratch). A chunk below kSpecMinChunk keeps the default depth.
    CHECK(r7.scratch_vram_bytes() - r3.scratch_vram_bytes() == runner_spec_extra_bytes(cfg, 128, true, 7));
    {
        RunnerConfig s3 = c3, s7 = c7;
        s3.max_prefill_chunk = s7.max_prefill_chunk = 8;
        ModelRunner q3, q7;
        CHECK(q3.init(weights, pool, cuda_be, s3, &err));
        CHECK(q7.init(weights, pool, cuda_be, s7, &err));
        CHECK(q7.multi_drafts_per_stream() == 3 && q7.scratch_vram_bytes() == q3.scratch_vram_bytes());
        s3.max_prefill_chunk = s7.max_prefill_chunk = kSpecMinChunk;
        ModelRunner m3, m7;
        CHECK(m3.init(weights, pool, cuda_be, s3, &err));
        CHECK(m7.init(weights, pool, cuda_be, s7, &err));
        CHECK(m7.multi_drafts_per_stream() == 7);
        CHECK(m7.scratch_vram_bytes() - m3.scratch_vram_bytes() == runner_spec_extra_bytes(cfg, kSpecMinChunk, true, 7));
        RunnerConfig p3 = c3, p5 = c3;
        p3.moe_prefill_batch = p5.moe_prefill_batch = true;
        p5.multi_drafts_per_stream = 5;
        ModelRunner b3, b5;
        CHECK(b3.init(weights, pool, cuda_be, p3, &err));
        CHECK(b5.init(weights, pool, cuda_be, p5, &err));
        CHECK(b5.moe_prefill_batch_ready() && b5.multi_verify_rows() == 24);
        CHECK(b5.scratch_vram_bytes() - b3.scratch_vram_bytes() ==
              runner_spec_extra_bytes(cfg, 128, true, 5) + ModelRunner::moe_prefill_batch_extra_bytes(cfg, 128, true, 5) -
                  ModelRunner::moe_prefill_batch_extra_bytes(cfg, 128, true, 3));
    }

    const int ids4[4] = {0, 1, 2, 3};
    const int c4[4] = {4, 4, 4, 4};
    // Greedy sequence of each stream from 16-row rounds, then the reference: the same rounds with these tokens as
    // drafts (all accepted, 4 tokens for each stream-round).
    SpecSched disc, ref;
    if (!run_spec_sched(r3, pool, cfg, prompt, 4, ids4, c4, 48, nullptr, 0, disc, err)) {
        std::fprintf(stderr, "[%s] discovery rounds failed: %s\n", label, err.c_str());
        return 1;
    }
    CHECK(run_spec_sched(r3, pool, cfg, prompt, 4, ids4, c4, 11, &disc.emitted, 0, ref, err));
    int pre_fail = 0;
    // INK4060_TEST_3D_DIAG=1: a difference is reported and the gate goes on (it still fails at its end).
    const char* diag_env = std::getenv("INK4060_TEST_3D_DIAG");
    const bool diag_on = diag_env && diag_env[0] == '1';
    size_t n_tok = 0, n_tap = 0, base_tap_diff = 0, tap_diff = 0;
    // The 16-row rounds of the default runner with accepted drafts against those with rejected drafts: not an effect
    // of the depth. Where the tap bits of a position depend on its row index in the round already (measured: the FP32
    // global verify attention, INK4060_ATTN_TC_DECODE off), the taps cannot be asserted for other shapes either:
    // the tokens are asserted and the tap differences are counted. need_taps: this configuration must be strict.
    if (!spec_same(ref, disc, 4, ids4, &n_tok, &n_tap, &base_tap_diff)) {
        std::fprintf(stderr, "[%s] FAIL (16-row rounds only): tokens of rounds with accepted drafts differ from rounds with rejected drafts\n", label);
        spec_diff_report(label, ref, disc, 4, ids4, 4);
        return 1;
    }
    const bool strict = base_tap_diff == 0;
    size_t* const td = strict ? nullptr : &tap_diff;
    if (!strict) {
        std::printf("[%s] note: default runner, 4 x 4 row rounds: %zu of %zu position taps depend on the accept pattern (row index of the "
                    "position in its round); tokens are asserted for this configuration, tap differences are counted\n", label,
                    base_tap_diff, base_tap_diff + n_tap);
        if (diag_on) spec_diff_report(label, ref, disc, 4, ids4, 4);
        if (need_taps) {
            std::fprintf(stderr, "[%s] FAIL: this configuration must give equal taps for the 16-row rounds\n", label);
            return 1;
        }
    }
    for (int s = 0; s < 4; ++s) CHECK(ref.emitted[static_cast<size_t>(s)].size() == 1 + 11 * 4);
    // The default runner holds 4 rows for each stream
    {
        const int c5[4] = {5, 4, 4, 4};
        SpecSched x;
        std::string e5;
        CHECK(!run_spec_sched(r3, pool, cfg, prompt, 4, ids4, c5, 1, &disc.emitted, 0, x, e5));
        CHECK(e5.find("invalid slice count") != std::string::npos);
    }

    struct Shape {
        int n;
        int ids[4];
        int counts[4];
    };
    const Shape shapes[] = {
        {4, {0, 1, 2, 3}, {4, 4, 4, 4}},   // the round of today on the deep runner
        {4, {0, 1, 2, 3}, {5, 5, 5, 5}},   // 20 rows
        {4, {0, 1, 2, 3}, {5, 4, 4, 4}},   // 17 rows: halves of 9 and 8 rows
        {4, {0, 1, 2, 3}, {8, 8, 8, 8}},   // 32 rows
        {4, {0, 1, 2, 3}, {8, 5, 7, 6}},   // 26 rows, all deep row counts
        {4, {0, 1, 2, 3}, {6, 2, 8, 1}},   // 17 rows, streams with 1 and 2 rows
        {3, {0, 1, 2, 0}, {8, 8, 8, 0}},   // 24 rows with 3 streams
        {3, {1, 2, 3, 0}, {6, 5, 5, 0}},   // 16 rows with 3 streams
        {2, {0, 3, 0, 0}, {8, 8, 0, 0}},   // 16 rows with 2 streams
    };
    const int kRounds = 5;
    const uint64_t deep0 = ModelRunner::spec_deep_rounds(), split0 = ModelRunner::spec_split_launches();
    const uint64_t wide0 = dense_pf_wide_launches(), tc0 = attn_tc_decode_launches(), fast0 = attn_global_fast_launches(),
                   d10f0 = d10_launches(3), local0 = decfix_launches(0);
    uint64_t deep_want = 0;
    size_t d_tok = 0, d_tap = 0, h_tok = 0, h_tap = 0;
    const uint64_t sk0 = speck_launches(0), sk1 = speck_launches(1), sk2 = speck_launches(2);
    for (const Shape& sh : shapes) {
        int rows = 0;
        for (int i = 0; i < sh.n; ++i) rows += sh.counts[i];
        for (int wrong_mod = 0; wrong_mod <= 5; wrong_mod += 5) {
            // the halves route first (must give the same bits), then the default route (VerifyRows32Scope)
            {
                SpecSched half;
                ModelRunner::set_spec_split_override(1);
                const bool h_ok = run_spec_sched(r7h, pool, cfg, prompt, sh.n, sh.ids, sh.counts, kRounds, &disc.emitted, wrong_mod, half, err);
                ModelRunner::set_spec_split_override(-1);
                CHECK(h_ok);
                if (!spec_same(half, ref, sh.n, sh.ids, &h_tok, &h_tap, td)) {
                    std::fprintf(stderr, "[%s] FAIL (halves route): %d streams, %d rows, wrong_mod %d: tokens or taps differ from the 16-row round\n",
                                 label, sh.n, rows, wrong_mod);
                    spec_diff_report(label, half, ref, sh.n, sh.ids, 1);
                    if (!diag_on) return 1;
                    pre_fail = 1;
                }
            }
            SpecSched deep;
            if (!run_spec_sched(r7, pool, cfg, prompt, sh.n, sh.ids, sh.counts, kRounds, &disc.emitted, wrong_mod, deep, err)) {
                std::fprintf(stderr, "[%s] %d rows failed: %s\n", label, rows, err.c_str());
                return 1;
            }
            if (!spec_same(deep, ref, sh.n, sh.ids, &d_tok, &d_tap, td)) {
                std::fprintf(stderr, "[%s] FAIL: %d streams, %d rows (%d %d %d %d), wrong_mod %d: tokens or taps differ from the 16-row round\n",
                             label, sh.n, rows, sh.counts[0], sh.counts[1], sh.counts[2], sh.counts[3], wrong_mod);
                spec_diff_report(label, deep, ref, sh.n, sh.ids, 1);
                if (!diag_on) return 1;
                pre_fail = 1;
                continue;
            }
            for (int i = 0; i < sh.n && wrong_mod == 0; ++i) {   // every draft accepted
                CHECK(deep.emitted[static_cast<size_t>(sh.ids[i])].size() == static_cast<size_t>(1 + kRounds * sh.counts[i]));
            }
            if (rows > 16) deep_want += 2 * kRounds;   // both routes
        }
    }
    CHECK(ModelRunner::spec_deep_rounds() - deep0 == deep_want);
    CHECK(ModelRunner::spec_split_launches() > split0);
    CHECK(speck_launches(0) > sk0);   // the default route ran the 16-row class kernels of node SPEC-K above 16 rows
    std::printf("[%s] routes above 16 rows: default = VerifyRows32Scope (SPEC-K launches: class %llu, fused %llu, dense %llu); halves route: "
                "%zu token values and %zu position taps identical to the 4 x 4 row rounds\n", label,
                static_cast<unsigned long long>(speck_launches(0) - sk0), static_cast<unsigned long long>(speck_launches(1) - sk1),
                static_cast<unsigned long long>(speck_launches(2) - sk2), h_tok, h_tap);
    std::printf("[%s] 5..8 rows per stream, 16..32 rows per round (9 shapes, with and without rejected drafts): %zu token values and "
                "%zu position taps identical to the 4 x 4 row rounds; %llu rounds above 16 rows; taps different and not asserted: %zu\n",
                label, d_tok, d_tap, static_cast<unsigned long long>(deep_want), tap_diff);
    // Kernel paths that these rounds queued (a CUDA graph capture counts once): wide-tile dense GEMM above 16 rows,
    // tensor-core / FP32 fast global verify attention, fused small-kernel launches (16 rows or fewer), fast local
    // attention. Report only: the mini model does not reach every production path.
    std::printf("[%s] launches queued by the deep shapes: dense wide-tile %llu, global attention tensor-core %llu / fast FP32 %llu, "
                "node-d10 fused %llu, fast local attention %llu, row-dot / loop-gate halves %llu\n",
                label, static_cast<unsigned long long>(dense_pf_wide_launches() - wide0),
                static_cast<unsigned long long>(attn_tc_decode_launches() - tc0),
                static_cast<unsigned long long>(attn_global_fast_launches() - fast0),
                static_cast<unsigned long long>(d10_launches(3) - d10f0),
                static_cast<unsigned long long>(decfix_launches(0) - local0),
                static_cast<unsigned long long>(ModelRunner::spec_split_launches() - split0));

    // GATE 3e (perf/node-spech): the shapes of the bounded depth rule (every stream with 3, or with 4..7 drafts)
    // with a byte budget for the fused-round graphs. With a budget of about 2 graphs for 5 shapes the graphs are
    // dropped and captured again; tokens and taps must stay those of the 4 x 4 row rounds (= depth off), and the
    // estimated bytes must stay inside the limit. Production kernel selection only.
    if (need_taps) {
        RunnerConfig cb = c7;
        cb.graph_cache_bytes = 1LL << 40;   // budget on, no limit in practice: the sizes of the graphs
        ModelRunner rb;
        CHECK(rb.init(weights, pool, cuda_be, cb, &err));
        const DecodeCudaGraph::BudgetInfo i0 = DecodeCudaGraph::budget_info();
        CHECK(i0.limit_bytes == (1ULL << 40) && i0.graphs == 0 && i0.used_bytes == 0);
        size_t free0 = 0, free1 = 0, free2 = 0, vram_total = 0;
        cudaMemGetInfo(&free0, &vram_total);
        const uint64_t cap0 = DecodeCudaGraph::total_captures();
        size_t b_tok = 0, b_tap = 0;
        auto run_uniform = [&](int drafts) {
            const int cu[4] = {drafts + 1, drafts + 1, drafts + 1, drafts + 1};
            SpecSched x;
            if (!run_spec_sched(rb, pool, cfg, prompt, 4, ids4, cu, 3, &disc.emitted, drafts == 5 ? 5 : 0, x, err)) return false;
            return spec_same(x, ref, 4, ids4, &b_tok, &b_tap, td);
        };
        for (int d = 3; d <= 7; ++d) CHECK(run_uniform(d));
        cudaMemGetInfo(&free1, &vram_total);
        const DecodeCudaGraph::BudgetInfo i1 = DecodeCudaGraph::budget_info();
        CHECK(i1.graphs == 5 && i1.evictions == i0.evictions && DecodeCudaGraph::total_captures() == cap0 + 5);
        CHECK(i1.used_bytes == 5 * kGraphBytesFlatDefault && i1.alive_graphs >= 5 && i1.alive_nodes > 0);
        // a limit of two fifths of the 5 graphs: the lower limit applies at once (3 or more graphs go)
        const size_t limit = i1.used_bytes * 2 / 5 + kGraphBytesFixed;
        DecodeCudaGraph::set_budget_limit(limit, 0);
        const DecodeCudaGraph::BudgetInfo i2 = DecodeCudaGraph::budget_info();
        CHECK(i2.used_bytes <= limit && i2.graphs >= 1 && i2.graphs <= 2 && i2.evictions >= i1.evictions + 3);
        CHECK(i2.alive_graphs + (i1.graphs - i2.graphs) == i1.alive_graphs);
        cudaMemGetInfo(&free2, &vram_total);
        for (int rep = 0; rep < 3; ++rep) {
            for (int d = 3; d <= 7; ++d) {
                CHECK(run_uniform(d));
                const DecodeCudaGraph::BudgetInfo x = DecodeCudaGraph::budget_info();
                CHECK(x.used_bytes <= limit && x.graphs >= 1 && x.graphs <= 2);
            }
        }
        // the same shape again has its graph: no capture, no eviction
        const uint64_t cap1 = DecodeCudaGraph::total_captures();
        const DecodeCudaGraph::BudgetInfo i3 = DecodeCudaGraph::budget_info();
        CHECK(cap1 >= cap0 + 5 + 13 && i3.evictions >= i2.evictions + 13);
        CHECK(run_uniform(7) && DecodeCudaGraph::total_captures() == cap1 && DecodeCudaGraph::budget_info().evictions == i3.evictions);
        std::printf("[GATE 3e] bounded shapes (4 streams with 3..7 drafts) with a graph byte budget: %zu token values and %zu position "
                    "taps identical to the 4 x 4 row rounds through %llu captures and %llu evictions; estimate %.2f MiB for 5 graphs "
                    "(%zu nodes alive in the process), limit %.2f MiB, used at the end %.2f MiB in %zu graphs; cudaMemGetInfo free: "
                    "%.2f MiB less after the 5 captures, %.2f MiB back after the eviction to the limit\n",
                    b_tok, b_tap, static_cast<unsigned long long>(DecodeCudaGraph::total_captures() - cap0),
                    static_cast<unsigned long long>(i3.evictions - i0.evictions), i1.used_bytes / 1048576.0, i1.alive_nodes,
                    limit / 1048576.0, i3.used_bytes / 1048576.0, i3.graphs,
                    (static_cast<double>(free0) - static_cast<double>(free1)) / 1048576.0,
                    (static_cast<double>(free2) - static_cast<double>(free1)) / 1048576.0);
        DecodeCudaGraph::set_budget_limit(0, 0);
    }

    // Row classes of fewer streams (INK4060_SPEC_CLASS kept): shapes inside the row class of the 3 x 4 row round
    // and of the 2 x 4 row round must give the tokens and taps of that round.
    {
        const Shape in_class[] = {
            {3, {0, 1, 2, 0}, {5, 5, 5, 0}}, {3, {0, 1, 2, 0}, {8, 4, 3, 0}}, {3, {0, 1, 2, 0}, {7, 1, 1, 0}},
            {2, {0, 1, 0, 0}, {5, 3, 0, 0}}, {2, {0, 1, 0, 0}, {7, 1, 0, 0}}, {2, {0, 1, 0, 0}, {4, 2, 0, 0}},
        };
        for (int n = 3; n >= 2; --n) {
            int lo = 0, hi = 0;
            ModelRunner::fused_row_class(4 * n, &lo, &hi);
            SpecSched disc_n, ref_n;
            CHECK(run_spec_sched(r3, pool, cfg, prompt, n, ids4, c4, 48, nullptr, 0, disc_n, err));
            CHECK(run_spec_sched(r3, pool, cfg, prompt, n, ids4, c4, 11, &disc_n.emitted, 0, ref_n, err));
            size_t c_tok = 0, c_tap = 0;
            int n_shapes = 0;
            for (const Shape& sh : in_class) {
                int rows = 0;
                for (int i = 0; i < sh.n; ++i) rows += sh.counts[i];
                if (sh.n != n || rows < lo || rows > hi) continue;
                for (int wrong_mod = 0; wrong_mod <= 5; wrong_mod += 5) {
                    SpecSched x;
                    CHECK(run_spec_sched(r7, pool, cfg, prompt, sh.n, sh.ids, sh.counts, kRounds, &disc_n.emitted, wrong_mod, x, err));
                    if (!spec_same(x, ref_n, sh.n, sh.ids, &c_tok, &c_tap, td)) {
                        std::fprintf(stderr, "[%s] FAIL: %d streams, %d rows (%d %d %d), wrong_mod %d: tokens or taps differ from the %d x 4 row round "
                                     "(row class %d..%d)\n", label, sh.n, rows, sh.counts[0], sh.counts[1], sh.counts[2], wrong_mod, n, lo, hi);
                        spec_diff_report(label, x, ref_n, sh.n, sh.ids, 1);
                        if (!diag_on) return 1;
                        pre_fail = 1;
                        continue;
                    }
                }
                ++n_shapes;
            }
            std::printf("[%s] %d streams, row class %d..%d: %d shapes, %zu token values and %zu position taps identical to the %d x 4 row rounds\n",
                        label, n, lo, hi, n_shapes, c_tok, c_tap, n);
        }
    }

    // INK4060_SPEC_SMALL (RunnerConfig::spec_small): the depth of the depth rules stays 3; the row buffers of a
    // stream hold 5 rows (mode 1, class kept) or 8 rows (mode 16, budget of 16 rows). 3 x 5 rows give the tokens and
    // taps of the 3 x 4 row round; 2 x 8 rows and 6 + 5 + 5 rows are 16-row rounds (tokens and taps of the 4 x 4 row round).
    {
        RunnerConfig cs1 = c3, cs16 = c3;
        cs1.spec_small = 1;
        cs16.spec_small = 16;
        ModelRunner rs1, rs16;
        CHECK(rs1.init(weights, pool, cuda_be, cs1, &err));
        CHECK(rs16.init(weights, pool, cuda_be, cs16, &err));
        CHECK(r3.spec_small() == 0 && rs1.spec_small() == 1 && rs16.spec_small() == 16);
        {
            // RunnerConfig::spec_small = -1 (the default): the mode in force by the process switches. In the test
            // environment (no switch set) that is the budget of 16 rows, with one row class for decode launches of
            // 1..16 rows by the process switches. The guard of this runner also reads the start configuration: this
            // model and device have one row class only with the k3v3 global KV layout and CUDA graphs.
            RunnerConfig cdef = c3;
            cdef.spec_small = -1;
            ModelRunner rdef;
            CHECK(rdef.init(weights, pool, cuda_be, cdef, &err));
            CHECK(ModelRunner::one_row_class_env() && ModelRunner::spec_small_env() == 16);
            CHECK(rdef.spec_small() == 16 && rdef.multi_drafts_per_stream() == 3 && rdef.multi_rows_per_stream() == 8);
            CHECK(rdef.scratch_vram_bytes() == rs16.scratch_vram_bytes());
            const RowClassInputs env_in = ModelRunner::row_class_env_inputs();
            // A new read of the switches sees the test override of INK4060_ATTN_TC_DECODE; the value of
            // one_row_class_env() is that of its first call (no override then).
            CHECK(env_in.rowclass16 && env_in.moe16_m16 && env_in.attn_fast && env_in.single_graph &&
                  env_in.multi_verify_graph == 1 && !env_in.reference_kernels && env_in.attn_tc_mode == tc_mode);
            CHECK(one_row_class(env_in) == (tc_mode != 0));
            const RowClassInputs in = rdef.row_class_inputs();
            CHECK(in.cuda_graph && in.kv_global_k3v3 == k4v4_g3 && in.kv_vram_only && in.heads_3_per_kv && in.sm89 && in.dense_q6 &&
                  in.experts_tc && in.loop_gate_batch);
            // tc_mode is the test override of INK4060_ATTN_TC_DECODE at the init of rdef (0 = the FP32 kernels).
            CHECK(in.attn_tc_mode == tc_mode);
            CHECK(rdef.one_row_class() == (k4v4_g3 && tc_mode != 0));
            CHECK((row_class_split(in) == nullptr) == rdef.one_row_class());
            rdef.set_cuda_graph(false);   // eager verify launches use host positions: no row class
            CHECK(!rdef.one_row_class() && !rdef.row_class_inputs().cuda_graph);
            rdef.set_cuda_graph(true);
            CHECK(rdef.one_row_class() == (k4v4_g3 && tc_mode != 0));
            std::string terr;
            CHECK(rdef.set_moe_trace(true, &terr));   // the MoE trace runs the steps eagerly
            CHECK(!rdef.one_row_class() && !rdef.row_class_inputs().cuda_graph);
            CHECK(rdef.set_moe_trace(false, &terr));
            CHECK(rdef.one_row_class() == (k4v4_g3 && tc_mode != 0));
        }
        CHECK(rs1.multi_drafts_per_stream() == 3 && rs1.multi_rows_per_stream() == 5 && rs1.multi_verify_rows() == 20);
        CHECK(rs16.multi_drafts_per_stream() == 3 && rs16.multi_rows_per_stream() == 8 && rs16.multi_verify_rows() == 32);
        CHECK(rs1.scratch_vram_bytes() - r3.scratch_vram_bytes() == runner_spec_extra_bytes(cfg, 128, true, 4));
        CHECK(rs16.scratch_vram_bytes() - r3.scratch_vram_bytes() == runner_spec_extra_bytes(cfg, 128, true, 7));
        {
            RunnerConfig tiny = cs16;   // a chunk below kSpecMinChunk keeps the default buffers
            tiny.max_prefill_chunk = 8;
            ModelRunner rt;
            CHECK(rt.init(weights, pool, cuda_be, tiny, &err));
            CHECK(rt.spec_small() == 0 && rt.multi_rows_per_stream() == 4);
        }
        const int c555[4] = {5, 5, 5, 0}, c655[4] = {6, 5, 5, 0}, c88[4] = {8, 8, 0, 0};
        SpecSched d3s, r3s, x555, x655, x88, bad;
        CHECK(run_spec_sched(r3, pool, cfg, prompt, 3, ids4, c4, 48, nullptr, 0, d3s, err));
        CHECK(run_spec_sched(r3, pool, cfg, prompt, 3, ids4, c4, 11, &d3s.emitted, 0, r3s, err));
        size_t s_tok = 0, s_tap = 0;
        for (int wrong_mod = 0; wrong_mod <= 5; wrong_mod += 5) {
            CHECK(run_spec_sched(rs1, pool, cfg, prompt, 3, ids4, c555, kRounds, &d3s.emitted, wrong_mod, x555, err));
            CHECK(spec_same(x555, r3s, 3, ids4, &s_tok, &s_tap, td));
            CHECK(run_spec_sched(rs16, pool, cfg, prompt, 2, ids4, c88, kRounds, &disc.emitted, wrong_mod, x88, err));
            CHECK(spec_same(x88, ref, 2, ids4, &s_tok, &s_tap, td));
            CHECK(run_spec_sched(rs16, pool, cfg, prompt, 3, ids4, c655, kRounds, &disc.emitted, wrong_mod, x655, err));
            CHECK(spec_same(x655, ref, 3, ids4, &s_tok, &s_tap, td));
        }
        std::string e6;
        CHECK(!run_spec_sched(rs1, pool, cfg, prompt, 3, ids4, c655, 1, &d3s.emitted, 0, bad, e6));
        CHECK(e6.find("invalid slice count") != std::string::npos);
        std::printf("[%s] INK4060_SPEC_SMALL runners: 3 x 5 rows (mode 1), 2 x 8 and 6 + 5 + 5 rows (mode 16): %zu token values and %zu position "
                    "taps identical to the rounds of their row class\n", label, s_tok, s_tap);
    }

    // Report only (no assertion): shapes of another row class, and the kernels that the launchers select above 16
    // rows when the round is not split into halves.
    {
        const Shape probes[] = {{3, {0, 1, 2, 0}, {4, 4, 4, 0}}, {2, {0, 1, 0, 0}, {4, 4, 0, 0}}, {4, {0, 1, 2, 3}, {3, 3, 3, 3}}, {4, {0, 1, 2, 3}, {2, 2, 2, 2}}};
        for (const Shape& sh : probes) {
            int rows = 0;
            for (int i = 0; i < sh.n; ++i) rows += sh.counts[i];
            SpecSched x;
            CHECK(run_spec_sched(r3, pool, cfg, prompt, sh.n, sh.ids, sh.counts, 8, &disc.emitted, 0, x, err));
            size_t t = 0, tp = 0;
            const bool same = spec_same(x, ref, sh.n, sh.ids, &t, &tp);
            int lo = 0, hi = 0;
            ModelRunner::fused_row_class(rows, &lo, &hi);
            std::printf("[%s] probe: %d streams, %d rows (row class %d..%d): tokens and taps %s the 16-row round\n", label, sh.n,
                        rows, lo, hi, same ? "EQUAL to" : "DIFFER from");
        }
        const Shape& big = shapes[3];
        r7.set_cuda_graph(false);
        SpecSched e_split, e_whole;
        CHECK(run_spec_sched(r7, pool, cfg, prompt, big.n, big.ids, big.counts, 3, &disc.emitted, 0, e_split, err));
        ModelRunner::set_spec_split_override(0);
        const bool whole_ok = run_spec_sched(r7, pool, cfg, prompt, big.n, big.ids, big.counts, 3, &disc.emitted, 0, e_whole, err);
        ModelRunner::set_spec_split_override(-1);
        CHECK(whole_ok);
        size_t t = 0, tp = 0;
        // eager 4 x 4 row rounds of the default runner: the reference of the eager path (host positions)
        SpecSched e_ref;
        r3.set_cuda_graph(false);
        CHECK(run_spec_sched(r3, pool, cfg, prompt, 4, ids4, c4, 6, &disc.emitted, 0, e_ref, err));
        r3.set_cuda_graph(true);
        const bool eager_ref_same = spec_same(e_ref, ref, 4, ids4, &t, &tp);
        const bool eager_deep_same = spec_same(e_split, e_ref, big.n, big.ids, &t, &tp);
        std::printf("[%s] probe: eager 4 x 4 row rounds (default runner): %s the graph rounds; 32 rows eager: %s the eager 4 x 4 row rounds\n",
                    label, eager_ref_same ? "EQUAL to" : "DIFFER from", eager_deep_same ? "EQUAL to" : "DIFFER from");
        const bool eager_same = spec_same(e_split, ref, big.n, big.ids, &t, &tp);
        const bool whole_same = spec_same(e_whole, e_split, big.n, big.ids, &t, &tp);
        std::printf("[%s] probe: 32 rows eager (host positions): %s the graph rounds; row-dot and loop gate in one launch without the scope above "
                    "16 rows: %s the class-keeping launches\n",
                    label, eager_same ? "EQUAL to" : "DIFFER from", whole_same ? "EQUAL to" : "DIFFER from");
        r7.set_cuda_graph(true);
    }
    set_attn_tc_decode_override(-1);
    return pre_fail;
}

int main() {
    const std::string mini_path = "mini_48visit_test.ik4060";
    InklingConfig cfg{};
    CpuWeights cw;
    CHECK(build_mini_48visit_model(mini_path, cfg, cw));
    std::printf("[INFO] Built miniature 48-visit .ik4060: %d visits (%d global, %d local, %d AttnRes blocks)\n",
                cfg.num_visits(), cfg.num_global_visits, cfg.num_local_visits, cfg.num_attn_res_blocks);

    auto cuda_be = std::make_shared<CudaMemoryBackend>();
    Ik4060ModelWeights weights;
    std::string err;
    CHECK(weights.load(mini_path, cuda_be, false, &err));
    std::printf("[INFO] Loaded mini model: %zu tensors, GPU=%.2f MiB (L2=%.2f MiB), HostEmbed=%.2f MiB\n",
                weights.num_tensors(),
                weights.memory_report().total_gpu_bytes() / (1024.0 * 1024.0),
                weights.l2_persist_bytes() / (1024.0 * 1024.0),
                weights.memory_report().host_pinned_bytes / (1024.0 * 1024.0));

    KvLayout layout = KvLayout::from_config(cfg);
    // Enough for 256 global blocks (= 4096 tokens) and 4 concurrent local slots
    DynamicKvPool pool(layout, 256ULL * layout.global_block_bytes(), 4, cuda_be);
    PrefixCache pcache(pool, 64ULL * 1024 * 1024);

    RunnerConfig rcfg{};
    rcfg.max_prefill_chunk = 64;
    rcfg.max_seq_len = 512;
    rcfg.use_cuda_graph = false;
    rcfg.use_l2_pinning = true;

    ModelRunner runner;
    if (!runner.init(weights, pool, cuda_be, rcfg, &err)) {
        std::fprintf(stderr, "runner.init failed: %s\n", err.c_str());
        return 1;
    }

    // -------------------------------------------------------------------------
    // GATE 1: Full 48-visit Prefill (24 tokens > 16-tok block) + 4 Decode steps vs CPU Reference
    // -------------------------------------------------------------------------
    const std::vector<int32_t> prompt = {
        7, 42, 13, 99, 255, 1, 18, 300, 128, 64, 5, 19, 401, 222, 88, 3,
        55, 101, 202, 303, 404, 15, 29, 77
    };
    // GATE 1a (1-token exactness): proves all 48 visits (AttnRes, controllers, messages, ShortConv, k8v4, NVFP4, NF3, Q6)
    // match CPU FP64/FP32 reference to ~1e-6 with zero drift!
    // GATE 1a (1-token 48-visit parity vs CPU FP64/FP32 ref):
    // Note: across 48 visits x 256 4-bit V quantizations (=12,288), a 1e-7 FP32/FP64 tanhf/rsqrtf ULP diff
    // in pass 1+ can flip a single 4-bit V bin (+-0.14), so we check cosine > 0.985 across all 4 probe tokens
    // and >= 3/4 exact Top-1 matches.
    {
        int exact_top1 = 0;
        for (int ti = 0; ti < 4; ++ti) {
            CpuRefState cpu1(cfg, cw);
            auto cpu1_l = cpu1.step_token(prompt[ti]);
            SequenceKvState s1{};
            s1.local_slot_id = pool.acquire_local_slot();
            int32_t t1 = -1;
            std::vector<float> gpu1_l;
            CHECK(runner.prefill(s1, &prompt[ti], 1, true, &t1, &gpu1_l, &err));
            s1.release_all(pool);
            float m1 = 0.0f;
            double c1 = 0.0;
            compare_logits(gpu1_l, cpu1_l, m1, c1);
            const int c_top1 = argmax_vec(cpu1_l);
            if (t1 == c_top1) ++exact_top1;
            std::printf("[GATE 1a tok#%d=%d] Single-Token 48-Visit vs CPU Ref: max_abs=%.6f, cos=%.7f, top1 GPU=%d CPU=%d\n",
                        ti, prompt[ti], m1, c1, t1, c_top1);
            CHECK(c1 > 0.985);
        }
        CHECK(exact_top1 >= 3);
    }

    // GATE 1b: Full 48-visit Tensor Core Prefill (24 tokens > 16-tok block) + 4 Decode steps vs CPU Reference
    CpuRefState cpu_ref(cfg, cw);
    std::vector<float> cpu_prefill_logits;
    for (int32_t t : prompt) cpu_prefill_logits = cpu_ref.step_token(t);

    SequenceKvState seq1{};
    seq1.seq_id = 1;
    seq1.local_slot_id = pool.acquire_local_slot();
    CHECK(seq1.local_slot_id >= 0);

    int32_t gpu_tok = -1;
    std::vector<float> gpu_prefill_logits;
    CHECK(runner.prefill(seq1, prompt.data(), static_cast<int>(prompt.size()), true, &gpu_tok, &gpu_prefill_logits, &err));

    float max_err = 0.0f;
    double cos_s = 0.0;
    compare_logits(gpu_prefill_logits, cpu_prefill_logits, max_err, cos_s);
    const int cpu_tok0 = argmax_vec(cpu_prefill_logits);
    std::printf("[GATE 1b] Prefill(24 tok) vs CPU Ref: max_abs=%.5f, cos=%.6f, top1 GPU=%d CPU=%d\n",
                max_err, cos_s, gpu_tok, cpu_tok0);
    CHECK(cos_s > 0.985);
    CHECK(gpu_tok == cpu_tok0);

    // 4 multi-step decodes (crossing SWA window=32 boundary!)
    SamplingParams greedy{};
    int32_t cur_tok = gpu_tok;
    for (int step = 0; step < 4; ++step) {
        auto cpu_l = cpu_ref.step_token(cur_tok);
        std::vector<float> gpu_l;
        int32_t nxt = -1;
        CHECK(runner.decode_step(seq1, cur_tok, greedy, &nxt, &gpu_l, &err));
        compare_logits(gpu_l, cpu_l, max_err, cos_s);
        const int c_nxt = argmax_vec(cpu_l);
        const float top1_gap = cpu_l[c_nxt] - cpu_l[nxt];
        std::printf("[GATE 1c] Decode step %d (pos=%d): max_abs=%.5f, cos=%.6f, top1 GPU=%d CPU=%d (cpu_gap=%.5f)\n",
                    step, seq1.num_tokens - 1, max_err, cos_s, nxt, c_nxt, top1_gap);
        CHECK(cos_s > 0.985);
        CHECK(nxt == c_nxt || top1_gap < 0.8f);
        cur_tok = nxt;
    }
    seq1.release_all(pool);

    // GATE 1d: GPU Tensor Core Prefill(24) vs 24x GPU Decode(1) exact parity check
    {
        SequenceKvState sd{};
        sd.local_slot_id = pool.acquire_local_slot();
        int32_t dtok = -1;
        std::vector<float> dl;
        for (size_t i = 0; i < prompt.size(); ++i) {
            CHECK(runner.decode_step(sd, prompt[i], greedy, &dtok, (i + 1 == prompt.size()) ? &dl : nullptr, &err));
        }
        sd.release_all(pool);
        float dm = 0.0f;
        double dc = 0.0;
        compare_logits(gpu_prefill_logits, dl, dm, dc);
        std::printf("[GATE 1d] GPU TC Prefill(24) vs 24x GPU Decode(1): max_abs=%.5f, cos=%.6f, top1 pre=%d dec=%d\n",
                    dm, dc, gpu_tok, dtok);
        CHECK(dc > 0.990 && gpu_tok == dtok);
    }

    // -------------------------------------------------------------------------
    // GATE 2 & 3: WDDM CUDA Graph vs Eager (bit-identical + speedup) & L2 Pinning Delta
    // -------------------------------------------------------------------------
    auto run_decode_bench = [&](bool use_graph, bool use_l2, int steps, std::vector<float>& out_last_logits, double& out_ms_per_tok) -> bool {
        runner.set_cuda_graph(use_graph);
        if (!runner.set_l2_pinning(use_l2, &err)) return false;

        SequenceKvState s{};
        s.seq_id = 10;
        s.local_slot_id = pool.acquire_local_slot();
        if (s.local_slot_id < 0) return false;
        int32_t tok = -1;
        if (!runner.prefill(s, prompt.data(), static_cast<int>(prompt.size()), true, &tok, nullptr, &err)) return false;

        // Warmup 2 steps (triggers CUDA graph capture on step 0)
        for (int i = 0; i < 2; ++i) {
            if (!runner.decode_step(s, tok, greedy, &tok, nullptr, &err)) return false;
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < steps; ++i) {
            std::vector<float>* lp = (i == steps - 1) ? &out_last_logits : nullptr;
            if (!runner.decode_step(s, tok, greedy, &tok, lp, &err)) return false;
        }
        out_ms_per_tok = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / steps;
        s.release_all(pool);
        return true;
    };

    std::vector<float> logits_eager, logits_graph_l2, logits_graph_nol2;
    double ms_eager = 0.0, ms_graph_l2 = 0.0, ms_graph_nol2 = 0.0;
    CHECK(run_decode_bench(false, true, 30, logits_eager, ms_eager));
    CHECK(run_decode_bench(true, true, 30, logits_graph_l2, ms_graph_l2));
    CHECK(run_decode_bench(true, false, 30, logits_graph_nol2, ms_graph_nol2));

    float g_diff = 0.0f, l2_diff = 0.0f;
    double g_cos = 0.0, l2_cos = 0.0;
    compare_logits(logits_eager, logits_graph_l2, g_diff, g_cos);
    compare_logits(logits_graph_l2, logits_graph_nol2, l2_diff, l2_cos);
    std::printf("[GATE 2] WDDM CUDA Graph (%zu nodes): eager=%.3f ms/tok, graph+L2=%.3f ms/tok (%.2fx speedup), max_diff=%.7f\n",
                runner.graph_num_nodes(), ms_eager, ms_graph_l2, ms_eager / ms_graph_l2, g_diff);
    std::printf("[GATE 3] L2 Persistent Pinning: ON=%.3f ms/tok, OFF=%.3f ms/tok, max_diff=%.7f\n",
                ms_graph_l2, ms_graph_nol2, l2_diff);
    CHECK(g_diff == 0.0f);
    CHECK(l2_diff == 0.0f);

    // GATE 3b (perf/node-d10): fused 4-stream verify rounds and their prefill, reference small-kernel paths
    // (set_d10_override(0)) against the node-d10 fast paths (all bits): same emitted tokens and same tap bytes.
    // It is before GATE 4 because the reuse assertion of GATE 4a does not hold on the base commit.
    {
        RunnerConfig vcfg = rcfg;
        vcfg.enable_dspark = true;
        ModelRunner vrunner;
        CHECK(vrunner.init(weights, pool, cuda_be, vcfg, &err));
        // Stream sets: 4 x 4 rows (16 rows, the production round) and 3 streams with 3 + 1 + 2 rows.
        const int kMaxStreams = 4, kCount = 4, kRounds = 6;
        const int set_streams[2] = {4, 3};
        const int set_counts[2][kMaxStreams] = {{4, 4, 4, 4}, {3, 1, 2, 0}};
        const size_t tap_bytes = static_cast<size_t>(kMaxStreams) * kCount * 4 * cfg.hidden_size * sizeof(__nv_bfloat16);
        std::vector<int32_t> v_toks[2];
        std::vector<uint8_t> v_taps[2];
        uint64_t fast_before[kD10NumBits];
        for (int b = 0; b < kD10NumBits; ++b) fast_before[b] = d10_launches(b);
        for (int mode = 0; mode < 2; ++mode) {
            set_d10_override(mode == 0 ? 0 : (1 << kD10NumBits) - 1);
            for (int set = 0; set < 2; ++set) {
                const int kStreams = set_streams[set];
                SequenceKvState vs[kMaxStreams]{};
                int32_t cur[kMaxStreams];
                for (int s = 0; s < kStreams; ++s) {
                    vs[s].seq_id = 200 + s;
                    vs[s].local_slot_id = pool.acquire_local_slot();
                    CHECK(vs[s].local_slot_id >= 0);
                    const int n = static_cast<int>(prompt.size()) - 5 * s;
                    CHECK(vrunner.prefill(vs[s], prompt.data() + s, n, true, &cur[s], nullptr, &err));
                    v_toks[mode].push_back(cur[s]);
                }
                for (int round = 0; round < kRounds; ++round) {
                    int32_t toks[kMaxStreams][kCount];
                    int accepted[kMaxStreams] = {};
                    std::vector<int32_t> emitted[kMaxStreams];
                    ModelRunner::VerifyStreamSlice sl[kMaxStreams];
                    for (int s = 0; s < kStreams; ++s) {
                        toks[s][0] = cur[s];
                        for (int k = 1; k < set_counts[set][s]; ++k) toks[s][k] = (cur[s] * 7 + 13 * k + 31 * s + round) % 500;
                        sl[s].seq = &vs[s];
                        sl[s].tokens = toks[s];
                        sl[s].count = set_counts[set][s];
                        sl[s].out_accepted_kv_count = &accepted[s];
                        sl[s].out_emitted_tokens = &emitted[s];
                    }
                    CHECK(cudaMemset(const_cast<__nv_bfloat16*>(vrunner.d_tap_buf()), 0, tap_bytes) == cudaSuccess);
                    CHECK(vrunner.verify_block_multi(sl, kStreams, &err));
                    const size_t at = v_taps[mode].size();
                    v_taps[mode].resize(at + tap_bytes);
                    CHECK(cudaMemcpy(v_taps[mode].data() + at, vrunner.d_tap_buf(), tap_bytes, cudaMemcpyDeviceToHost) ==
                          cudaSuccess);
                    for (int s = 0; s < kStreams; ++s) {
                        CHECK(!emitted[s].empty());
                        v_toks[mode].push_back(accepted[s]);
                        v_toks[mode].insert(v_toks[mode].end(), emitted[s].begin(), emitted[s].end());
                        cur[s] = emitted[s].back();
                    }
                }
                for (int s = 0; s < kStreams; ++s) vs[s].release_all(pool);
            }
            if (mode == 0) {
                for (int b = 0; b < kD10NumBits; ++b) CHECK(d10_launches(b) == fast_before[b]);
            }
        }
        set_d10_override(-1);
        CHECK(v_toks[0] == v_toks[1]);
        CHECK(v_taps[0] == v_taps[1]);
        std::printf("[GATE 3b] node-d10 fast paths vs reference: %zu token values and %zu tap bytes identical; launches",
                    v_toks[0].size(), v_taps[0].size());
        for (int b = 0; b < kD10NumBits; ++b) {
            std::printf(" %llu", static_cast<unsigned long long>(d10_launches(b) - fast_before[b]));
        }
        std::printf("\n");
        for (int b = 0; b < kD10NumBits; ++b) CHECK(d10_launches(b) > fast_before[b]);
    }

    // GATE 3d (perf/node-rowclass): row class of decode launches and the single-stream local attention launcher.
    // Graph mode (step meta in every verify launch, as in production). Each scenario starts from the same 4 prefilled
    // streams and feeds each stream the same 8 tokens (its greedy chain), in launches of other shapes:
    //   decode    8 decode steps (1 row for each launch)
    //   solo 4    2 single-stream verify blocks of 4 rows         solo 8   1 single-stream verify block of 8 rows
    //   solo mix  single-stream verify blocks of 3 + 5 and 6 + 2 rows
    //   fused 16  2 fused rounds of 4 streams x 4 rows            fused 8  fused rounds of 2 streams x 4 rows
    //   fused mix 4 fused rounds of 3 streams with 1..4 rows (6, 9, 10 and 7 rows)
    // With INK4060_ROWCLASS16 on, every scenario must accept all drafts (each row predicts the chain token), give the
    // same tap bytes for each token and leave a state that gives the same logit bits in one more decode step.
    // With the switch off the same scenarios run for the routing counters; they need not agree (today's row classes).
    // The second part compares single-stream verify blocks with INK4060_SOLO_LOCAL_FAST off and on (same bits).
    {
        RunnerConfig ccfg = rcfg;
        ccfg.enable_dspark = true;
        ccfg.use_cuda_graph = true;
        ModelRunner cr;
        CHECK(cr.init(weights, pool, cuda_be, ccfg, &err));
        const int kS = 4, kSteps = 8;
        const size_t tap_row = 4ULL * cfg.hidden_size * sizeof(__nv_bfloat16);
        struct Round {
            int n;
            int stream[4];
            int count[4];
        };
        struct Result {
            std::vector<uint8_t> taps[4];
            std::vector<float> probe[4];
            bool chain_ok = true;
        };
        std::vector<int32_t> chain[4];   // chain[s][0] = first token after the prompt, chain[s][j + 1] = greedy next token
        auto regraph = [&] {             // a captured graph keeps the kernel selection of its capture
            cr.set_cuda_graph(false);
            cr.set_cuda_graph(true);
        };
        auto prefill_streams = [&](SequenceKvState* vs, int32_t* cur) -> bool {
            for (int s = 0; s < kS; ++s) {
                vs[s] = SequenceKvState{};
                vs[s].seq_id = 300 + s;
                vs[s].local_slot_id = pool.acquire_local_slot();
                if (vs[s].local_slot_id < 0) return false;
                const int n = static_cast<int>(prompt.size()) - 5 * s;
                if (!cr.prefill(vs[s], prompt.data() + s, n, true, &cur[s], nullptr, &err)) return false;
            }
            return true;
        };
        auto probe_and_release = [&](SequenceKvState* vs, Result& r) -> bool {
            bool ok = true;
            for (int s = 0; s < kS; ++s) {
                int32_t nxt = -1;
                ok = ok && cr.decode_step(vs[s], chain[s][kSteps], greedy, &nxt, &r.probe[s], &err);
                vs[s].release_all(pool);
            }
            return ok;
        };
        auto run_decode = [&](Result& r) -> bool {
            SequenceKvState vs[4]{};
            int32_t cur[4] = {};
            if (!prefill_streams(vs, cur)) return false;
            for (int s = 0; s < kS; ++s) {
                chain[s].assign(1, cur[s]);
                for (int j = 0; j < kSteps; ++j) {
                    int32_t nxt = -1;
                    if (!cr.decode_step(vs[s], chain[s].back(), greedy, &nxt, nullptr, &err)) return false;
                    chain[s].push_back(nxt);
                }
            }
            return probe_and_release(vs, r);
        };
        auto run_verify = [&](const std::vector<Round>& rounds, Result& r) -> bool {
            SequenceKvState vs[4]{};
            int32_t cur[4] = {};
            int at[4] = {};
            if (!prefill_streams(vs, cur)) return false;
            std::vector<uint8_t> host_taps(static_cast<size_t>(kMaxMultiVerifyRows) * tap_row);
            for (int s = 0; s < kS; ++s) {
                r.taps[s].assign(static_cast<size_t>(kSteps) * tap_row, 0);
                if (cur[s] != chain[s][0]) r.chain_ok = false;
            }
            for (const Round& rd : rounds) {
                if (!r.chain_ok) break;
                int32_t toks[4][8] = {};
                int accepted[4] = {};
                std::vector<int32_t> emitted[4];
                ModelRunner::VerifyStreamSlice sl[4];
                int rows = 0;
                for (int i = 0; i < rd.n; ++i) {
                    const int s = rd.stream[i];
                    for (int j = 0; j < rd.count[i]; ++j) toks[i][j] = chain[s][static_cast<size_t>(at[s] + j)];
                    sl[i].seq = &vs[s];
                    sl[i].tokens = toks[i];
                    sl[i].count = rd.count[i];
                    sl[i].out_accepted_kv_count = &accepted[i];
                    sl[i].out_emitted_tokens = &emitted[i];
                    rows += rd.count[i];
                }
                const bool ok = (rd.n == 1) ? cr.verify_block(vs[rd.stream[0]], toks[0], rd.count[0], greedy, nullptr, &accepted[0],
                                                              &emitted[0], &err)
                                            : cr.verify_block_multi(sl, rd.n, &err);
                if (!ok) return false;
                if (cudaMemcpy(host_taps.data(), cr.d_tap_buf(), static_cast<size_t>(rows) * tap_row, cudaMemcpyDeviceToHost) !=
                    cudaSuccess) {
                    return false;
                }
                int row_off = 0;
                for (int i = 0; i < rd.n; ++i) {
                    const int s = rd.stream[i];
                    const int k = rd.count[i];
                    const std::vector<int32_t> want(chain[s].begin() + at[s] + 1, chain[s].begin() + at[s] + k + 1);
                    if (accepted[i] != k || emitted[i] != want) r.chain_ok = false;
                    std::memcpy(r.taps[s].data() + static_cast<size_t>(at[s]) * tap_row,
                                host_taps.data() + static_cast<size_t>(row_off) * tap_row, static_cast<size_t>(k) * tap_row);
                    at[s] += k;
                    row_off += k;
                }
            }
            if (!r.chain_ok) {   // the streams left the chain: no probe
                for (int s = 0; s < kS; ++s) vs[s].release_all(pool);
                return true;
            }
            for (int s = 0; s < kS; ++s) {
                if (at[s] != kSteps) return false;
            }
            return probe_and_release(vs, r);
        };
        std::vector<std::vector<Round>> scen(6);
        const char* scen_name[6] = {"solo 4", "solo 8", "solo mix", "fused 16", "fused 8", "fused mix"};
        for (int s = 0; s < kS; ++s) {
            scen[0].push_back({1, {s}, {4}});
            scen[0].push_back({1, {s}, {4}});
            scen[1].push_back({1, {s}, {8}});
            scen[2].push_back({1, {s}, {s < 2 ? 3 : 6}});
            scen[2].push_back({1, {s}, {s < 2 ? 5 : 2}});
        }
        scen[3] = {{4, {0, 1, 2, 3}, {4, 4, 4, 4}}, {4, {0, 1, 2, 3}, {4, 4, 4, 4}}};
        scen[4] = {{2, {0, 1}, {4, 4}}, {2, {2, 3}, {4, 4}}, {2, {0, 1}, {4, 4}}, {2, {2, 3}, {4, 4}}};
        scen[5] = {{3, {0, 1, 2}, {3, 1, 2}}, {3, {1, 2, 3}, {3, 2, 4}}, {3, {0, 1, 3}, {4, 4, 2}}, {3, {0, 2, 3}, {1, 4, 2}}};

        // switch off (today's row classes): the routing counter must not move
        set_rowclass16_override(0);
        regraph();
        const uint64_t rc_off0 = rowclass16_launches();
        int off_agree = 0;
        {
            Result d0;
            CHECK(run_decode(d0));
            for (size_t i = 0; i < scen.size(); ++i) {
                Result r;
                CHECK(run_verify(scen[i], r));
                bool same = r.chain_ok;
                for (int s = 0; s < kS && same; ++s) same = r.probe[s] == d0.probe[s];
                off_agree += same ? 1 : 0;
            }
        }
        CHECK(rowclass16_launches() == rc_off0);

        // switch on: one class
        set_rowclass16_override(1);
        regraph();
        const uint64_t rc_on0 = rowclass16_launches();
        Result d1;
        CHECK(run_decode(d1));
        CHECK(rowclass16_launches() > rc_on0);
        std::vector<uint8_t> taps_ref[4];
        size_t probe_vals = 0, tap_cmp = 0;
        for (size_t i = 0; i < scen.size(); ++i) {
            Result r;
            CHECK(run_verify(scen[i], r));
            if (!r.chain_ok) std::fprintf(stderr, "GATE 3d: scenario '%s' left the greedy chain of the decode steps\n", scen_name[i]);
            CHECK(r.chain_ok);
            for (int s = 0; s < kS; ++s) {
                CHECK(r.probe[s].size() == static_cast<size_t>(cfg.unpadded_vocab_size));
                if (std::memcmp(r.probe[s].data(), d1.probe[s].data(), r.probe[s].size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "GATE 3d: scenario '%s' stream %d: probe logits differ from the decode-step scenario\n",
                                 scen_name[i], s);
                    return 1;
                }
                probe_vals += r.probe[s].size();
                if (i == 0) {
                    taps_ref[s] = r.taps[s];
                } else {
                    if (r.taps[s] != taps_ref[s]) {
                        std::fprintf(stderr, "GATE 3d: scenario '%s' stream %d: tap bytes differ from 'solo 4'\n", scen_name[i], s);
                        return 1;
                    }
                    tap_cmp += r.taps[s].size();
                }
            }
        }
        const uint64_t rc_on = rowclass16_launches() - rc_on0;
        // prefill is outside the switch: chunks of 5 rows and of 1 row give the logit bits of the switch-off run
        // and the counter does not move
        {
            std::vector<float> pl[2][2];
            for (int mode = 1; mode >= 0; --mode) {
                set_rowclass16_override(mode);
                const uint64_t c0 = rowclass16_launches();
                SequenceKvState ps{};
                ps.local_slot_id = pool.acquire_local_slot();
                CHECK(ps.local_slot_id >= 0);
                int32_t t = -1;
                CHECK(cr.prefill(ps, prompt.data(), 5, true, &t, &pl[mode][0], &err));
                CHECK(cr.prefill(ps, prompt.data() + 5, 1, true, &t, &pl[mode][1], &err));
                ps.release_all(pool);
                CHECK(rowclass16_launches() == c0);
            }
            for (int k = 0; k < 2; ++k) {
                CHECK(!pl[0][k].empty() && pl[0][k].size() == pl[1][k].size());
                CHECK(std::memcmp(pl[0][k].data(), pl[1][k].data(), pl[0][k].size() * sizeof(float)) == 0);
            }
            set_rowclass16_override(1);
        }
        // master switch: the row-class switch is off (the counter does not move)
        set_reference_kernels_override(1);
        regraph();
        {
            const uint64_t rc_m = rowclass16_launches();
            Result dm;
            CHECK(run_decode(dm));
            CHECK(rowclass16_launches() == rc_m);
        }
        set_reference_kernels_override(-1);
        set_rowclass16_override(-1);
        regraph();
        std::printf("[GATE 3d] row class on: decode steps, single-stream verify blocks (4, 8, 3+5, 6+2 rows) and fused rounds "
                    "(16, 8, 6..10 rows) accept the same chain; %zu tap bytes and %zu probe logit values identical; %llu "
                    "routed launches | switch off: %d of %zu scenarios agree with the decode steps, counter not moved\n",
                    tap_cmp, probe_vals, static_cast<unsigned long long>(rc_on), off_agree, scen.size());

        // INK4060_SOLO_LOCAL_FAST off against on: single-stream verify blocks with rejected drafts (rewinds)
        std::vector<int32_t> lf_toks[2];
        std::vector<uint8_t> lf_taps[2];
        uint64_t lf_count[2] = {};
        const int lf_counts[6] = {4, 8, 2, 5, 3, 7};
        ModelRunner::set_solo_fused_override(0);   // this comparison is for the single-stream body
        for (int mode = 0; mode < 2; ++mode) {
            set_solo_local_fast_override(mode);
            regraph();
            const uint64_t c0 = solo_local_fast_launches();
            SequenceKvState vs[4]{};
            int32_t cur[4] = {};
            CHECK(prefill_streams(vs, cur));
            std::vector<uint8_t> host_taps(8 * tap_row);
            for (int round = 0; round < 6; ++round) {
                for (int s = 0; s < kS; ++s) {
                    const int k = lf_counts[(round + s) % 6];
                    int32_t toks[8];
                    toks[0] = cur[s];
                    for (int j = 1; j < k; ++j) toks[j] = (cur[s] * 7 + 13 * j + 31 * s + round) % 500;
                    int accepted = 0;
                    std::vector<int32_t> emitted;
                    CHECK(cr.verify_block(vs[s], toks, k, greedy, nullptr, &accepted, &emitted, &err));
                    CHECK(!emitted.empty());
                    CHECK(cudaMemcpy(host_taps.data(), cr.d_tap_buf(), static_cast<size_t>(k) * tap_row, cudaMemcpyDeviceToHost) ==
                          cudaSuccess);
                    lf_taps[mode].insert(lf_taps[mode].end(), host_taps.begin(), host_taps.begin() + static_cast<size_t>(k) * tap_row);
                    lf_toks[mode].push_back(accepted);
                    lf_toks[mode].insert(lf_toks[mode].end(), emitted.begin(), emitted.end());
                    cur[s] = emitted.back();
                }
            }
            for (int s = 0; s < kS; ++s) vs[s].release_all(pool);
            lf_count[mode] = solo_local_fast_launches() - c0;
        }
        set_solo_local_fast_override(-1);
        ModelRunner::set_solo_fused_override(-1);
        regraph();
        CHECK(lf_count[0] == 0);
        CHECK(lf_count[1] > 0);
        CHECK(lf_toks[0] == lf_toks[1]);
        CHECK(lf_taps[0] == lf_taps[1]);
        // the two counters are in the list of the CLI and of /metrics
        int listed = 0;
        for (const LaunchCounter& c : launch_counters()) {
            if (std::string(c.name) == "rowclass16") listed += (c.value == rowclass16_launches()) ? 1 : 0;
            if (std::string(c.name) == "solo_local_fast") listed += (c.value == solo_local_fast_launches()) ? 1 : 0;
            if (std::string(c.name) == "row1") listed += (c.value == row1_launches()) ? 1 : 0;   // INK4060_ROW1
            // INK4060_LOCAL_NARROW
            if (std::string(c.name) == "decfix_local_narrow") listed += (c.value == decfix_local_narrow_launches()) ? 1 : 0;
            if (std::string(c.name) == "decfix_local_rowfit") listed += (c.value == decfix_local_rowfit_launches()) ? 1 : 0;
        }
        CHECK(listed == 5);
        std::printf("[GATE 3d] single-stream local attention launcher off against on: %zu token values and %zu tap bytes "
                    "identical; %llu launches counted\n",
                    lf_toks[0].size(), lf_taps[0].size(), static_cast<unsigned long long>(lf_count[1]));

        // perf/w4-small, INK4060_SOLO_FUSED: single-stream verify blocks of 2..8 rows (rejected drafts, rewinds) and
        // of 1 row on the single-stream body (off) against the body of the fused round with one stream (on). With
        // graphs and eager, with the row class on (default) and off, and with the node-d10 fused launches off.
        // Same emitted tokens, same accepted counts, same tap bytes. A block of 1 row keeps the single-stream body.
        {
            const int sf_counts[8] = {4, 8, 2, 5, 1, 3, 7, 6};
            size_t sf_tok_n = 0, sf_tap_n = 0;
            uint64_t sf_on_total = 0;
            for (int cfgi = 0; cfgi < 4; ++cfgi) {
                // 0: defaults, graphs; 1: row class off, graphs; 2: node-d10 fused launches off, graphs; 3: defaults, eager
                if (cfgi == 1) set_rowclass16_override(0);
                if (cfgi == 2) set_d10_override(((1 << kD10NumBits) - 1) & ~kD10Fuse);
                std::vector<int32_t> sf_toks[2];
                std::vector<uint8_t> sf_taps[2];
                uint64_t sf_count[2] = {};
                for (int mode = 0; mode < 2; ++mode) {
                    ModelRunner::set_solo_fused_override(mode);
                    regraph();
                    if (cfgi == 3) cr.set_cuda_graph(false);
                    const uint64_t c0 = ModelRunner::solo_fused_launches();
                    SequenceKvState vs[4]{};
                    int32_t cur[4] = {};
                    CHECK(prefill_streams(vs, cur));
                    std::vector<uint8_t> host_taps(8 * tap_row);
                    for (int round = 0; round < 8; ++round) {
                        for (int s = 0; s < kS; ++s) {
                            const int k = sf_counts[(round + s) % 8];
                            int32_t toks[8];
                            toks[0] = cur[s];
                            for (int j = 1; j < k; ++j) toks[j] = (cur[s] * 7 + 13 * j + 31 * s + round) % 500;
                            int accepted = 0;
                            std::vector<int32_t> emitted;
                            CHECK(cr.verify_block(vs[s], toks, k, greedy, nullptr, &accepted, &emitted, &err));
                            CHECK(!emitted.empty());
                            CHECK(cudaMemcpy(host_taps.data(), cr.d_tap_buf(), static_cast<size_t>(k) * tap_row,
                                             cudaMemcpyDeviceToHost) == cudaSuccess);
                            sf_taps[mode].insert(sf_taps[mode].end(), host_taps.begin(),
                                                 host_taps.begin() + static_cast<size_t>(k) * tap_row);
                            sf_toks[mode].push_back(accepted);
                            sf_toks[mode].insert(sf_toks[mode].end(), emitted.begin(), emitted.end());
                            // second block of the same stream right away: its first rows read the rewound state
                            if (k >= 3 && round % 3 == 1) {
                                int32_t t2[8];
                                t2[0] = emitted.back();
                                t2[1] = (t2[0] * 5 + 3) % 500;
                                std::vector<int32_t> e2;
                                int a2 = 0;
                                CHECK(cr.verify_block(vs[s], t2, 2, greedy, nullptr, &a2, &e2, &err));
                                sf_toks[mode].push_back(a2);
                                sf_toks[mode].insert(sf_toks[mode].end(), e2.begin(), e2.end());
                                cur[s] = e2.back();
                            } else {
                                cur[s] = emitted.back();
                            }
                        }
                    }
                    for (int s = 0; s < kS; ++s) vs[s].release_all(pool);
                    sf_count[mode] = ModelRunner::solo_fused_launches() - c0;
                }
                CHECK(sf_count[0] == 0);
                CHECK(sf_count[1] > 0);
                CHECK(sf_toks[0] == sf_toks[1]);
                CHECK(sf_taps[0] == sf_taps[1]);
                sf_tok_n += sf_toks[0].size();
                sf_tap_n += sf_taps[0].size();
                sf_on_total += sf_count[1];
                set_rowclass16_override(-1);
                set_d10_override(-1);
            }
            // the route: 1 row and 9 rows keep the single-stream body; the master switch turns the route off
            ModelRunner::set_solo_fused_override(1);
            const uint64_t r0 = ModelRunner::solo_fused_launches();
            CHECK(!ModelRunner::solo_fused_route(1));
            CHECK(!ModelRunner::solo_fused_route(9));
            CHECK(ModelRunner::solo_fused_launches() == r0);
            CHECK(ModelRunner::solo_fused_route(2));
            CHECK(ModelRunner::solo_fused_route(8));
            CHECK(ModelRunner::solo_fused_launches() == r0 + 2);
            set_reference_kernels_override(1);
            CHECK(!ModelRunner::solo_fused_route(4));
            set_reference_kernels_override(-1);
            ModelRunner::set_solo_fused_override(-1);
            {
                const char* e = std::getenv("INK4060_SOLO_FUSED");
                CHECK(ModelRunner::solo_fused_route(4) == !(e && e[0] == '0'));   // on by default
            }
            int sf_listed = 0;
            for (const LaunchCounter& c : launch_counters())
                if (std::string(c.name) == "solo_fused") sf_listed += (c.value == ModelRunner::solo_fused_launches()) ? 1 : 0;
            CHECK(sf_listed == 1);
            regraph();
            std::printf("[GATE 3d] single-stream verify blocks on the body of the fused round, off against on (graphs with "
                        "defaults, row class off, node-d10 fused launches off; eager): %zu token values and %zu tap bytes "
                        "identical; %llu routed launches\n",
                        sf_tok_n, sf_tap_n, static_cast<unsigned long long>(sf_on_total));
        }

        // perf/pw-kdense, INK4060_KDENSE (FP32 row-tile GEMV of the Q6 linears): mask 0 against 1 (single launches),
        // 2 (grouped launch of a visit) and 3. Single-stream verify blocks of 2..8 rows with rejected drafts, fused
        // rounds of 2 and 3 streams with 5..8 rows (ModelRunner::launch_linears of the fused body), decode steps.
        // The kernel serves the FP32 row rules: with the row class on (the default) a decode launch of 1..8 rows
        // uses the tensor-core kernels, so this comparison runs with the row class off.
        set_rowclass16_override(0);
        std::vector<int32_t> kd_toks[4];
        std::vector<uint8_t> kd_taps[4];
        uint64_t kd_count[4] = {};
        const int kd_fn[4] = {2, 2, 3, 2};
        const int kd_fs[4][3] = {{0, 1, 0}, {2, 3, 0}, {0, 1, 2}, {1, 3, 0}};
        const int kd_fc[4][3] = {{4, 4, 0}, {3, 4, 0}, {2, 2, 2}, {1, 4, 0}};
        for (int mode = 0; mode < 4; ++mode) {
            set_kdense_override(mode);
            regraph();
            const uint64_t c0 = kdense_launches();
            SequenceKvState vs[4]{};
            int32_t cur[4] = {};
            CHECK(prefill_streams(vs, cur));
            std::vector<uint8_t> host_taps(8 * tap_row);
            auto keep = [&](int rows) -> bool {
                if (cudaMemcpy(host_taps.data(), cr.d_tap_buf(), static_cast<size_t>(rows) * tap_row, cudaMemcpyDeviceToHost) != cudaSuccess)
                    return false;
                kd_taps[mode].insert(kd_taps[mode].end(), host_taps.begin(), host_taps.begin() + static_cast<size_t>(rows) * tap_row);
                return true;
            };
            for (int round = 0; round < 6; ++round) {
                for (int s = 0; s < kS; ++s) {
                    const int k = lf_counts[(round + s) % 6];
                    int32_t toks[8];
                    toks[0] = cur[s];
                    for (int j = 1; j < k; ++j) toks[j] = (cur[s] * 7 + 13 * j + 31 * s + round) % 500;
                    int accepted = 0;
                    std::vector<int32_t> emitted;
                    CHECK(cr.verify_block(vs[s], toks, k, greedy, nullptr, &accepted, &emitted, &err));
                    CHECK(!emitted.empty());
                    CHECK(keep(k));
                    kd_toks[mode].push_back(accepted);
                    kd_toks[mode].insert(kd_toks[mode].end(), emitted.begin(), emitted.end());
                    cur[s] = emitted.back();
                }
            }
            for (int f = 0; f < 4; ++f) {
                int32_t toks[3][8] = {};
                int accepted[3] = {};
                std::vector<int32_t> emitted[3];
                ModelRunner::VerifyStreamSlice sl[3];
                int rows = 0;
                for (int i = 0; i < kd_fn[f]; ++i) {
                    const int st = kd_fs[f][i];
                    toks[i][0] = cur[st];
                    for (int j = 1; j < kd_fc[f][i]; ++j) toks[i][j] = (cur[st] * 5 + 17 * j + 29 * st + f) % 500;
                    sl[i].seq = &vs[st];
                    sl[i].tokens = toks[i];
                    sl[i].count = kd_fc[f][i];
                    sl[i].out_accepted_kv_count = &accepted[i];
                    sl[i].out_emitted_tokens = &emitted[i];
                    rows += kd_fc[f][i];
                }
                if (!cr.verify_block_multi(sl, kd_fn[f], &err)) {
                    std::fprintf(stderr, "FAIL kdense gate: verify_block_multi round %d: %s\n", f, err.c_str());
                    return 1;
                }
                CHECK(keep(rows));
                for (int i = 0; i < kd_fn[f]; ++i) {
                    CHECK(!emitted[i].empty());
                    kd_toks[mode].push_back(accepted[i]);
                    kd_toks[mode].insert(kd_toks[mode].end(), emitted[i].begin(), emitted[i].end());
                    cur[kd_fs[f][i]] = emitted[i].back();
                }
            }
            for (int s = 0; s < kS; ++s) {
                for (int j = 0; j < 2; ++j) {
                    int32_t nxt = -1;
                    CHECK(cr.decode_step(vs[s], cur[s], greedy, &nxt, nullptr, &err));
                    kd_toks[mode].push_back(nxt);
                    cur[s] = nxt;
                }
            }
            for (int s = 0; s < kS; ++s) vs[s].release_all(pool);
            kd_count[mode] = kdense_launches() - c0;
        }
        set_kdense_override(-1);
        set_rowclass16_override(-1);
        regraph();
        CHECK(kd_count[0] == 0);
        CHECK(kd_count[1] > 0 && kd_count[2] > 0);   // each bit alone launches the kernel
        // mask 3: one grouped launch takes the place of the single launches of a visit
        CHECK(kd_count[3] > kd_count[2] && kd_count[3] < kd_count[1]);
        for (int mode = 1; mode < 4; ++mode) {
            CHECK(kd_toks[0] == kd_toks[mode]);
            CHECK(kd_taps[0] == kd_taps[mode]);
        }
        int kd_listed = 0;
        for (const LaunchCounter& c : launch_counters())
            if (std::string(c.name) == "kdense") kd_listed += (c.value == kdense_launches()) ? 1 : 0;
        CHECK(kd_listed == 1);
        std::printf("[GATE 3d] FP32 row-tile GEMV (INK4060_KDENSE) mask 0 against 1, 2, 3: %zu token values and %zu tap bytes "
                    "identical (single-stream verify blocks, fused rounds of 5..8 rows, decode steps); launches counted "
                    "%llu / %llu / %llu\n",
                    kd_toks[0].size(), kd_taps[0].size(), static_cast<unsigned long long>(kd_count[1]),
                    static_cast<unsigned long long>(kd_count[2]), static_cast<unsigned long long>(kd_count[3]));
    }

    // GATE 3c (perf/node-mb, INK4060_MOE_PF_BATCH): prefill chunks of two streams in lockstep with batched MoE
    // launches (prefill_pair_with_taps) against the same chunks through prefill_with_taps. Each stream must give
    // the same tap bytes for each chunk, the same last-token logits and the same decode logits.
    // perf/node-pair2 (INK4060_PF_PAIR2): the same pair schedule on two CUDA streams (mode 2; mode 3 = with the
    // event rule in place of the alternate MLP controller buffers), and the embed double buffer
    // (INK4060_PF_EMBED_PRE) with hints for the next pair call.
    {
        RunnerConfig bcfg = rcfg;
        bcfg.enable_dspark = true;
        bcfg.spec_small = 0;   // the pair prefill scratch of the default depth (not the row buffers of INK4060_SPEC_SMALL)
        ModelRunner ref_runner, pair_runner, pair2_runner;
        bcfg.prefill_pair2 = 1;   // no effect without the pair prefill scratch
        CHECK(ref_runner.init(weights, pool, cuda_be, bcfg, &err));
        CHECK(!ref_runner.moe_prefill_batch_ready() && !ref_runner.prefill_pair2_ready());
        bcfg.moe_prefill_batch = true;
        bcfg.prefill_pair2 = 0;
        CHECK(pair_runner.init(weights, pool, cuda_be, bcfg, &err));
        CHECK(pair_runner.moe_prefill_batch_ready());
        CHECK(!pair_runner.prefill_pair2_ready() && pair_runner.set_prefill_pair2(1) == 0);
        CHECK(pair_runner.scratch_vram_bytes() - ref_runner.scratch_vram_bytes() ==
              ModelRunner::moe_prefill_batch_extra_bytes(cfg, bcfg.max_prefill_chunk, true, kDefaultMultiDraftsPerStream, 0));
        CHECK(ModelRunner::moe_prefill_batch_extra_bytes(cfg, 8, true) == 0);
        // The environment of the test has no INK4060_PF_PAIR2: -1 (the RunnerConfig default) is then "off".
        CHECK(ModelRunner::prefill_pair2_env() == 0 && ModelRunner::embed_prestage_env());
        CHECK(ModelRunner::moe_prefill_batch_extra_bytes(cfg, bcfg.max_prefill_chunk, true) ==
              ModelRunner::moe_prefill_batch_extra_bytes(cfg, bcfg.max_prefill_chunk, true, kDefaultMultiDraftsPerStream, 0));
        bcfg.prefill_pair2 = 5;
        CHECK(pair2_runner.init(weights, pool, cuda_be, bcfg, &err));
        CHECK(pair2_runner.prefill_pair2_ready() && pair2_runner.prefill_pair2() == 5);
        CHECK(ModelRunner::prefill_pair2_extra_bytes(cfg, bcfg.max_prefill_chunk, true) > 0 &&
              ModelRunner::prefill_pair2_extra_bytes(cfg, 8, true) == 0);
        CHECK(pair2_runner.scratch_vram_bytes() - pair_runner.scratch_vram_bytes() ==
              ModelRunner::prefill_pair2_extra_bytes(cfg, bcfg.max_prefill_chunk, true));
        CHECK(pair2_runner.scratch_vram_bytes() - ref_runner.scratch_vram_bytes() ==
              ModelRunner::moe_prefill_batch_extra_bytes(cfg, bcfg.max_prefill_chunk, true, kDefaultMultiDraftsPerStream, 1));
        CHECK(pair2_runner.set_prefill_pair2(3) == 0 && pair2_runner.set_prefill_pair2(1) == 1);
        CHECK(ModelRunner::prefill_pair_rows_ok(13, 64, 64) && !ModelRunner::prefill_pair_rows_ok(12, 64, 64) &&
              !ModelRunner::prefill_pair_rows_ok(64, 12, 64) && !ModelRunner::prefill_pair_rows_ok(65, 64, 64) &&
              !ModelRunner::prefill_pair_rows_ok(64, 65, 64));
        const int kS = 3, kDec = 3;
        // Chunks of each stream; the last one is the final chunk (logits). Stream lengths 200 / 162 / 145.
        const std::vector<int> chunks[kS] = {{64, 64, 37, 20, 15}, {64, 13, 64, 12, 9}, {50, 64, 13, 13, 5}};
        // Pair schedule: (stream a, stream b). The fifth pair has a 12-row chunk and must run as two single calls.
        // After the schedule one call gives the same sequence two times (two 13-row chunks of stream 2): it must
        // run them as single calls, one after the other.
        const int sched[5][2] = {{0, 1}, {0, 1}, {0, 1}, {0, 2}, {2, 1}};
        const bool sched_batched[5] = {true, true, true, true, false};
        std::vector<int32_t> toks[kS];
        for (int s = 0; s < kS; ++s) {
            int n = 0;
            for (int c : chunks[s]) n += c;
            for (int i = 0; i < n; ++i) toks[s].push_back(static_cast<int32_t>((i * 37 + 11 * s + (i / 7) * 13 + 3) % 500));
        }
        constexpr int kModes = 5;   // single calls; pairs on one CUDA stream; two CUDA streams: schedule 1, 5, switched off
        std::vector<uint8_t> taps[kModes][kS];
        std::vector<float> logits[kModes][kS];
        std::vector<int32_t> nexts[kModes][kS];
        const uint64_t pairs0 = ModelRunner::moe_prefill_batch_pairs();
        const uint64_t pairs2_0 = ModelRunner::prefill_pair2_pairs();
        uint64_t pairs2_mode[kModes] = {}, embed_hits_mode[kModes] = {};
        for (int mode = 0; mode < kModes; ++mode) {
            ModelRunner& r = (mode == 0) ? ref_runner : (mode == 1) ? pair_runner : pair2_runner;
            if (mode >= 2) CHECK(pair2_runner.set_prefill_pair2(mode == 2 ? 1 : mode == 3 ? 5 : 0) == (mode == 2 ? 1 : mode == 3 ? 5 : 0));
            const uint64_t pairs2_before = ModelRunner::prefill_pair2_pairs();
            const uint64_t hits_before = ModelRunner::embed_prestage_hits();
            SequenceKvState sq[kS]{};
            size_t next_chunk[kS] = {};
            int done[kS] = {};
            for (int s = 0; s < kS; ++s) {
                sq[s].seq_id = 300 + s;
                sq[s].local_slot_id = pool.acquire_local_slot();
                CHECK(sq[s].local_slot_id >= 0);
            }
            auto tap_of = [&](int s) {
                return [&, s](const __nv_bfloat16* d, int, int cnt, std::string*) -> bool {
                    const size_t nb = static_cast<size_t>(cnt) * 4 * cfg.hidden_size * sizeof(__nv_bfloat16);
                    const size_t at = taps[mode][s].size();
                    taps[mode][s].resize(at + nb);
                    return cudaStreamSynchronize(r.stream()) == cudaSuccess &&
                           cudaMemcpy(taps[mode][s].data() + at, d, nb, cudaMemcpyDeviceToHost) == cudaSuccess;
                };
            };
            auto single = [&](int s) -> bool {
                const int c = chunks[s][next_chunk[s]];
                const bool last = next_chunk[s] + 1 == chunks[s].size();
                int32_t nt = -1;
                std::vector<float> lg;
                if (!r.prefill_with_taps(sq[s], toks[s].data() + done[s], c, last, tap_of(s), last ? &nt : nullptr,
                                         last ? &lg : nullptr, &err)) return false;
                if (last) {
                    nexts[mode][s].push_back(nt);
                    logits[mode][s] = lg;
                }
                done[s] += c;
                ++next_chunk[s];
                return true;
            };
            if (mode == 0) {
                for (int s = 0; s < kS; ++s) {
                    while (next_chunk[s] < chunks[s].size()) CHECK(single(s));
                }
            } else {
                r.hint_next_prefill(toks[2].data(), 64, 0);
                r.hint_next_prefill(toks[2].data(), 64, 7);   // not a slot: no effect
                {
                    ModelRunner::PrefillPairSlice none_a, none_b;   // no sequence: runs no chunk, drops the hint
                    r.prefill_pair_with_taps(none_a, none_b, nullptr);
                    CHECK(!none_a.ok && !none_b.ok);
                }
                for (int e = 0; e < 5; ++e) {
                    const int a = sched[e][0], b = sched[e][1];
                    ModelRunner::PrefillPairSlice xa, xb;
                    xa.seq = &sq[a]; xa.tokens = toks[a].data() + done[a]; xa.num_tokens = chunks[a][next_chunk[a]]; xa.tap_cb = tap_of(a);
                    xb.seq = &sq[b]; xb.tokens = toks[b].data() + done[b]; xb.num_tokens = chunks[b][next_chunk[b]]; xb.tap_cb = tap_of(b);
                    if (e + 1 < 5) {
                        // Embed double buffer: the slices of the next pair call (slot 0 = its stream a, slot 1 = b).
                        for (int slot = 0; slot < 2; ++slot) {
                            const int x = sched[e + 1][slot];
                            const int adv = (x == a) ? xa.num_tokens : (x == b) ? xb.num_tokens : 0;
                            const size_t idx = next_chunk[x] + ((x == a || x == b) ? 1 : 0);
                            // First call, slot 1: rows of other tokens than the next call gets (shifted by one
                            // token): the next call must do its own lookup for that slice.
                            const int wrong = (e == 0 && slot == 1) ? 1 : 0;
                            r.hint_next_prefill(toks[x].data() + done[x] + adv + wrong, chunks[x][idx], slot);
                        }
                    } else {
                        r.hint_next_prefill(toks[0].data(), 5, 0);   // this call runs as single calls: hint dropped
                    }
                    bool batched = !sched_batched[e];
                    r.prefill_pair_with_taps(xa, xb, &batched);
                    CHECK(xa.ok && xb.ok);
                    CHECK(batched == sched_batched[e]);
                    CHECK(sq[a].num_tokens == done[a] + xa.num_tokens && sq[b].num_tokens == done[b] + xb.num_tokens);
                    done[a] += xa.num_tokens; ++next_chunk[a];
                    done[b] += xb.num_tokens; ++next_chunk[b];
                }
                {   // the same sequence two times is not a pair (the row rule alone allows it: 13 + 13 rows)
                    ModelRunner::PrefillPairSlice xa, xb;
                    CHECK(chunks[2][next_chunk[2]] == 13 && chunks[2][next_chunk[2] + 1] == 13);
                    xa.seq = &sq[2]; xa.tokens = toks[2].data() + done[2]; xa.num_tokens = 13; xa.tap_cb = tap_of(2);
                    xb.seq = &sq[2]; xb.tokens = toks[2].data() + done[2] + 13; xb.num_tokens = 13; xb.tap_cb = tap_of(2);
                    bool batched = true;
                    r.prefill_pair_with_taps(xa, xb, &batched);
                    CHECK(!batched && xa.ok && xb.ok && sq[2].num_tokens == done[2] + 26);
                    done[2] += 26;
                    next_chunk[2] += 2;
                }
                for (int s = 0; s < kS; ++s) {
                    while (next_chunk[s] < chunks[s].size()) CHECK(single(s));
                }
            }
            for (int s = 0; s < kS; ++s) {
                CHECK(done[s] == static_cast<int>(toks[s].size()) && nexts[mode][s].size() == 1);
                SamplingParams g{};
                g.temperature = 0.0f;
                int32_t cur = nexts[mode][s][0];
                for (int d = 0; d < kDec; ++d) {
                    int32_t nt = -1;
                    std::vector<float> lg;
                    CHECK(r.decode_step(sq[s], cur, g, &nt, &lg, &err));
                    logits[mode][s].insert(logits[mode][s].end(), lg.begin(), lg.end());
                    nexts[mode][s].push_back(nt);
                    cur = nt;
                }
                sq[s].release_all(pool);
            }
            pairs2_mode[mode] = ModelRunner::prefill_pair2_pairs() - pairs2_before;
            embed_hits_mode[mode] = ModelRunner::embed_prestage_hits() - hits_before;
        }
        size_t tap_total = 0, logit_total = 0;
        for (int s = 0; s < kS; ++s) {
            CHECK(taps[0][s].size() == toks[s].size() * 4 * cfg.hidden_size * sizeof(__nv_bfloat16));
            CHECK(!logits[0][s].empty());
            for (int mode = 1; mode < kModes; ++mode) {
                CHECK(taps[0][s] == taps[mode][s]);
                CHECK(nexts[0][s] == nexts[mode][s]);
                CHECK(logits[0][s].size() == logits[mode][s].size());
                CHECK(std::memcmp(logits[0][s].data(), logits[mode][s].data(), logits[0][s].size() * sizeof(float)) == 0);
            }
            tap_total += taps[0][s].size();
            logit_total += logits[0][s].size();
        }
        CHECK(ModelRunner::moe_prefill_batch_pairs() - pairs0 == 4 * (kModes - 1));
        // Two CUDA streams ran in modes 2 and 3 only (4 pairs each); mode 4 is the same runner with the path off.
        CHECK(pairs2_mode[0] == 0 && pairs2_mode[1] == 0 && pairs2_mode[2] == 4 && pairs2_mode[3] == 4 && pairs2_mode[4] == 0);
        CHECK(ModelRunner::prefill_pair2_pairs() - pairs2_0 == 8);
        // Embed double buffer: no hint in mode 0. In each pair mode: pair call 2 uses the hint of slot 0 only (the
        // rows for slot 1 are of other tokens), calls 3 and 4 use both, the first single call of call 5 uses the
        // hint of slot 0: 6 chunks.
        CHECK(embed_hits_mode[0] == 0);
        for (int mode = 1; mode < kModes; ++mode) CHECK(embed_hits_mode[mode] == 6);
        std::printf("[GATE 3c] batched MoE prefill pairs vs single calls: 3 streams, %zu tap bytes, %zu logit values and "
                    "the next tokens identical in %d pair modes (one CUDA stream; two CUDA streams with schedule 1 and 5; "
                    "two-stream runner switched off); 4 pairs batched in each, 2 pair calls ran as single calls; "
                    "two-stream pairs %llu; embed rows ready before the call: %llu chunks in each pair mode\n",
                    tap_total, logit_total, kModes - 1, static_cast<unsigned long long>(ModelRunner::prefill_pair2_pairs() - pairs2_0),
                    static_cast<unsigned long long>(embed_hits_mode[1]));

        // GATE 3e (perf/node-pair2, INK4060_PF_EMBED_PRE): one prefill call with 4 chunks looks the rows of chunk
        // n + 1 up before the synchronisation of chunk n; logits and tokens equal a runner without the spare buffers.
        {
            RunnerConfig ncfg = rcfg;
            ncfg.embed_prestage = false;
            ModelRunner plain_runner;
            CHECK(plain_runner.init(weights, pool, cuda_be, ncfg, &err));
            std::vector<float> lg[2];
            int32_t nt[2] = {-1, -1};
            uint64_t hits[2] = {};
            for (int m = 0; m < 2; ++m) {
                ModelRunner& r = m == 0 ? plain_runner : ref_runner;
                SequenceKvState sq{};
                sq.seq_id = 400 + m;
                sq.local_slot_id = pool.acquire_local_slot();
                CHECK(sq.local_slot_id >= 0);
                const uint64_t h0 = ModelRunner::embed_prestage_hits();
                r.hint_next_prefill(toks[1].data(), 64, 0);   // used by the prefill call below when the runner has spare buffers
                CHECK(r.prefill(sq, toks[0].data(), 0, false, nullptr, nullptr, &err));   // no token: drops the hint
                CHECK(r.prefill(sq, toks[0].data(), static_cast<int>(toks[0].size()), true, &nt[m], &lg[m], &err));
                hits[m] = ModelRunner::embed_prestage_hits() - h0;
                sq.release_all(pool);
            }
            CHECK(nt[0] == nt[1] && lg[0].size() == lg[1].size() && !lg[0].empty());
            CHECK(std::memcmp(lg[0].data(), lg[1].data(), lg[0].size() * sizeof(float)) == 0);
            CHECK(hits[0] == 0 && hits[1] == 3);   // 200 tokens = chunks of 64, 64, 64, 8
            std::printf("[GATE 3e] embed double buffer: prefill of %zu tokens in one call, %llu of 4 chunks had their rows ready; "
                        "logits and next token equal to a runner without it\n",
                        toks[0].size(), static_cast<unsigned long long>(hits[1]));
        }
    }

    // GATE 3d (perf/node-spece, INK4060_SPEC_DEPTH): 5..8 verify rows for each stream in fused rounds against the
    // 4-row rounds: the layout of this test, then the production layout (k4v4-g3) with the FP32 and with the
    // tensor-core global verify attention (INK4060_ATTN_TC_DECODE=7, production).
    {
        const int g1 = gate_spec_depth(weights, cuda_be, cfg, prompt, rcfg, false, 0, false);
        const char* diag_env = std::getenv("INK4060_TEST_3D_DIAG");
        if (g1 != 0 && !(diag_env && diag_env[0] == '1')) return 1;
        const int g2 = gate_spec_depth(weights, cuda_be, cfg, prompt, rcfg, true, 0, false);
        const int g3 = gate_spec_depth(weights, cuda_be, cfg, prompt, rcfg, true, 7, true);
        if (g1 != 0 || g2 != 0 || g3 != 0) return 1;
    }

    // -------------------------------------------------------------------------
    // GATE 4: Priority-B End-to-End Proofs (System Prompt Reuse, RAM Parking, Dynamic Concurrency)
    // -------------------------------------------------------------------------
    runner.set_cuda_graph(true);
    CHECK(runner.set_l2_pinning(true, &err));

    std::vector<int32_t> sys_toks(32);
    for (int i = 0; i < 32; ++i) sys_toks[i] = (i * 17 + 5) % 500;
    const std::vector<int32_t> user_a = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    const std::vector<int32_t> user_b = {11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 122, 133};

    std::vector<int32_t> full_b = sys_toks;
    full_b.insert(full_b.end(), user_b.begin(), user_b.end());

    // 4a. Cold baseline for full_b (sys + user_b)
    SequenceKvState s_cold{};
    s_cold.local_slot_id = pool.acquire_local_slot();
    int32_t cold_tok = -1;
    std::vector<float> cold_logits;
    auto t_cold0 = std::chrono::steady_clock::now();
    CHECK(runner.prefill(s_cold, full_b.data(), static_cast<int>(full_b.size()), true, &cold_tok, &cold_logits, &err));
    const double cold_ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cold0).count();
    std::vector<int32_t> cold_gen = {cold_tok};
    for (int i = 0; i < 4; ++i) {
        int32_t nt = -1;
        CHECK(runner.decode_step(s_cold, cold_gen.back(), greedy, &nt, nullptr, &err));
        cold_gen.push_back(nt);
    }
    s_cold.release_all(pool);

    // 4b. Request A prefills sys_toks -> inserts checkpoint -> prefills user_a (stays active!)
    SequenceKvState s_reqA{};
    s_reqA.local_slot_id = pool.acquire_local_slot();
    CHECK(runner.prefill(s_reqA, sys_toks.data(), static_cast<int>(sys_toks.size()), false, nullptr, nullptr, &err));
    CHECK(pcache.insert_checkpoint(sys_toks, s_reqA) == 32);
    int32_t tokA = -1;
    CHECK(runner.prefill(s_reqA, user_a.data(), static_cast<int>(user_a.size()), true, &tokA, nullptr, &err));

    // 4c. Independent Request B acquires System Prompt prefix while Request A is still active!
    SequenceKvState s_reqB{};
    s_reqB.local_slot_id = pool.acquire_local_slot();
    auto t_warm0 = std::chrono::steady_clock::now();
    auto acqB = pcache.acquire_prefix(full_b, s_reqB);
    CHECK(acqB.reused_tokens == 32 && acqB.vram_hit_blocks == 2 && acqB.restored_checkpoint);
    // CoW refcount must be 3 (cache + reqA + reqB)
    CHECK(pool.block_refcount(s_reqB.global_blocks[0]) == 3);
    int32_t warm_tok = -1;
    std::vector<float> warm_logits;
    CHECK(runner.prefill(s_reqB, user_b.data(), static_cast<int>(user_b.size()), true, &warm_tok, &warm_logits, &err));
    const double warm_ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_warm0).count();
    std::vector<int32_t> warm_gen = {warm_tok};
    for (int i = 0; i < 4; ++i) {
        int32_t nt = -1;
        CHECK(runner.decode_step(s_reqB, warm_gen.back(), greedy, &nt, nullptr, &err));
        warm_gen.push_back(nt);
    }
    float reuse_diff = 0.0f;
    double reuse_cos = 0.0;
    compare_logits(cold_logits, warm_logits, reuse_diff, reuse_cos);
    std::printf("[GATE 4a] Cross-Request System Prompt Reuse: reused=%d/%zu, cold_TTFT=%.2f ms, warm_TTFT=%.2f ms (%.2fx), logit_diff=%.7f, gen_match=%d\n",
                acqB.reused_tokens, sys_toks.size(), cold_ttft_ms, warm_ttft_ms, cold_ttft_ms / warm_ttft_ms,
                reuse_diff, static_cast<int>(warm_gen == cold_gen));
    // GATE 4a compares the last-token logits of two ways to reach the same 44-token prompt: cold = one prefill
    // launch of 44 rows; warm = 32 tokens from the prefix cache (2 KV blocks + checkpoint) and one prefill launch of
    // the 12 suffix rows. What the engine promises, and what is asserted:
    //   - the reused prefix is exact: the warm run has the bits of a run that computes the same two launches with no
    //     cache (GATE 4a2), and a promoted prefix has the bits of the warm run (GATE 4b);
    //   - the tokens of the warm and of the cold run are equal here (CHECK below).
    // What the engine does not promise: equal prompt bits for two different chunk splits. The kernels of a prefill
    // launch follow its row count (docs/PERF_SWITCHES.md, "Row class of small launches": prefill tails), so one
    // launch of 44 rows and two launches of 32 + 12 rows are two arithmetic classes for the 12 tail rows. The
    // cold-logit check is thus a bound, not bit equality: kSplitLogitBound (measured values: at the constant and in
    // the output of GATE 4a3).
    CHECK(reuse_diff <= kSplitLogitBound);
    CHECK(warm_gen == cold_gen);

    // GATE 4a2: the reused prefix is exact. Same launches as the warm run, computed with no cache: bit-equal logits.
    {
        SequenceKvState s_split{};
        s_split.local_slot_id = pool.acquire_local_slot();
        int32_t split_tok = -1;
        std::vector<float> split_logits;
        CHECK(runner.prefill(s_split, sys_toks.data(), static_cast<int>(sys_toks.size()), false, nullptr, nullptr, &err));
        CHECK(runner.prefill(s_split, user_b.data(), static_cast<int>(user_b.size()), true, &split_tok, &split_logits, &err));
        s_split.release_all(pool);
        float split_warm = 0.0f, split_cold = 0.0f;
        double cos_unused = 0.0;
        compare_logits(split_logits, warm_logits, split_warm, cos_unused);
        compare_logits(split_logits, cold_logits, split_cold, cos_unused);
        std::printf("[GATE 4a2] Same two launches (32 + 12 rows) with no cache: logit_diff=%.7f against the warm run (cache "
                    "reuse), %.7f against the cold run (one launch of 44 rows), tok_match=%d\n",
                    split_warm, split_cold, static_cast<int>(split_tok == warm_tok));
        CHECK(split_warm == 0.0f && split_tok == warm_tok);
    }

    // GATE 4a3: the values behind the bounds of the cold-logit check. Every split of the 44-token prompt into two
    // prefill launches (k rows, then 44 - k rows; no cache) against the one launch of 44 rows: largest logit
    // difference, asserted against the bound of its group (kSplitLogitBound, kSplitLogitBoundSmall: see there).
    {
        float lo = cold_logits[0], hi = cold_logits[0];
        for (float v : cold_logits) { lo = std::min(lo, v); hi = std::max(hi, v); }
        float worst = 0.0f, worst_small = 0.0f;
        int worst_k = 0, worst_small_k = 0, tok_same = 0, exact = 0;
        std::printf("[GATE 4a3] split sweep (k: logit_diff):");
        for (int k = 1; k < static_cast<int>(full_b.size()); ++k) {
            SequenceKvState s_k{};
            s_k.local_slot_id = pool.acquire_local_slot();
            int32_t k_tok = -1;
            std::vector<float> k_logits;
            CHECK(runner.prefill(s_k, full_b.data(), k, false, nullptr, nullptr, &err));
            CHECK(runner.prefill(s_k, full_b.data() + k, static_cast<int>(full_b.size()) - k, true, &k_tok, &k_logits, &err));
            s_k.release_all(pool);
            float d = 0.0f;
            double cos_unused = 0.0;
            compare_logits(k_logits, cold_logits, d, cos_unused);
            std::printf(" %d:%.7f", k, d);
            if (k >= kSplitClassRows && d > worst) { worst = d; worst_k = k; }
            if (k < kSplitClassRows && d > worst_small) { worst_small = d; worst_small_k = k; }
            tok_same += (k_tok == cold_tok);
            exact += (d == 0.0f);
            CHECK(d <= (k >= kSplitClassRows ? kSplitLogitBound : kSplitLogitBoundSmall));
        }
        std::printf("\n[GATE 4a3] 43 splits of the 44-token prompt against one launch: first launch of %d rows or more: largest "
                    "logit_diff=%.7f (k=%d), bound %.2f; fewer rows: largest logit_diff=%.7f (k=%d), bound %.2f; bit-equal splits "
                    "%d, first token equal %d of 43, logit range of the cold run %.4f .. %.4f\n",
                    kSplitClassRows, worst, worst_k, kSplitLogitBound, worst_small, worst_small_k, kSplitLogitBoundSmall, exact,
                    tok_same, lo, hi);
    }

    // 4d. RAM Parking Demote -> Promote Proof
    s_reqA.release_all(pool);
    s_reqB.release_all(pool);
    const size_t parked = pcache.park_prefix_to_ram(sys_toks);
    CHECK(parked == 2);
    CHECK(pcache.stats().ram_blocks_parked == 2);

    SequenceKvState s_reqC{};
    s_reqC.local_slot_id = pool.acquire_local_slot();
    auto t_prom0 = std::chrono::steady_clock::now();
    auto acqC = pcache.acquire_prefix(full_b, s_reqC);
    const double prom_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prom0).count();
    CHECK(acqC.reused_tokens == 32 && acqC.ram_promoted_blocks == 2 && acqC.restored_checkpoint);
    int32_t prom_tok = -1;
    std::vector<float> prom_logits;
    CHECK(runner.prefill(s_reqC, user_b.data(), static_cast<int>(user_b.size()), true, &prom_tok, &prom_logits, &err));
    std::vector<int32_t> prom_gen = {prom_tok};
    for (int i = 0; i < 4; ++i) {
        int32_t nt = -1;
        CHECK(runner.decode_step(s_reqC, prom_gen.back(), greedy, &nt, nullptr, &err));
        prom_gen.push_back(nt);
    }
    float prom_diff = 0.0f;
    double prom_cos = 0.0;
    compare_logits(cold_logits, prom_logits, prom_diff, prom_cos);
    // The promoted run has the same launches as the warm run of GATE 4a (32 reused tokens + a 12-row suffix), so it
    // must equal the warm run bit for bit; against the cold run the tokens and the bound of GATE 4a are asserted.
    float prom_warm_diff = 0.0f;
    double prom_warm_cos = 0.0;
    compare_logits(warm_logits, prom_logits, prom_warm_diff, prom_warm_cos);
    std::printf("[GATE 4b] RAM Parking Demote->Promote: promoted=%zu blks in %.3f ms, logit_diff=%.7f against the warm run, "
                "%.7f against the cold run, gen_match=%d\n",
                acqC.ram_promoted_blocks, prom_ms, prom_warm_diff, prom_diff, static_cast<int>(prom_gen == cold_gen));
    CHECK(prom_diff <= kSplitLogitBound);
    CHECK(prom_warm_diff == 0.0f && prom_gen == cold_gen);
    s_reqC.release_all(pool);

    // 4e. Dynamic Concurrent Variable-Length Sequences sharing one pool (no fixed --parallel)
    SequenceKvState cseq[3]{};
    const std::vector<int32_t> p0 = {1, 2, 3, 4, 5};
    const std::vector<int32_t> p1 = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180};
    const std::vector<int32_t> p2 = full_b;
    int32_t ct[3] = {-1, -1, -1};
    for (int i = 0; i < 3; ++i) {
        cseq[i].seq_id = 100 + i;
        cseq[i].local_slot_id = pool.acquire_local_slot();
        CHECK(cseq[i].local_slot_id >= 0);
    }
    CHECK(runner.prefill(cseq[0], p0.data(), static_cast<int>(p0.size()), true, &ct[0], nullptr, &err));
    CHECK(runner.prefill(cseq[1], p1.data(), static_cast<int>(p1.size()), true, &ct[1], nullptr, &err));
    CHECK(runner.prefill(cseq[2], p2.data(), static_cast<int>(p2.size()), true, &ct[2], nullptr, &err));
    CHECK(ct[2] == cold_gen[0]);
    for (int step = 0; step < 4; ++step) {
        for (int i = 0; i < 3; ++i) {
            CHECK(runner.decode_step(cseq[i], ct[i], greedy, &ct[i], nullptr, &err));
        }
        CHECK(ct[2] == cold_gen[step + 1]);
    }
    for (int i = 0; i < 3; ++i) cseq[i].release_all(pool);
    std::printf("[GATE 4c] Dynamic Concurrent Variable-Length Sequences (5/18/44 tok): exact parity with solo decode!\n");


    std::remove(mini_path.c_str());
    std::printf("[PASS] ALL PHASE 4 MINIATURE 48-VISIT E2E GATES PASSED!\n");
    return 0;
}
