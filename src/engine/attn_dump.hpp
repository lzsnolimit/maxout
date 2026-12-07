#pragma once
// Diagnostic dump of the inputs and the output of one global k3v3 verify attention launch
// (launch_attn_k8v4_global_verify_split), for a replay of the launch outside the model
// (tests/test_attn_global_fast.cu --tc-replay). CLI: --dump-attn <prefix> with --multi-ctx and --round-profile.
// Off by default; the engine never calls it unless the CLI arms it. Header only.
// File: AttnDumpHeader, then q [rows][heads * 128], q_scale [heads * 128], rel [rows][heads][rel_extent] (when
// has_rel), sink [rows][heads], gate [rows][heads * 128], out [rows][heads * 128] (all BF16), then the KV tokens
// of one global visit for the blocks 0 .. blocks - 1 of the stream in logical order (16 tokens per block).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace ink4060 {

struct AttnDumpHeader {
    uint32_t magic = 0x31444134u;   // "4AD1"
    uint32_t version = 1;
    int32_t heads = 0, kv_heads = 0, rel_extent = 0, kv_code = 0;
    int32_t pos0 = 0, rows = 0;
    int32_t global_visit_idx = 0, num_global_visits = 0, stream = 0, has_rel = 0;
    float qk_clip = 0.0f, floor_pos = 0.0f, alpha = 0.0f;
    uint32_t tok_bytes = 0;         // bytes per token (all KV heads)
    uint32_t blocks = 0;            // (pos0 + rows + 15) / 16
    uint32_t reserved[3] = {0, 0, 0};
};

struct AttnDumpData {
    AttnDumpHeader h;
    std::vector<uint16_t> q, q_scale, rel, sink, gate, out;
    std::vector<uint8_t> kv;        // [blocks][16][tok_bytes]
};

// Device to host copy of one launch. h.pos0, h.rows and the shape fields must be set; the stream of the launch
// must be idle (synchronized). block_table is the device block table of the stream. Returns false on a CUDA error.
inline bool attn_dump_gather(AttnDumpData& d, const AttnDumpHeader& h, const __nv_bfloat16* q_raw,
                             const __nv_bfloat16* q_scale, const __nv_bfloat16* rel_tab, const __nv_bfloat16* sink,
                             const __nv_bfloat16* gate, const __nv_bfloat16* out, const uint8_t* slab,
                             const int32_t* block_table) {
    d.h = h;
    d.h.has_rel = rel_tab ? 1 : 0;
    d.h.blocks = static_cast<uint32_t>((h.pos0 + h.rows + 15) / 16);
    const size_t rq = static_cast<size_t>(h.rows) * h.heads * 128;
    d.q.resize(rq);
    d.q_scale.resize(static_cast<size_t>(h.heads) * 128);
    d.rel.resize(rel_tab ? static_cast<size_t>(h.rows) * h.heads * h.rel_extent : 0);
    d.sink.resize(static_cast<size_t>(h.rows) * h.heads);
    d.gate.resize(rq);
    d.out.resize(rq);
    bool ok = cudaMemcpy(d.q.data(), q_raw, rq * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
    ok = ok && cudaMemcpy(d.q_scale.data(), q_scale, d.q_scale.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
    if (rel_tab) ok = ok && cudaMemcpy(d.rel.data(), rel_tab, d.rel.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
    ok = ok && cudaMemcpy(d.sink.data(), sink, d.sink.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
    ok = ok && cudaMemcpy(d.gate.data(), gate, rq * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
    ok = ok && cudaMemcpy(d.out.data(), out, rq * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
    std::vector<int32_t> bt(d.h.blocks);
    ok = ok && cudaMemcpy(bt.data(), block_table, bt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
    const size_t blk = 16ULL * h.tok_bytes;
    d.kv.resize(blk * d.h.blocks);
    for (uint32_t b = 0; ok && b < d.h.blocks; ++b) {
        const uint8_t* src = slab + (static_cast<size_t>(bt[b]) * h.num_global_visits + h.global_visit_idx) * blk;
        ok = cudaMemcpy(d.kv.data() + blk * b, src, blk, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    return ok;
}

inline bool attn_dump_save(const std::string& path, const AttnDumpData& d) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(&d.h, sizeof(d.h), 1, f) == 1;
    auto put = [&](const void* p, size_t n) { ok = ok && (n == 0 || std::fwrite(p, 1, n, f) == n); };
    put(d.q.data(), d.q.size() * 2);
    put(d.q_scale.data(), d.q_scale.size() * 2);
    put(d.rel.data(), d.rel.size() * 2);
    put(d.sink.data(), d.sink.size() * 2);
    put(d.gate.data(), d.gate.size() * 2);
    put(d.out.data(), d.out.size() * 2);
    put(d.kv.data(), d.kv.size());
    return std::fclose(f) == 0 && ok;
}

inline bool attn_dump_load(const std::string& path, AttnDumpData& d) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    bool ok = std::fread(&d.h, sizeof(d.h), 1, f) == 1 && d.h.magic == AttnDumpHeader().magic && d.h.version == 1 &&
              d.h.rows > 0 && d.h.rows <= 16 && d.h.heads > 0 && d.h.heads <= 1024 && d.h.rel_extent >= 0 &&
              d.h.rel_extent <= (1 << 20) && d.h.pos0 >= 0 && d.h.tok_bytes > 0 && d.h.tok_bytes <= (1u << 20) &&
              d.h.blocks == static_cast<uint32_t>((d.h.pos0 + d.h.rows + 15) / 16);
    if (ok) {
        const size_t rq = static_cast<size_t>(d.h.rows) * d.h.heads * 128;
        d.q.resize(rq);
        d.q_scale.resize(static_cast<size_t>(d.h.heads) * 128);
        d.rel.resize(d.h.has_rel ? static_cast<size_t>(d.h.rows) * d.h.heads * d.h.rel_extent : 0);
        d.sink.resize(static_cast<size_t>(d.h.rows) * d.h.heads);
        d.gate.resize(rq);
        d.out.resize(rq);
        d.kv.resize(16ULL * d.h.tok_bytes * d.h.blocks);
        auto get = [&](void* p, size_t n) { ok = ok && (n == 0 || std::fread(p, 1, n, f) == n); };
        get(d.q.data(), d.q.size() * 2);
        get(d.q_scale.data(), d.q_scale.size() * 2);
        get(d.rel.data(), d.rel.size() * 2);
        get(d.sink.data(), d.sink.size() * 2);
        get(d.gate.data(), d.gate.size() * 2);
        get(d.out.data(), d.out.size() * 2);
        get(d.kv.data(), d.kv.size());
    }
    std::fclose(f);
    return ok;
}

}  // namespace ink4060
