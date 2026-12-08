#include "format/ik4060_loader.hpp"
#include "core/path_utils.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <unordered_set>

namespace ink4060 {

namespace {

inline bool seek64(FILE* f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, static_cast<__int64>(off), SEEK_SET) == 0;
#else
    return fseeko(f, static_cast<off_t>(off), SEEK_SET) == 0;
#endif
}

inline uint64_t file_size64(FILE* f) {
#if defined(_WIN32)
    if (_fseeki64(f, 0, SEEK_END) != 0) return 0;
    __int64 sz = _ftelli64(f);
    return (sz > 0) ? static_cast<uint64_t>(sz) : 0ULL;
#else
    if (fseeko(f, 0, SEEK_END) != 0) return 0;
    off_t sz = ftello(f);
    return (sz > 0) ? static_cast<uint64_t>(sz) : 0ULL;
#endif
}

inline uint64_t mix64_fp(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline void hash_bytes_128(const void* data, size_t len, uint64_t& h_lo, uint64_t& h_hi) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        h_lo = mix64_fp(h_lo ^ w);
        h_hi = mix64_fp(h_hi ^ (w * 0x9e3779b97f4a7c15ULL + static_cast<uint64_t>(i)));
        i += 8;
    }
    if (i < len) {
        uint64_t tail = 0;
        std::memcpy(&tail, p + i, len - i);
        h_lo = mix64_fp(h_lo ^ tail ^ static_cast<uint64_t>(len));
        h_hi = mix64_fp(h_hi ^ (tail * 0xbf58476d1ce4e5b9ULL + static_cast<uint64_t>(len)));
    }
}

ModelFingerprint compute_model_file_fingerprint(const std::string& path,
                                                const Ik4060Header& hdr,
                                                const std::vector<Ik4060TensorEntry>& entries) {
    ModelFingerprint fp{};
    fp.lo = 0x494b343036304650ULL;  // "IK4060FP"
    fp.hi = 0x56315f4d4f44454cULL;  // "V1_MODEL"

    hash_bytes_128(&hdr, sizeof(hdr), fp.lo, fp.hi);
    if (!entries.empty()) {
        hash_bytes_128(entries.data(), entries.size() * sizeof(Ik4060TensorEntry), fp.lo, fp.hi);
    }

    FILE* f = fopen_utf8(path, "rb");
    if (f) {
        const uint64_t fsz = file_size64(f);
        hash_bytes_128(&fsz, sizeof(fsz), fp.lo, fp.hi);

        // Hash embedded config.json verbatim
        if (hdr.config_json_bytes > 0 && hdr.config_json_bytes <= 16ULL * 1024 * 1024) {
            std::vector<uint8_t> cfg_buf(static_cast<size_t>(hdr.config_json_bytes));
            if (seek64(f, hdr.config_json_offset) &&
                std::fread(cfg_buf.data(), 1, cfg_buf.size(), f) == cfg_buf.size()) {
                hash_bytes_128(cfg_buf.data(), cfg_buf.size(), fp.lo, fp.hi);
            }
        }

        // Sample 64 KiB from head, middle, and tail of weight payload for tamper/re-quant detection
        constexpr size_t kSampleBytes = 64ULL * 1024;
        std::vector<uint8_t> buf(kSampleBytes);
        if (fsz > hdr.data_offset) {
            const uint64_t data_len = fsz - hdr.data_offset;
            const uint64_t offsets[3] = {
                hdr.data_offset,
                hdr.data_offset + (data_len / 2),
                (fsz > kSampleBytes) ? (fsz - kSampleBytes) : hdr.data_offset,
            };
            for (uint64_t off : offsets) {
                if (off >= fsz) continue;
                const size_t n = static_cast<size_t>(std::min<uint64_t>(kSampleBytes, fsz - off));
                if (seek64(f, off) && std::fread(buf.data(), 1, n, f) == n) {
                    hash_bytes_128(buf.data(), n, fp.lo, fp.hi);
                }
            }
        }
        std::fclose(f);
    }
    if (!fp.valid()) fp.lo = 1;
    return fp;
}

inline uint64_t align_up(uint64_t v, uint64_t a = kIk4060Align) {
    return (v + a - 1) & ~(a - 1);
}

}  // namespace

Ik4060ModelWeights::~Ik4060ModelWeights() { unload(); }

void Ik4060ModelWeights::unload() {
    if (backend_) {
        backend_->free_vram(gpu_normal_slab_);
        backend_->free_vram(gpu_l2_slab_);
        backend_->free_vram(gpu_drafter_slab_);
        backend_->free_vram(gpu_drafter_init_slab_);
        backend_->free_pinned_ram(host_pinned_slab_);
        backend_->free_mapped_ram(host_mapped_slab_);
    }
    gpu_normal_slab_ = nullptr;
    gpu_l2_slab_ = nullptr;
    gpu_drafter_slab_ = nullptr;
    gpu_drafter_init_slab_ = nullptr;
    gpu_drafter_init_bytes_ = 0;
    host_pinned_slab_ = nullptr;
    host_mapped_slab_ = nullptr;
    host_mapped_dev_slab_ = nullptr;
    tensors_.clear();
    vision_entries_.clear();
    file_path_.clear();
    report_ = ModelMemoryReport{};
    fingerprint_ = ModelFingerprint{};
}

bool Ik4060ModelWeights::inspect(const std::string& path,
                                 Ik4060Header& out_hdr,
                                 InklingConfig& out_cfg,
                                 std::vector<Ik4060TensorEntry>& out_entries,
                                 std::string* err) {
    FILE* fp = fopen_utf8(path, "rb");
    if (!fp) {
        if (err) *err = "Cannot open .ik4060 file: " + path;
        return false;
    }
    const uint64_t fsz = file_size64(fp);
    if (fsz < sizeof(Ik4060Header) || !seek64(fp, 0)) {
        std::fclose(fp);
        if (err) *err = "Truncated .ik4060 header";
        return false;
    }
    if (std::fread(&out_hdr, sizeof(out_hdr), 1, fp) != 1) {
        std::fclose(fp);
        if (err) *err = "Truncated .ik4060 header";
        return false;
    }
    if (out_hdr.magic != kIk4060Magic || out_hdr.version != kIk4060Version) {
        std::fclose(fp);
        if (err) *err = "Invalid .ik4060 magic or version";
        return false;
    }
    auto span_in_bounds = [&](uint64_t off, uint64_t len) -> bool {
        return off >= sizeof(Ik4060Header) && off <= fsz && len <= fsz - off;
    };
    if (out_hdr.config_json_bytes == 0 || out_hdr.config_json_bytes > 16ULL * 1024 * 1024 ||
        !span_in_bounds(out_hdr.config_json_offset, out_hdr.config_json_bytes) ||
        out_hdr.num_tensors > 100000u ||
        out_hdr.data_offset > fsz) {
        std::fclose(fp);
        if (err) *err = "Corrupt .ik4060 header bounds";
        return false;
    }
    const bool has_tok = (out_hdr.tokenizer_json_offset != 0 || out_hdr.tokenizer_json_bytes != 0);
    if (has_tok) {
        if (out_hdr.tokenizer_json_bytes == 0 ||
            out_hdr.tokenizer_json_bytes > 128ULL * 1024 * 1024 ||
            !span_in_bounds(out_hdr.tokenizer_json_offset, out_hdr.tokenizer_json_bytes)) {
            std::fclose(fp);
            if (err) *err = "Corrupt .ik4060 tokenizer span";
            return false;
        }
    }
    const uint64_t table_bytes = static_cast<uint64_t>(out_hdr.num_tensors) * sizeof(Ik4060TensorEntry);
    if (out_hdr.num_tensors > 0 && !span_in_bounds(out_hdr.tensor_table_offset, table_bytes)) {
        std::fclose(fp);
        if (err) *err = "Corrupt .ik4060 tensor table bounds";
        return false;
    }

    std::string cfg_json(static_cast<size_t>(out_hdr.config_json_bytes), '\0');
    if (!seek64(fp, out_hdr.config_json_offset) ||
        std::fread(cfg_json.data(), 1, cfg_json.size(), fp) != cfg_json.size()) {
        std::fclose(fp);
        if (err) *err = "Failed reading embedded config.json";
        return false;
    }
    if (!InklingConfig::parse_from_json_str(cfg_json, out_cfg, err)) {
        std::fclose(fp);
        return false;
    }

    out_entries.resize(out_hdr.num_tensors);
    if (out_hdr.num_tensors > 0) {
        if (!seek64(fp, out_hdr.tensor_table_offset) ||
            std::fread(out_entries.data(), sizeof(Ik4060TensorEntry), out_hdr.num_tensors, fp) != out_hdr.num_tensors) {
            std::fclose(fp);
            if (err) *err = "Failed reading tensor table";
            return false;
        }
    }

    // Strict integrity & anti-smuggling span verification:
    // Verify every tensor header and confirm the entire file has zero overlaps,
    // zero unmapped inter-section gaps (>= 64B), and zero trailing bytes past EOF.
    struct Span {
        uint64_t start;
        uint64_t end;
    };
    std::vector<Span> spans;
    spans.reserve(4 + out_entries.size());
    spans.push_back({0, sizeof(Ik4060Header)});
    spans.push_back({out_hdr.config_json_offset, out_hdr.config_json_offset + out_hdr.config_json_bytes});
    if (has_tok) {
        spans.push_back({out_hdr.tokenizer_json_offset, out_hdr.tokenizer_json_offset + out_hdr.tokenizer_json_bytes});
    }
    if (out_hdr.num_tensors > 0) {
        spans.push_back({out_hdr.tensor_table_offset, out_hdr.tensor_table_offset + table_bytes});
    }

    std::unordered_set<std::string> seen_names;
    seen_names.reserve(out_entries.size());
    for (const auto& e : out_entries) {
        if (e.name[0] == '\0' || std::memchr(e.name, '\0', sizeof(e.name)) == nullptr) {
            std::fclose(fp);
            if (err) *err = "Invalid non-NUL-terminated tensor name in .ik4060 table";
            return false;
        }
        if (!seen_names.emplace(e.name).second) {
            std::fclose(fp);
            if (err) *err = "Duplicate tensor name in .ik4060 table: " + std::string(e.name);
            return false;
        }
        if (static_cast<uint32_t>(e.qtype) > static_cast<uint32_t>(QuantType::MXFP8) || e.ndim > 4u) {
            std::fclose(fp);
            if (err) *err = "Invalid tensor quantization metadata: " + std::string(e.name);
            return false;
        }
        if (e.data_offset < out_hdr.data_offset || (e.data_offset % kIk4060Align) != 0 ||
            !span_in_bounds(e.data_offset, e.data_bytes)) {
            std::fclose(fp);
            if (err) *err = "Out-of-bounds or unaligned tensor span: " + std::string(e.name);
            return false;
        }
        for (int k = 0; k < 4; ++k) {
            if (e.sub_offset[k] > e.data_bytes) {
                std::fclose(fp);
                if (err) *err = "Invalid tensor sub_offset: " + std::string(e.name);
                return false;
            }
        }
        spans.push_back({e.data_offset, e.data_offset + e.data_bytes});
    }

    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
        return (a.start != b.start) ? (a.start < b.start) : (a.end < b.end);
    });
    uint64_t covered_end = spans[0].end;
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].start < covered_end) {
            std::fclose(fp);
            if (err) *err = "Overlapping sections detected in .ik4060 file";
            return false;
        }
        if (spans[i].start - covered_end >= kIk4060Align) {
            std::fclose(fp);
            if (err) *err = "Unexpected unmapped gap in .ik4060 file (anti-smuggling check)";
            return false;
        }
        covered_end = std::max(covered_end, spans[i].end);
    }

    if (fsz > covered_end) {
        const uint64_t trailing = fsz - covered_end;
        if (trailing >= kIk4060Align) {
            std::fclose(fp);
            if (err) *err = "Trailing payload bytes detected after .ik4060 EOF";
            return false;
        }
        uint8_t tail_pad[64] = {};
        if (!seek64(fp, covered_end) || std::fread(tail_pad, 1, static_cast<size_t>(trailing), fp) != trailing) {
            std::fclose(fp);
            if (err) *err = "Failed reading .ik4060 EOF padding";
            return false;
        }
        for (uint64_t i = 0; i < trailing; ++i) {
            if (tail_pad[i] != 0) {
                std::fclose(fp);
                if (err) *err = "Non-zero trailing bytes detected after .ik4060 EOF";
                return false;
            }
        }
    }

    std::fclose(fp);
    return true;
}

bool Ik4060ModelWeights::extract_embedded_tokenizer_json(const std::string& path,
                                                         std::string& out_json,
                                                         std::string* err) {
    out_json.clear();
    FILE* fp = fopen_utf8(path, "rb");
    if (!fp) {
        if (err) *err = "Cannot open .ik4060 file: " + path;
        return false;
    }
    const uint64_t fsz = file_size64(fp);
    if (fsz < sizeof(Ik4060Header) || !seek64(fp, 0)) {
        std::fclose(fp);
        if (err) *err = "Truncated .ik4060 header";
        return false;
    }
    Ik4060Header hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) {
        std::fclose(fp);
        if (err) *err = "Truncated .ik4060 header";
        return false;
    }
    if (hdr.magic != kIk4060Magic || hdr.version != kIk4060Version) {
        std::fclose(fp);
        if (err) *err = "Invalid .ik4060 magic or version";
        return false;
    }
    if (hdr.tokenizer_json_offset == 0 || hdr.tokenizer_json_bytes == 0) {
        std::fclose(fp);
        if (err) *err = "No embedded tokenizer.json in .ik4060 file (pass --tokenizer <path>)";
        return false;
    }
    if (hdr.tokenizer_json_bytes > 128ULL * 1024 * 1024 ||
        hdr.tokenizer_json_offset < sizeof(Ik4060Header) ||
        hdr.tokenizer_json_offset > fsz ||
        hdr.tokenizer_json_bytes > fsz - hdr.tokenizer_json_offset) {
        std::fclose(fp);
        if (err) *err = "Embedded tokenizer.json size out of bounds";
        return false;
    }
    out_json.resize(static_cast<size_t>(hdr.tokenizer_json_bytes));
    if (!seek64(fp, hdr.tokenizer_json_offset) ||
        std::fread(out_json.data(), 1, out_json.size(), fp) != out_json.size()) {
        out_json.clear();
        std::fclose(fp);
        if (err) *err = "Failed reading embedded tokenizer.json";
        return false;
    }
    std::fclose(fp);
    return true;
}

bool Ik4060ModelWeights::load(const std::string& path,
                              std::shared_ptr<MemoryBackend> backend,
                              bool load_drafter,
                              std::string* err,
                              size_t max_gpu_weight_bytes) {
    unload();
    backend_ = std::move(backend);
    file_path_ = path;

    Ik4060Header hdr{};
    std::vector<Ik4060TensorEntry> entries;
    if (!inspect(path, hdr, config_, entries, err)) return false;
    fingerprint_ = compute_model_file_fingerprint(path, hdr, entries);

    // 1. Compute exact aligned slab sizes, with optional automatic outer-layer overflow to GPU-mapped pinned RAM
    struct Placement {
        enum Slab { GPU_NORMAL, GPU_L2, GPU_DRAFTER, GPU_DRAFTER_INIT, HOST_PINNED, HOST_MAPPED } slab;
        size_t offset = 0;
        const Ik4060TensorEntry* entry = nullptr;
    };
    std::vector<Placement> plan;
    plan.reserve(entries.size());

    size_t sz_normal = 0, sz_l2 = 0, sz_drafter = 0, sz_drafter_init = 0, sz_host = 0, sz_mapped = 0;
    size_t sz_vision_file = 0;
    for (const auto& e : entries) {
        if (e.flags & TENSOR_FLAG_VISION) {
            // Lazy on-demand vision slab: 0 permanent VRAM and 0 pinned RAM on text-only sessions!
            vision_entries_.push_back(e);
            sz_vision_file += static_cast<size_t>(e.data_bytes);
            continue;
        }
        if ((e.flags & TENSOR_FLAG_DRAFTER) && !load_drafter) continue;
        Placement p{};
        p.entry = &e;
        if (e.flags & TENSOR_FLAG_HOST_PINNED) {
            p.slab = Placement::HOST_PINNED;
        } else if (e.flags & TENSOR_FLAG_DRAFTER) {
            const std::string nm(e.name);
            const bool is_init_only = (nm == "mtp.markov_head.hidden_out.weight" ||
                                       nm == "mtp.markov_head.hidden_out.bias" ||
                                       nm == "mtp.markov_head.rnn_proj.weight" ||
                                       nm == "mtp.fuse_weight");
            p.slab = is_init_only ? Placement::GPU_DRAFTER_INIT : Placement::GPU_DRAFTER;
        } else if (e.flags & TENSOR_FLAG_L2_PERSIST) {
            p.slab = Placement::GPU_L2;
        } else {
            const std::string nm(e.name);
            const bool is_outer_hot_bf16 =
                (e.qtype == QuantType::BF16 || e.qtype == QuantType::FP32) &&
                (nm.find(".mlp.gate.") != std::string::npos ||
                 nm.find("_norm.") != std::string::npos ||
                 nm.find("_sconv.") != std::string::npos ||
                 nm.find(".rel_logits_proj.") != std::string::npos ||
                 nm.find(".attn_sink_proj.") != std::string::npos ||
                 nm.find("_l2_clip.") != std::string::npos);
            p.slab = is_outer_hot_bf16 ? Placement::GPU_L2 : Placement::GPU_NORMAL;
        }
        plan.push_back(p);
    }

    // Check if total GPU weights exceed max_gpu_weight_bytes -> spill fewest outer MoE expert tensors
    auto total_gpu_planned = [&]() -> size_t {
        size_t s = 0;
        for (const auto& p : plan) {
            if (p.slab == Placement::GPU_NORMAL || p.slab == Placement::GPU_L2 ||
                p.slab == Placement::GPU_DRAFTER || p.slab == Placement::GPU_DRAFTER_INIT) {
                s += static_cast<size_t>(align_up(p.entry->data_bytes));
            }
        }
        return s;
    };

    size_t mapped_weight_bytes = 0;
    size_t mapped_weight_tensors = 0;
    if (max_gpu_weight_bytes > 0 && total_gpu_planned() > max_gpu_weight_bytes) {
        // Build outer-expert spill candidate list ordered by:
        //   1) Largest/outermost layers first (23, 22, ..., core_end) -> visited only 1x/tok!
        //   2) Prelude outer layers (core_start-1 .. 0) -> visited only 1x/tok!
        //   NEVER spill Loop-Core layers (core_start .. core_end-1) which run 3x/tok!
        std::vector<std::pair<int, size_t>> candidates;
        for (size_t idx = 0; idx < plan.size(); ++idx) {
            if (plan[idx].slab != Placement::GPU_NORMAL) continue;
            const std::string nm(plan[idx].entry->name);
            if (nm.find(".mlp.experts.") == std::string::npos) continue;
            const std::string tag = "model.llm.layers.";
            if (nm.rfind(tag, 0) != 0) continue;
            int lid = 0;
            size_t pos = tag.size();
            while (pos < nm.size() && nm[pos] >= '0' && nm[pos] <= '9') {
                lid = lid * 10 + (nm[pos++] - '0');
            }
            if (lid >= config_.loop.core_start && lid < config_.loop.core_end) continue;
            // Priority score: higher = spill sooner (prefer MXFP8 & outer tail layers 23..18 over prelude 5..0)
            int prio = (lid >= config_.loop.core_end) ? (1000 + lid) : (100 + lid);
            if (plan[idx].entry->qtype == QuantType::MXFP8) prio += 2000;
            candidates.emplace_back(prio, idx);
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        size_t cur_gpu = total_gpu_planned();
        for (const auto& cand : candidates) {
            if (cur_gpu <= max_gpu_weight_bytes) break;
            auto& p = plan[cand.second];
            const size_t aligned_b = static_cast<size_t>(align_up(p.entry->data_bytes));
            p.slab = Placement::HOST_MAPPED;
            cur_gpu -= aligned_b;
            mapped_weight_bytes += aligned_b;
            ++mapped_weight_tensors;
        }
    }

    for (auto& p : plan) {
        const size_t aligned_b = static_cast<size_t>(align_up(p.entry->data_bytes));
        switch (p.slab) {
            case Placement::GPU_NORMAL: p.offset = sz_normal; sz_normal += aligned_b; break;
            case Placement::GPU_L2: p.offset = sz_l2; sz_l2 += aligned_b; break;
            case Placement::GPU_DRAFTER: p.offset = sz_drafter; sz_drafter += aligned_b; break;
            case Placement::GPU_DRAFTER_INIT: p.offset = sz_drafter_init; sz_drafter_init += aligned_b; break;
            case Placement::HOST_PINNED: p.offset = sz_host; sz_host += aligned_b; break;
            case Placement::HOST_MAPPED: p.offset = sz_mapped; sz_mapped += aligned_b; break;
        }
    }

    // 2. Allocate contiguous slabs (CPU-only HOST_PINNED separate from GPU-zero-copy HOST_MAPPED)
    if (sz_normal > 0) gpu_normal_slab_ = static_cast<uint8_t*>(backend_->alloc_vram(sz_normal));
    if (sz_l2 > 0) gpu_l2_slab_ = static_cast<uint8_t*>(backend_->alloc_vram(sz_l2));
    if (sz_drafter > 0) gpu_drafter_slab_ = static_cast<uint8_t*>(backend_->alloc_vram(sz_drafter));
    if (sz_drafter_init > 0) {
        gpu_drafter_init_slab_ = static_cast<uint8_t*>(backend_->alloc_vram(sz_drafter_init));
        gpu_drafter_init_bytes_ = sz_drafter_init;
    }
    if (sz_host > 0) host_pinned_slab_ = static_cast<uint8_t*>(backend_->alloc_pinned_ram(sz_host));
    if (sz_mapped > 0) {
        host_mapped_slab_ = static_cast<uint8_t*>(backend_->alloc_mapped_ram(sz_mapped));
        host_mapped_dev_slab_ = static_cast<uint8_t*>(backend_->mapped_device_ptr(host_mapped_slab_));
    }

    if ((sz_normal > 0 && !gpu_normal_slab_) || (sz_l2 > 0 && !gpu_l2_slab_) ||
        (sz_drafter > 0 && !gpu_drafter_slab_) || (sz_drafter_init > 0 && !gpu_drafter_init_slab_) ||
        (sz_host > 0 && !host_pinned_slab_) || (sz_mapped > 0 && !host_mapped_slab_)) {
        unload();
        if (err) *err = "Out of VRAM or pinned RAM allocating model slabs";
        return false;
    }

    // 3. Stream from disk using a bounded 16 MiB pinned staging buffer (safe on 16 GB RAM PC)
    FILE* fp = fopen_utf8(path, "rb");
    if (!fp) {
        unload();
        if (err) *err = "Cannot reopen .ik4060 file";
        return false;
    }
    constexpr size_t kStageBytes = 16ULL * 1024 * 1024;
    auto* stage = static_cast<uint8_t*>(backend_->alloc_pinned_ram(kStageBytes));
    if (!stage) {
        std::fclose(fp);
        unload();
        if (err) *err = "Failed allocating 16 MiB pinned staging buffer";
        return false;
    }

    for (const auto& p : plan) {
        const Ik4060TensorEntry& e = *p.entry;
        uint8_t* dst = nullptr;
        uint8_t* tensor_ptr = nullptr;
        bool is_host = false;
        switch (p.slab) {
            case Placement::GPU_NORMAL: dst = tensor_ptr = gpu_normal_slab_ + p.offset; break;
            case Placement::GPU_L2: dst = tensor_ptr = gpu_l2_slab_ + p.offset; break;
            case Placement::GPU_DRAFTER: dst = tensor_ptr = gpu_drafter_slab_ + p.offset; break;
            case Placement::GPU_DRAFTER_INIT: dst = tensor_ptr = gpu_drafter_init_slab_ + p.offset; break;
            case Placement::HOST_PINNED: dst = tensor_ptr = host_pinned_slab_ + p.offset; is_host = true; break;
            case Placement::HOST_MAPPED:
                dst = host_mapped_slab_ + p.offset;
                tensor_ptr = host_mapped_dev_slab_ + p.offset;
                is_host = true;
                break;
        }
        if (!seek64(fp, e.data_offset)) {
            backend_->free_pinned_ram(stage);
            std::fclose(fp);
            unload();
            if (err) *err = "Seek error loading tensor: " + std::string(e.name);
            return false;
        }

        uint64_t rem = e.data_bytes;
        uint64_t done = 0;
        while (rem > 0) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, kStageBytes));
            if (is_host) {
                if (std::fread(dst + done, 1, chunk, fp) != chunk) {
                    backend_->free_pinned_ram(stage);
                    std::fclose(fp);
                    unload();
                    if (err) *err = "Read error loading host tensor: " + std::string(e.name);
                    return false;
                }
            } else {
                if (std::fread(stage, 1, chunk, fp) != chunk) {
                    backend_->free_pinned_ram(stage);
                    std::fclose(fp);
                    unload();
                    if (err) *err = "Read error loading GPU tensor: " + std::string(e.name);
                    return false;
                }
                backend_->copy_h2d(dst + done, stage, chunk);
            }
            done += chunk;
            rem -= chunk;
        }

        LoadedTensor lt{};
        lt.meta = e;
        if (p.slab == Placement::HOST_MAPPED) lt.meta.flags |= TENSOR_FLAG_HOST_MAPPED;
        lt.ptr = tensor_ptr;
        tensors_.emplace(std::string(e.name), lt);
    }

    backend_->free_pinned_ram(stage);
    std::fclose(fp);

    report_.gpu_normal_bytes = sz_normal;
    report_.gpu_l2_persist_bytes = sz_l2;
    report_.gpu_drafter_bytes = sz_drafter + sz_drafter_init;
    report_.host_pinned_bytes = sz_host;
    report_.host_mapped_weights_bytes = mapped_weight_bytes;
    report_.host_mapped_weight_tensors = mapped_weight_tensors;
    report_.vision_file_bytes = sz_vision_file;
    report_.vision_tensor_count = vision_entries_.size();
    return true;
}

size_t Ik4060ModelWeights::release_drafter_init_only() {
    if (!gpu_drafter_init_slab_ || !backend_) return 0;
    const size_t freed = gpu_drafter_init_bytes_;
    backend_->free_vram(gpu_drafter_init_slab_);
    gpu_drafter_init_slab_ = nullptr;
    gpu_drafter_init_bytes_ = 0;
    if (report_.gpu_drafter_bytes >= freed) report_.gpu_drafter_bytes -= freed;
    return freed;
}

bool Ik4060ModelWeights::load_vision_host_slab(std::vector<uint8_t>& out_slab,
                                               std::unordered_map<std::string, LoadedTensor>& out_tensors,
                                               std::string* err) const {
    out_slab.clear();
    out_tensors.clear();
    if (vision_entries_.empty()) {
        if (err) *err = "No vision tensors (model.visual.*) present in .ik4060 file";
        return false;
    }
    if (file_path_.empty()) {
        if (err) *err = "Ik4060ModelWeights file_path_ is empty";
        return false;
    }

    size_t total_aligned = 0;
    for (const auto& e : vision_entries_) {
        total_aligned += static_cast<size_t>(align_up(e.data_bytes));
    }
    out_slab.resize(total_aligned);

    FILE* fp = fopen_utf8(file_path_, "rb");
    if (!fp) {
        out_slab.clear();
        if (err) *err = "Cannot reopen .ik4060 file for lazy vision load: " + file_path_;
        return false;
    }

    size_t off = 0;
    for (const auto& e : vision_entries_) {
        if (!seek64(fp, e.data_offset)) {
            std::fclose(fp);
            out_slab.clear();
            out_tensors.clear();
            if (err) *err = "Seek error loading vision tensor: " + std::string(e.name);
            return false;
        }
        uint8_t* dst = out_slab.data() + off;
        if (e.data_bytes > 0 && std::fread(dst, 1, static_cast<size_t>(e.data_bytes), fp) != static_cast<size_t>(e.data_bytes)) {
            std::fclose(fp);
            out_slab.clear();
            out_tensors.clear();
            if (err) *err = "Read error loading vision tensor: " + std::string(e.name);
            return false;
        }
        LoadedTensor lt{};
        lt.meta = e;
        lt.ptr = dst;
        out_tensors.emplace(std::string(e.name), lt);
        off += static_cast<size_t>(align_up(e.data_bytes));
    }
    std::fclose(fp);
    return true;
}

const LoadedTensor* Ik4060ModelWeights::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

}  // namespace ink4060
