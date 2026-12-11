#include "format/mlx_safetensors_loader.hpp"

#include "cache/metal_backend.hpp"
#include "core/json_lite.hpp"
#include "core/qwen4_hlo_config.hpp"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace qwen4 {

namespace {

struct MappedFile {
    int fd = -1;
    void* base = nullptr;
    size_t size = 0;

    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept : fd(o.fd), base(o.base), size(o.size) {
        o.fd = -1; o.base = nullptr; o.size = 0;
    }
    ~MappedFile() {
        if (base && size > 0) munmap(base, size);
        if (fd >= 0) close(fd);
    }

    bool open_ro(const std::string& path, std::string* err) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "open failed: " + path;
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            if (err) *err = "fstat failed or empty file: " + path;
            ::close(fd);
            fd = -1;
            return false;
        }
        size = static_cast<size_t>(st.st_size);
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            if (err) *err = "mmap failed: " + path;
            ::close(fd);
            fd = -1;
            size = 0;
            return false;
        }
        base = p;
        // Disable macOS sequential 128KB read-ahead on random mmap PLE lookups.
        (void)madvise(base, size, MADV_RANDOM);
        return true;
    }
};

struct TensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
};

struct MetalSlabAllocator {
    static constexpr size_t kSlabBytes = 256ULL * 1024ULL * 1024ULL;  // 256 MiB slabs
    static constexpr size_t kAlign = 256;

    struct Slab {
        uint8_t* base = nullptr;
        size_t used = 0;
        size_t cap = 0;
    };
    std::vector<Slab> slabs;
    size_t total_allocated = 0;

    ~MetalSlabAllocator() {
        for (auto& s : slabs) {
            metal_free_shared(s.base);
        }
    }

    void* alloc(size_t bytes) {
        const size_t aligned = (bytes + kAlign - 1) & ~(kAlign - 1);
        const size_t req = (aligned == 0) ? kAlign : aligned;
        // First-fit into any existing slab with remaining space (eliminates slab tail waste!)
        for (auto& s : slabs) {
            if (s.used + req <= s.cap) {
                void* out = s.base + s.used;
                s.used += req;
                return out;
            }
        }
        const size_t slab_sz = std::max(kSlabBytes, req);
        void* p = metal_alloc_shared(slab_sz);
        if (!p) return nullptr;
        Slab ns{static_cast<uint8_t*>(p), req, slab_sz};
        slabs.push_back(ns);
        total_allocated += slab_sz;
        return p;
    }
};

bool read_file_str(const std::string& path, std::string& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "failed to open: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

bool parse_safetensors_file(const MappedFile& mf,
                            std::unordered_map<std::string, TensorEntry>& out_tensors,
                            std::string* err) {
    if (mf.size < 8) {
        if (err) *err = "safetensors file too small";
        return false;
    }
    uint64_t header_len = 0;
    std::memcpy(&header_len, mf.base, 8);
    if (8 + header_len > mf.size) {
        if (err) *err = "safetensors header length exceeds file size";
        return false;
    }
    const char* hdr_ptr = static_cast<const char*>(mf.base) + 8;
    const uint8_t* data_base = static_cast<const uint8_t*>(mf.base) + 8 + header_len;
    const size_t data_size = mf.size - (8 + header_len);

    JsonValue root;
    if (!parse_json(std::string_view(hdr_ptr, header_len), root, err)) {
        return false;
    }
    if (!root.is_object()) {
        if (err) *err = "safetensors header is not a JSON object";
        return false;
    }

    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__" || !val.is_object()) continue;
        const auto* dt = val.get("dtype");
        const auto* sh = val.get("shape");
        const auto* off = val.get("data_offsets");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !off || !off->is_array() || off->arr.size() != 2) {
            continue;
        }
        const uint64_t o0 = static_cast<uint64_t>(off->arr[0].as_int());
        const uint64_t o1 = static_cast<uint64_t>(off->arr[1].as_int());
        if (o1 < o0 || o1 > data_size) {
            if (err) *err = "invalid tensor data_offsets for " + name;
            return false;
        }
        TensorEntry te;
        te.dtype = dt->as_string();
        te.shape.reserve(sh->arr.size());
        for (const auto& s : sh->arr) te.shape.push_back(s.as_int());
        te.data = data_base + o0;
        te.nbytes = static_cast<size_t>(o1 - o0);
        out_tensors.emplace(name, std::move(te));
    }
    return true;
}

float fp16_to_f32_host(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

float read_elem_f32(const TensorEntry& te, size_t idx) {
    if (te.dtype == "F32") {
        float v = 0.0f;
        std::memcpy(&v, te.data + idx * 4, 4);
        return v;
    }
    if (te.dtype == "BF16") {
        uint16_t u = 0;
        std::memcpy(&u, te.data + idx * 2, 2);
        return bf16_to_f32(u);
    }
    if (te.dtype == "F16") {
        uint16_t u = 0;
        std::memcpy(&u, te.data + idx * 2, 2);
        return fp16_to_f32_host(u);
    }
    return 0.0f;
}

size_t num_elems(const TensorEntry& te) {
    size_t n = 1;
    for (int64_t d : te.shape) n *= static_cast<size_t>(d);
    return n;
}

uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

bool is_prime_i64(int64_t v) {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (int64_t d = 3; d * d <= v; d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

int64_t find_nth_prime_after(int64_t start, int count) {
    int64_t p = start;
    for (int i = 0; i < count; ++i) {
        ++p;
        while (!is_prime_i64(p)) ++p;
    }
    return p;
}

}  // namespace

struct PleHeadCache {
    static constexpr size_t kSlots = 32768;  // 32768 * 264 B ~= 8.4 MiB/head (~134 MiB total on 48 GiB M4 Pro)
    static constexpr int64_t kEmpty = -1;
    std::mutex mu;
    std::vector<int64_t> tags;
    std::vector<bf16_t> rows;  // [kSlots, head_dim]
    int head_dim = 0;

    void init(int hdim) {
        head_dim = hdim;
        tags.assign(kSlots, kEmpty);
        rows.assign(kSlots * static_cast<size_t>(hdim), 0);
    }

    static inline size_t slot_for(int64_t row) {
        const uint64_t h = static_cast<uint64_t>(row) * 0x9E3779B97F4A7C15ULL;
        return static_cast<size_t>(h >> 49);  // top 15 bits -> 0..32767
    }
};

struct Qwen4Weights::Storage {
    std::vector<MappedFile> mmaps;
    MetalSlabAllocator slabs;
    std::vector<std::unique_ptr<PleHeadCache>> ple_caches;
};

void Qwen4Weights::gather_ple_embeddings_cpu(const int64_t* ngram_ids, int num_tokens, bf16_t* out_bf16) const {
    if (!ple.present || num_tokens <= 0 || !ngram_ids || !out_bf16) return;
    const int n_heads = cfg.ple_ngram_heads();  // 16
    const int hdim = ple.head_dim;              // 128
    const int packed_k = ple.packed_k_u32;      // 16
    const int n_groups = ple.groups_per_row;    // 4
    const int gs = ple.group_size;              // 32
    const int bits = ple.bits;
    const float wscale = ple.weight_scale;
    const int num_shards = static_cast<int>(ple.shards.size());
    if (num_shards == 0) return;
    const int64_t shard0_rows = std::max<int64_t>(1, ple.shards[0].num_rows);
    const bool use_cache = (ple_mode == PleMode::kMmap && storage &&
                            static_cast<int>(storage->ple_caches.size()) == n_heads);

    auto locate_shard = [&](int64_t row, int& out_sh, int64_t& out_local) -> bool {
        int sh_idx = static_cast<int>(std::min<int64_t>(num_shards - 1, std::max<int64_t>(0, row / shard0_rows)));
        if (!(ple.shards[sh_idx].row_start <= row &&
              row < ple.shards[sh_idx].row_start + ple.shards[sh_idx].num_rows)) {
            int lo = 0, hi = num_shards - 1;
            sh_idx = 0;
            while (lo <= hi) {
                int mid = (lo + hi) >> 1;
                if (ple.shards[mid].row_start <= row) {
                    sh_idx = mid;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
        }
        const auto& sh = ple.shards[sh_idx];
        const int64_t local_row = row - sh.row_start;
        if (local_row < 0 || local_row >= sh.num_rows) return false;
        out_sh = sh_idx;
        out_local = local_row;
        return true;
    };

    auto dequant_row = [&](int64_t row, bf16_t* dst) {
        int sh_idx = 0;
        int64_t local_row = 0;
        if (!locate_shard(row, sh_idx, local_row)) {
            std::memset(dst, 0, static_cast<size_t>(hdim) * sizeof(bf16_t));
            return;
        }
        const auto& sh = ple.shards[sh_idx];
        const uint32_t* wptr = sh.weight + static_cast<size_t>(local_row) * packed_k;
        const bf16_t* sptr = sh.scales + static_cast<size_t>(local_row) * n_groups;
        const bf16_t* bptr = sh.biases + static_cast<size_t>(local_row) * n_groups;

        if (bits == 4) {
            const int u32_per_g = gs / 8;
            for (int g = 0; g < n_groups; ++g) {
                const float sc = bf16_to_f32(sptr[g]) * wscale;
                const float bi = bf16_to_f32(bptr[g]) * wscale;
                for (int u = 0; u < u32_per_g; ++u) {
                    uint32_t word = 0;
                    std::memcpy(&word, wptr + g * u32_per_g + u, 4);
                    bf16_t* d = dst + g * gs + u * 8;
                    d[0] = f32_to_bf16(static_cast<float>( word        & 0xFu) * sc + bi);
                    d[1] = f32_to_bf16(static_cast<float>((word >>  4) & 0xFu) * sc + bi);
                    d[2] = f32_to_bf16(static_cast<float>((word >>  8) & 0xFu) * sc + bi);
                    d[3] = f32_to_bf16(static_cast<float>((word >> 12) & 0xFu) * sc + bi);
                    d[4] = f32_to_bf16(static_cast<float>((word >> 16) & 0xFu) * sc + bi);
                    d[5] = f32_to_bf16(static_cast<float>((word >> 20) & 0xFu) * sc + bi);
                    d[6] = f32_to_bf16(static_cast<float>((word >> 24) & 0xFu) * sc + bi);
                    d[7] = f32_to_bf16(static_cast<float>((word >> 28) & 0xFu) * sc + bi);
                }
            }
        } else if (bits == 8) {
            const int u32_per_g = gs / 4;
            for (int g = 0; g < n_groups; ++g) {
                const float sc = bf16_to_f32(sptr[g]) * wscale;
                const float bi = bf16_to_f32(bptr[g]) * wscale;
                for (int u = 0; u < u32_per_g; ++u) {
                    uint32_t word = 0;
                    std::memcpy(&word, wptr + g * u32_per_g + u, 4);
                    bf16_t* d = dst + g * gs + u * 4;
                    d[0] = f32_to_bf16(static_cast<float>( word        & 0xFFu) * sc + bi);
                    d[1] = f32_to_bf16(static_cast<float>((word >>  8) & 0xFFu) * sc + bi);
                    d[2] = f32_to_bf16(static_cast<float>((word >> 16) & 0xFFu) * sc + bi);
                    d[3] = f32_to_bf16(static_cast<float>((word >> 24) & 0xFFu) * sc + bi);
                }
            }
        }
    };

    // Parallelize across the 16 PLE heads (QD=16 concurrent NVMe page-ins + zero lock contention on per-head cache!).
    auto process_head = [&](size_t h_idx) {
        const int h = static_cast<int>(h_idx);
        PleHeadCache* hc = use_cache ? storage->ple_caches[h].get() : nullptr;
        std::unique_lock<std::mutex> lk;
        if (hc) lk = std::unique_lock<std::mutex>(hc->mu);

        for (int t = 0; t < num_tokens; ++t) {
            const int64_t row = ngram_ids[static_cast<size_t>(t) * n_heads + h];
            bf16_t* dst = out_bf16 + static_cast<size_t>(t) * (n_heads * hdim) + h * hdim;
            if (hc) {
                const size_t slot = PleHeadCache::slot_for(row);
                if (hc->tags[slot] == row) {
                    std::memcpy(dst, hc->rows.data() + slot * static_cast<size_t>(hdim),
                                static_cast<size_t>(hdim) * sizeof(bf16_t));
                    continue;
                }
                dequant_row(row, dst);
                hc->tags[slot] = row;
                std::memcpy(hc->rows.data() + slot * static_cast<size_t>(hdim), dst,
                            static_cast<size_t>(hdim) * sizeof(bf16_t));
            } else {
                dequant_row(row, dst);
            }
        }
    };

    if (ple_mode == PleMode::kMmap || num_tokens >= 8) {
        dispatch_apply(static_cast<size_t>(n_heads),
                       dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       ^(size_t h_idx) { process_head(h_idx); });
    } else {
        for (int h = 0; h < n_heads; ++h) process_head(static_cast<size_t>(h));
    }
}

bool load_qwen4_weights(const std::string& model_dir,
                        PleMode ple_mode,
                        bool load_mtp,
                        Qwen4Weights& out,
                        std::string* err) {
    out = Qwen4Weights{};
    out.ple_mode = ple_mode;
    if (!load_qwen4_config(model_dir, out.cfg, err)) {
        return false;
    }

    auto storage = std::make_shared<Qwen4Weights::Storage>();
    const std::filesystem::path dir(model_dir);

    // Collect safetensors files (from index.json or single model.safetensors).
    std::vector<std::string> st_files;
    const auto index_path = dir / "model.safetensors.index.json";
    if (std::filesystem::exists(index_path)) {
        std::string idx_str;
        if (!read_file_str(index_path.string(), idx_str, err)) return false;
        JsonValue idx_json;
        if (!parse_json(idx_str, idx_json, err)) return false;
        const auto* wm = idx_json.get("weight_map");
        if (!wm || !wm->is_object()) {
            if (err) *err = "model.safetensors.index.json missing weight_map";
            return false;
        }
        std::unordered_map<std::string, bool> seen;
        for (const auto& [k, v] : wm->obj) {
            if (v.is_string() && !seen[v.as_string()]) {
                seen[v.as_string()] = true;
                st_files.push_back(v.as_string());
            }
        }
        std::sort(st_files.begin(), st_files.end());
    } else if (std::filesystem::exists(dir / "model.safetensors")) {
        st_files.push_back("model.safetensors");
    } else {
        if (err) *err = "no safetensors files found in " + model_dir;
        return false;
    }

    // Mmap all shards and parse headers.
    std::unordered_map<std::string, TensorEntry> tensors;
    tensors.reserve(4096);
    storage->mmaps.reserve(st_files.size());
    for (const auto& fname : st_files) {
        MappedFile mf;
        if (!mf.open_ro((dir / fname).string(), err)) return false;
        if (!parse_safetensors_file(mf, tensors, err)) return false;
        storage->mmaps.push_back(std::move(mf));
    }

    // Helper: find tensor with optional prefix fallbacks.
    auto find_tensor = [&](const std::string& key) -> const TensorEntry* {
        auto it = tensors.find(key);
        if (it != tensors.end()) return &it->second;
        return nullptr;
    };

    // Detect whether RMSNorm weights are zero-centered (Qwen4 native: 1 + w) or ones-centered.
    bool rms_zero_centered = true;
    {
        std::vector<float> anchor_means;
        for (int i = 0; i < out.cfg.num_hidden_layers; ++i) {
            const std::string k = "language_model.model.layers." + std::to_string(i) +
                                  ".attn_hyper_connection.hc_norm.weight";
            if (const auto* te = find_tensor(k)) {
                size_t n = num_elems(*te);
                double sum = 0.0;
                for (size_t j = 0; j < n; ++j) sum += read_elem_f32(*te, j);
                anchor_means.push_back(static_cast<float>(sum / std::max<size_t>(1, n)));
            }
        }
        if (anchor_means.size() >= 8) {
            std::sort(anchor_means.begin(), anchor_means.end());
            float med = anchor_means[anchor_means.size() / 2];
            if (med >= 0.75f && med <= 1.5f) {
                rms_zero_centered = false;
            }
        }
    }

    const bool do_repack = HloConfig::get().use_p5_repack_gemm;

    struct CopyJob {
        void* dst;
        const void* src;
        size_t nbytes;
    };
    std::vector<CopyJob> copy_jobs;
    copy_jobs.reserve(8192);

    struct RepackQ8Job {
        void* dst_w;
        void* dst_sb;
        const uint32_t* src_w;
        const bf16_t* src_s;
        const bf16_t* src_b;
        int N, K;
    };
    std::vector<RepackQ8Job> repack_q8_jobs;

    struct RepackQ4GuJob {
        void* dst_gu;
        void* dst_sb;
        const uint32_t* gw_src;
        const bf16_t* gs_src;
        const bf16_t* gb_src;
        const uint32_t* uw_src;
        const bf16_t* us_src;
        const bf16_t* ub_src;
        int e_start, e_count, N, K;
    };
    std::vector<RepackQ4GuJob> repack_q4_gu_jobs;

    struct RepackQ4SingleJob {
        void* dst_w;
        void* dst_sb;
        const uint32_t* w_src;
        const bf16_t* s_src;
        const bf16_t* b_src;
        int e_start, e_count, N, K;
    };
    std::vector<RepackQ4SingleJob> repack_q4_single_jobs;

    auto enqueue_copy = [&](void* dst, const void* src, size_t nbytes) {
        constexpr size_t kChunk = 4ULL * 1024ULL * 1024ULL;
        size_t off = 0;
        while (off < nbytes) {
            size_t len = std::min(kChunk, nbytes - off);
            copy_jobs.push_back(CopyJob{
                static_cast<uint8_t*>(dst) + off,
                static_cast<const uint8_t*>(src) + off,
                len,
            });
            off += len;
        }
    };

    auto copy_raw_to_metal = [&](const TensorEntry& te) -> void* {
        void* dst = storage->slabs.alloc(te.nbytes);
        if (!dst) return nullptr;
        enqueue_copy(dst, te.data, te.nbytes);
        return dst;
    };

    auto load_f32_vec = [&](const std::string& key, bool add_one_if_zero_centered, int expected_len) -> const float* {
        const auto* te = find_tensor(key);
        if (!te) return nullptr;
        const size_t n = num_elems(*te);
        if (expected_len > 0 && static_cast<int>(n) != expected_len) return nullptr;
        float* dst = static_cast<float*>(storage->slabs.alloc(n * sizeof(float)));
        if (!dst) return nullptr;
        const float offset = (add_one_if_zero_centered && rms_zero_centered) ? 1.0f : 0.0f;
        for (size_t i = 0; i < n; ++i) {
            dst[i] = read_elem_f32(*te, i) + offset;
        }
        return dst;
    };

    auto load_conv1d_bf16 = [&](const std::string& key, int expected_c, int expected_k) -> const bf16_t* {
        const auto* te = find_tensor(key);
        if (!te) return nullptr;
        const size_t n = num_elems(*te);
        if (static_cast<int>(n) != expected_c * expected_k) return nullptr;
        bf16_t* dst = static_cast<bf16_t*>(storage->slabs.alloc(n * sizeof(bf16_t)));
        if (!dst) return nullptr;
        // Both [C, K, 1] and [C, 1, K] are contiguous [C, K].
        const bool c_first = (!te->shape.empty() && te->shape[0] == expected_c);
        if (c_first) {
            for (size_t i = 0; i < n; ++i) {
                dst[i] = f32_to_bf16(read_elem_f32(*te, i));
            }
        } else {
            // [K, C] or [1, K, C] -> transpose to [C, K]
            for (int k = 0; k < expected_k; ++k) {
                for (int c = 0; c < expected_c; ++c) {
                    dst[static_cast<size_t>(c) * expected_k + k] =
                        f32_to_bf16(read_elem_f32(*te, static_cast<size_t>(k) * expected_c + c));
                }
            }
        }
        return dst;
    };

    auto load_linear = [&](const std::string& mod_prefix, QuantLinear& ql, bool allow_3d = false) -> bool {
        ql = QuantLinear{};
        const auto* w_te = find_tensor(mod_prefix + ".weight");
        if (!w_te) return false;
        const auto* s_te = find_tensor(mod_prefix + ".scales");
        const auto* b_te = find_tensor(mod_prefix + ".biases");

        if (s_te && b_te) {
            // MLX affine quantized linear
            const bool is_3d = (w_te->shape.size() == 3);
            if (is_3d && !allow_3d) return false;
            if (!is_3d && w_te->shape.size() != 2) return false;
            ql.E = is_3d ? static_cast<int>(w_te->shape[0]) : 1;
            ql.N = static_cast<int>(w_te->shape[is_3d ? 1 : 0]);
            ql.packed_k_u32 = static_cast<int>(w_te->shape[is_3d ? 2 : 1]);
            ql.groups_per_row = static_cast<int>(s_te->shape[is_3d ? 2 : 1]);

            QuantSpec qs = out.cfg.quant_for_module(mod_prefix);
            ql.bits = qs.bits;
            ql.group_size = qs.group_size;
            ql.K = (ql.packed_k_u32 * 32) / ql.bits;
            if (ql.K / ql.group_size != ql.groups_per_row) {
                // Infer group_size directly from tensor shapes if config key prefix differed.
                if (ql.groups_per_row > 0 && (ql.K % ql.groups_per_row == 0)) {
                    ql.group_size = ql.K / ql.groups_per_row;
                }
            }
            ql.weight = static_cast<const uint32_t*>(copy_raw_to_metal(*w_te));
            ql.scales = static_cast<const bf16_t*>(copy_raw_to_metal(*s_te));
            ql.biases = static_cast<const bf16_t*>(copy_raw_to_metal(*b_te));
            return ql.valid();
        } else {
            // Unquantized BF16/F16/F32 linear
            const bool is_3d = (w_te->shape.size() == 3);
            if (is_3d && !allow_3d) return false;
            if (!is_3d && w_te->shape.size() != 2) return false;
            ql.E = is_3d ? static_cast<int>(w_te->shape[0]) : 1;
            ql.N = static_cast<int>(w_te->shape[is_3d ? 1 : 0]);
            ql.K = static_cast<int>(w_te->shape[is_3d ? 2 : 1]);
            ql.bits = 0;
            ql.group_size = 0;
            const size_t n = num_elems(*w_te);
            bf16_t* dst = static_cast<bf16_t*>(storage->slabs.alloc(n * sizeof(bf16_t)));
            if (!dst) return false;
            if (w_te->dtype == "BF16") {
                std::memcpy(dst, w_te->data, n * sizeof(bf16_t));
            } else {
                for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(read_elem_f32(*w_te, i));
            }
            ql.bf16_weight = dst;
            return ql.valid();
        }
    };

    // Load-time zero-overhead horizontal fusion of multiple 2D quantized linears sharing (K, bits, group_size).
    auto try_load_fused_linear = [&](const std::vector<std::string>& prefixes, QuantLinear& fused_out) -> bool {
        fused_out = QuantLinear{};
        if (prefixes.empty()) return false;
        struct Part {
            const TensorEntry* w = nullptr;
            const TensorEntry* s = nullptr;
            const TensorEntry* b = nullptr;
            int N = 0;
        };
        std::vector<Part> parts;
        parts.reserve(prefixes.size());
        int bits = -1, gs = -1, packed_k = -1, groups = -1, total_N = 0;
        size_t tot_w_bytes = 0, tot_s_bytes = 0, tot_b_bytes = 0;

        for (const auto& pfx : prefixes) {
            const auto* w_te = find_tensor(pfx + ".weight");
            const auto* s_te = find_tensor(pfx + ".scales");
            const auto* b_te = find_tensor(pfx + ".biases");
            if (!w_te || !s_te || !b_te || w_te->shape.size() != 2) return false;
            QuantSpec qs = out.cfg.quant_for_module(pfx);
            const int pk = static_cast<int>(w_te->shape[1]);
            const int gr = static_cast<int>(s_te->shape[1]);
            int gsz = qs.group_size;
            const int K = (pk * 32) / qs.bits;
            if (gr > 0 && (K % gr == 0) && (K / gsz != gr)) gsz = K / gr;
            if (bits < 0) {
                bits = qs.bits;
                gs = gsz;
                packed_k = pk;
                groups = gr;
            } else if (qs.bits != bits || gsz != gs || pk != packed_k || gr != groups) {
                return false;
            }
            Part pt{w_te, s_te, b_te, static_cast<int>(w_te->shape[0])};
            total_N += pt.N;
            tot_w_bytes += w_te->nbytes;
            tot_s_bytes += s_te->nbytes;
            tot_b_bytes += b_te->nbytes;
            parts.push_back(pt);
        }

        auto* w_dst = static_cast<uint8_t*>(storage->slabs.alloc(tot_w_bytes));
        auto* s_dst = static_cast<uint8_t*>(storage->slabs.alloc(tot_s_bytes));
        auto* b_dst = static_cast<uint8_t*>(storage->slabs.alloc(tot_b_bytes));
        if (!w_dst || !s_dst || !b_dst) return false;

        size_t wo = 0, so = 0, bo = 0;
        for (const auto& pt : parts) {
            enqueue_copy(w_dst + wo, pt.w->data, pt.w->nbytes);
            enqueue_copy(s_dst + so, pt.s->data, pt.s->nbytes);
            enqueue_copy(b_dst + bo, pt.b->data, pt.b->nbytes);
            wo += pt.w->nbytes;
            so += pt.s->nbytes;
            bo += pt.b->nbytes;
        }
        fused_out.E = 1;
        fused_out.N = total_N;
        fused_out.K = (packed_k * 32) / bits;
        fused_out.bits = bits;
        fused_out.group_size = gs;
        fused_out.packed_k_u32 = packed_k;
        fused_out.groups_per_row = groups;
        fused_out.weight = reinterpret_cast<const uint32_t*>(w_dst);
        fused_out.scales = reinterpret_cast<const bf16_t*>(s_dst);
        fused_out.biases = reinterpret_cast<const bf16_t*>(b_dst);
        return fused_out.valid();
    };

    auto enqueue_repack_q8_narrow = [&](QuantLinear& ql) {
        if (!do_repack || ql.E != 1 || ql.bits != 8 || ql.group_size != 64 || (ql.K % 64 != 0) || ql.N > 512) {
            return;
        }
        const int n_blks = (ql.N + 7) / 8;
        const int n_grp = ql.K / 64;
        const size_t w_bytes = static_cast<size_t>(n_blks) * n_grp * 32ULL * 16ULL;
        const size_t sb_bytes = static_cast<size_t>(n_blks) * n_grp * 4ULL * 8ULL;
        void* dw = storage->slabs.alloc(w_bytes);
        void* dsb = storage->slabs.alloc(sb_bytes);
        if (!dw || !dsb) return;
        ql.repack_w = dw;
        ql.repack_sb = dsb;
        repack_q8_jobs.push_back(RepackQ8Job{dw, dsb, ql.weight, ql.scales, ql.biases, ql.N, ql.K});
    };

    auto load_hc = [&](const std::string& pfx, HyperConnectionWeights& hc, bool with_inject) -> bool {
        hc.hc_norm_scale = load_f32_vec(pfx + ".hc_norm.weight", true, out.cfg.hc_hidden_size());
        if (!hc.hc_norm_scale) return false;
        if (!load_linear(pfx + ".input_mix_weight_up", hc.mix_up)) return false;
        if (with_inject) {
            if (!try_load_fused_linear({pfx + ".input_mix_weight_down", pfx + ".block_inject_weight"}, hc.down_and_inject)) {
                if (!load_linear(pfx + ".input_mix_weight_down", hc.mix_down)) return false;
                if (!load_linear(pfx + ".block_inject_weight", hc.block_inject)) return false;
                enqueue_repack_q8_narrow(hc.mix_down);
            } else {
                enqueue_repack_q8_narrow(hc.down_and_inject);
            }
        } else {
            if (!load_linear(pfx + ".input_mix_weight_down", hc.mix_down)) return false;
            enqueue_repack_q8_narrow(hc.mix_down);
        }
        return true;
    };

    auto load_decoder_layer = [&](const std::string& lpfx, bool is_linear, DecoderLayerWeights& lw) -> bool {
        lw = DecoderLayerWeights{};
        lw.is_linear = is_linear;
        if (!load_hc(lpfx + ".attn_hyper_connection", lw.attn_hc, true)) {
            if (err) *err = "failed to load " + lpfx + ".attn_hyper_connection";
            return false;
        }
        if (!load_hc(lpfx + ".mlp_hyper_connection", lw.mlp_hc, true)) {
            if (err) *err = "failed to load " + lpfx + ".mlp_hyper_connection";
            return false;
        }
        if (is_linear) {
            const std::string gp = lpfx + ".linear_attn";
            if (!try_load_fused_linear({gp + ".in_proj_qkv", gp + ".in_proj_z", gp + ".in_proj_a", gp + ".in_proj_b"},
                                       lw.gdn.in_proj_all)) {
                if (!load_linear(gp + ".in_proj_qkv", lw.gdn.in_proj_qkv) ||
                    !load_linear(gp + ".in_proj_z", lw.gdn.in_proj_z) ||
                    !load_linear(gp + ".in_proj_a", lw.gdn.in_proj_a) ||
                    !load_linear(gp + ".in_proj_b", lw.gdn.in_proj_b)) {
                    if (err) *err = "failed to load linear_attn projections at " + lpfx;
                    return false;
                }
            }
            if (!load_linear(gp + ".out_proj", lw.gdn.out_proj)) {
                if (err) *err = "failed to load linear_attn out_proj at " + lpfx;
                return false;
            }
            lw.gdn.conv1d_w = load_conv1d_bf16(gp + ".conv1d.weight", out.cfg.gdn_conv_dim(), out.cfg.linear_conv_kernel_dim);
            lw.gdn.A_log = load_f32_vec(gp + ".A_log", false, out.cfg.linear_num_value_heads);
            lw.gdn.dt_bias = load_f32_vec(gp + ".dt_bias", false, out.cfg.linear_num_value_heads);
            // Qwen4ExpRMSNormGated is direct-gamma (NOT zero-centered 1+w!).
            lw.gdn.norm_w = load_f32_vec(gp + ".norm.weight", false, out.cfg.linear_value_head_dim);
            if (!lw.gdn.conv1d_w || !lw.gdn.A_log || !lw.gdn.dt_bias || !lw.gdn.norm_w) {
                if (err) *err = "failed to load linear_attn state params at " + lpfx;
                return false;
            }
        } else {
            const std::string ap = lpfx + ".self_attn";
            if (!try_load_fused_linear({ap + ".q_proj", ap + ".k_proj", ap + ".v_proj", ap + ".indexer.index_qk_proj"},
                                       lw.qsa.qkv_idx_proj)) {
                if (!load_linear(ap + ".q_proj", lw.qsa.q_proj) ||
                    !load_linear(ap + ".k_proj", lw.qsa.k_proj) ||
                    !load_linear(ap + ".v_proj", lw.qsa.v_proj) ||
                    !load_linear(ap + ".indexer.index_qk_proj", lw.qsa.index_qk_proj)) {
                    if (err) *err = "failed to load self_attn projections at " + lpfx;
                    return false;
                }
            }
            if (!load_linear(ap + ".o_proj", lw.qsa.o_proj)) {
                if (err) *err = "failed to load self_attn o_proj at " + lpfx;
                return false;
            }
            lw.qsa.q_norm_scale = load_f32_vec(ap + ".q_norm.weight", true, out.cfg.head_dim);
            lw.qsa.k_norm_scale = load_f32_vec(ap + ".k_norm.weight", true, out.cfg.head_dim);
            lw.qsa.index_q_norm = load_f32_vec(ap + ".indexer.q_layernorm.weight", true, out.cfg.indexer_head_dim);
            lw.qsa.index_k_norm = load_f32_vec(ap + ".indexer.k_layernorm.weight", true, out.cfg.indexer_head_dim);
            if (!lw.qsa.q_norm_scale || !lw.qsa.k_norm_scale || !lw.qsa.index_q_norm || !lw.qsa.index_k_norm) {
                if (err) *err = "failed to load self_attn norms at " + lpfx;
                return false;
            }
        }

        const std::string mp = lpfx + ".mlp";
        if (!load_linear(mp + ".gate", lw.moe.gate) ||
            !load_linear(mp + ".switch_mlp.gate_proj", lw.moe.switch_gate, true) ||
            !load_linear(mp + ".switch_mlp.up_proj", lw.moe.switch_up, true) ||
            !load_linear(mp + ".switch_mlp.down_proj", lw.moe.switch_down, true) ||
            !load_linear(mp + ".shared_expert.down_proj", lw.moe.shared_down_proj) ||
            !load_linear(mp + ".shared_expert_gate", lw.moe.shared_expert_gate)) {
            if (err) *err = "failed to load mlp/MoE weights at " + lpfx;
            return false;
        }
        if (!try_load_fused_linear({mp + ".shared_expert.gate_proj", mp + ".shared_expert.up_proj"},
                                   lw.moe.shared_gate_up)) {
            if (!load_linear(mp + ".shared_expert.gate_proj", lw.moe.shared_gate_proj) ||
                !load_linear(mp + ".shared_expert.up_proj", lw.moe.shared_up_proj)) {
                if (err) *err = "failed to load shared_expert gate/up at " + lpfx;
                return false;
            }
        }
        return true;
    };

    // 1. Top-level embed_tokens, lm_head, final hyper_connection_mixer
    if (!load_linear("language_model.model.embed_tokens", out.embed_tokens)) {
        if (err) *err = "failed to load language_model.model.embed_tokens";
        return false;
    }
    if (!out.cfg.tie_word_embeddings) {
        if (!load_linear("language_model.lm_head", out.lm_head)) {
            if (err) *err = "failed to load language_model.lm_head";
            return false;
        }
    } else {
        out.lm_head = out.embed_tokens;
    }
    if (!load_hc("language_model.model.hyper_connection_mixer", out.final_mixer, false)) {
        if (err) *err = "failed to load language_model.model.hyper_connection_mixer";
        return false;
    }

    // 2. All 40 decoder layers
    out.layers.resize(out.cfg.num_hidden_layers);
    for (int i = 0; i < out.cfg.num_hidden_layers; ++i) {
        const std::string lpfx = "language_model.model.layers." + std::to_string(i);
        if (!load_decoder_layer(lpfx, out.cfg.is_linear_layer[i], out.layers[i])) {
            return false;
        }
        const int ple_idx = out.cfg.ple_index_for_layer(i);
        if (ple_idx >= 0) {
            out.layers[i].has_ple = true;
            const std::string pp = lpfx + ".ple";
            out.ple.present = true;
            out.ple.layer_idx = i;
            if (!load_linear(pp + ".key_proj", out.ple.key_proj) ||
                !load_linear(pp + ".value_proj", out.ple.value_proj)) {
                if (err) *err = "failed to load PLE key_proj/value_proj at " + pp;
                return false;
            }
            out.ple.norm_key_scale = load_f32_vec(pp + ".norm_key.weight", true, out.cfg.hc_hidden_size());
            out.ple.norm_query_scale = load_f32_vec(pp + ".norm_query.weight", true, out.cfg.hc_hidden_size());
            out.ple.norm_conv_scale = load_f32_vec(pp + ".norm_conv.weight", true, out.cfg.hc_hidden_size());
            out.ple.conv1d_w = load_conv1d_bf16(pp + ".conv1d.weight", out.cfg.hc_hidden_size(), out.cfg.ple_conv_kernel_size);
            if (!out.ple.norm_key_scale || !out.ple.norm_query_scale ||
                !out.ple.norm_conv_scale || !out.ple.conv1d_w) {
                if (err) *err = "failed to load PLE norms/conv1d at " + pp;
                return false;
            }

            // Load PLE N-gram hash params (from checkpoint if present, else deterministic formula).
            const std::string ep = pp + ".ple_embedding";
            if (const auto* te = find_tensor(ep + ".layer_multipliers"); te && te->dtype == "I64") {
                const size_t n = num_elems(*te);
                out.ple.layer_multipliers.resize(n);
                std::memcpy(out.ple.layer_multipliers.data(), te->data, n * sizeof(int64_t));
            } else {
                const int64_t max_long = (1LL << 62) - 1 + (1LL << 62);
                const int64_t mult_max = max_long / std::max(out.cfg.vocab_size, 1);
                const int64_t half_bound = std::max<int64_t>(1, mult_max / 2);
                const uint64_t base_seed = static_cast<uint64_t>(out.cfg.ple_seed) + 10007ULL * static_cast<uint64_t>(ple_idx);
                out.ple.layer_multipliers.resize(out.cfg.ngram_size);
                for (int idx = 0; idx < out.cfg.ngram_size; ++idx) {
                    uint64_t v = base_seed + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(idx + 1);
                    out.ple.layer_multipliers[idx] = 2 * static_cast<int64_t>(splitmix64(v) % static_cast<uint64_t>(half_bound)) + 1;
                }
            }
            if (const auto* te = find_tensor(ep + ".ngram_heads_vocab_sizes"); te && te->dtype == "I64") {
                const size_t n = num_elems(*te);
                out.ple.ngram_heads_vocab_sizes.resize(n);
                std::memcpy(out.ple.ngram_heads_vocab_sizes.data(), te->data, n * sizeof(int64_t));
            }
            if (const auto* te = find_tensor(ep + ".ngram_heads_offsets"); te && te->dtype == "I64") {
                const size_t n = num_elems(*te);
                out.ple.ngram_heads_offsets.resize(n);
                std::memcpy(out.ple.ngram_heads_offsets.data(), te->data, n * sizeof(int64_t));
            }
            if (out.ple.ngram_heads_vocab_sizes.empty() || out.ple.ngram_heads_offsets.empty()) {
                const int nh = out.cfg.ple_ngram_heads();
                out.ple.ngram_heads_vocab_sizes.resize(nh);
                out.ple.ngram_heads_offsets.resize(nh);
                int64_t tot = 0;
                for (int h = 0; h < nh; ++h) {
                    int64_t sz = find_nth_prime_after(out.cfg.ngram_vocab_size_base - 1, ple_idx * nh + h + 1);
                    out.ple.ngram_heads_vocab_sizes[h] = sz;
                    out.ple.ngram_heads_offsets[h] = tot;
                    tot += sz;
                }
            }
            if (const auto* ws = find_tensor(ep + ".ngram_embedding.weight_scale")) {
                out.ple.weight_scale = read_elem_f32(*ws, 0);
            }

            // Bind all 128 PLE N-gram shards (mmap-backed or resident GPU slab).
            const int n_parts = out.cfg.split_ngram_parts;
            out.ple.shards.resize(n_parts);
            int64_t cur_row = 0;
            size_t total_ple_w_bytes = 0;
            size_t total_ple_s_bytes = 0;
            for (int s = 0; s < n_parts; ++s) {
                std::string sp = ep + ".ngram_embedding.shards." + std::to_string(s);
                const auto* w_te = find_tensor(sp + ".weight");
                if (!w_te) {
                    sp = ep + ".ngram_embedding.shard_" + std::to_string(s);
                    w_te = find_tensor(sp + ".weight");
                }
                const auto* s_te = find_tensor(sp + ".scales");
                const auto* b_te = find_tensor(sp + ".biases");
                if (!w_te || !s_te || !b_te || w_te->shape.size() != 2) {
                    if (err) *err = "missing PLE shard " + std::to_string(s);
                    return false;
                }
                if (s == 0) {
                    QuantSpec qs = out.cfg.quant_for_module(sp);
                    out.ple.bits = qs.bits;
                    out.ple.group_size = qs.group_size;
                    out.ple.packed_k_u32 = static_cast<int>(w_te->shape[1]);
                    out.ple.groups_per_row = static_cast<int>(s_te->shape[1]);
                    out.ple.head_dim = (out.ple.packed_k_u32 * 32) / out.ple.bits;
                }
                PleShardRef ref{};
                ref.row_start = cur_row;
                ref.num_rows = w_te->shape[0];
                cur_row += ref.num_rows;
                total_ple_w_bytes += w_te->nbytes;
                total_ple_s_bytes += s_te->nbytes;

                if (ple_mode == PleMode::kMmap) {
                    ref.weight = reinterpret_cast<const uint32_t*>(w_te->data);
                    ref.scales = reinterpret_cast<const bf16_t*>(s_te->data);
                    ref.biases = reinterpret_cast<const bf16_t*>(b_te->data);
                    out.mmap_ple_bytes += w_te->nbytes + s_te->nbytes + b_te->nbytes;
                }
                out.ple.shards[s] = ref;
            }
            out.ple.total_rows = cur_row;

            if (ple_mode == PleMode::kMmap) {
                const int nh = out.cfg.ple_ngram_heads();
                storage->ple_caches.resize(nh);
                for (int h = 0; h < nh; ++h) {
                    storage->ple_caches[h] = std::make_unique<PleHeadCache>();
                    storage->ple_caches[h]->init(out.ple.head_dim);
                }
            }

            if (ple_mode == PleMode::kResident) {
                auto* w_all = static_cast<uint8_t*>(storage->slabs.alloc(total_ple_w_bytes));
                auto* s_all = static_cast<uint8_t*>(storage->slabs.alloc(total_ple_s_bytes));
                auto* b_all = static_cast<uint8_t*>(storage->slabs.alloc(total_ple_s_bytes));
                if (!w_all || !s_all || !b_all) {
                    if (err) *err = "OOM allocating resident PLE Metal buffers";
                    return false;
                }
                out.ple.resident_weight = reinterpret_cast<const uint32_t*>(w_all);
                out.ple.resident_scales = reinterpret_cast<const bf16_t*>(s_all);
                out.ple.resident_biases = reinterpret_cast<const bf16_t*>(b_all);
                size_t w_off = 0, s_off = 0;
                for (int s = 0; s < n_parts; ++s) {
                    std::string sp = ep + ".ngram_embedding.shards." + std::to_string(s);
                    const auto* w_te = find_tensor(sp + ".weight");
                    if (!w_te) {
                        sp = ep + ".ngram_embedding.shard_" + std::to_string(s);
                        w_te = find_tensor(sp + ".weight");
                    }
                    const auto* s_te = find_tensor(sp + ".scales");
                    const auto* b_te = find_tensor(sp + ".biases");
                    enqueue_copy(w_all + w_off, w_te->data, w_te->nbytes);
                    enqueue_copy(s_all + s_off, s_te->data, s_te->nbytes);
                    enqueue_copy(b_all + s_off, b_te->data, b_te->nbytes);
                    out.ple.shards[s].weight = reinterpret_cast<const uint32_t*>(w_all + w_off);
                    out.ple.shards[s].scales = reinterpret_cast<const bf16_t*>(s_all + s_off);
                    out.ple.shards[s].biases = reinterpret_cast<const bf16_t*>(b_all + s_off);
                    w_off += w_te->nbytes;
                    s_off += s_te->nbytes;
                }
            }
        }
    }

    // 3. Optional embedded Lightning MTP head
    if (load_mtp && out.cfg.has_mtp && find_tensor("mtp.fc_embedding.weight")) {
        out.mtp.pre_fc_norm_embedding = load_f32_vec("mtp.pre_fc_norm_embedding.weight", true, out.cfg.hidden_size);
        out.mtp.pre_fc_norm_hidden = load_f32_vec("mtp.pre_fc_norm_hidden.weight", true, out.cfg.hc_hidden_size());
        if (out.mtp.pre_fc_norm_embedding && out.mtp.pre_fc_norm_hidden &&
            load_linear("mtp.fc_embedding", out.mtp.fc_embedding) &&
            load_linear("mtp.fc_hidden", out.mtp.fc_hidden) &&
            load_decoder_layer("mtp.layers.0", false, out.mtp.layer0) &&
            load_hc("mtp.hyper_connection_mixer", out.mtp.final_mixer, false)) {
            out.mtp.present = true;
        } else {
            if (err) *err = "partial/corrupt MTP weights in checkpoint";
            return false;
        }
    }

    // Execute all slab copies in parallel across all Apple Silicon P-cores.
    if (!copy_jobs.empty()) {
        const CopyJob* jobs_ptr = copy_jobs.data();
        dispatch_apply(copy_jobs.size(),
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t idx) {
                           const auto& j = jobs_ptr[idx];
                           std::memcpy(j.dst, j.src, j.nbytes);
                       });
    }
    // Execute Pass 5 load-time repacking jobs in parallel across all P-cores (while mmaps are live!).
    if (!repack_q8_jobs.empty()) {
        const RepackQ8Job* jobs_ptr = repack_q8_jobs.data();
        dispatch_apply(repack_q8_jobs.size(),
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t idx) {
                           const auto& j = jobs_ptr[idx];
                           repack_q8_g64_cpu(j.dst_w, j.dst_sb, j.src_w, j.src_s, j.src_b, j.N, j.K);
                       });
    }
    if (!repack_q4_gu_jobs.empty()) {
        const RepackQ4GuJob* jobs_ptr = repack_q4_gu_jobs.data();
        dispatch_apply(repack_q4_gu_jobs.size(),
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t idx) {
                           const auto& j = jobs_ptr[idx];
                           const size_t nb = size_t(j.N / 8);
                           const size_t ng = size_t(j.K / 64);
                           const size_t pk_e = size_t(j.N) * size_t(j.K / 8);
                           const size_t sb_e = size_t(j.N) * ng;
                           auto* dw = static_cast<uint8_t*>(j.dst_gu) + size_t(j.e_start) * nb * ng * 32ULL * 16ULL;
                           auto* dsb = static_cast<uint8_t*>(j.dst_sb) + size_t(j.e_start) * nb * ng * 4ULL * 2ULL * 8ULL;
                           repack_q4_g64_gu_cpu(dw, dsb,
                                                j.gw_src + size_t(j.e_start) * pk_e,
                                                j.gs_src + size_t(j.e_start) * sb_e,
                                                j.gb_src + size_t(j.e_start) * sb_e,
                                                j.uw_src + size_t(j.e_start) * pk_e,
                                                j.us_src + size_t(j.e_start) * sb_e,
                                                j.ub_src + size_t(j.e_start) * sb_e,
                                                j.e_count, j.N, j.K);
                       });
    }
    if (!repack_q4_single_jobs.empty()) {
        const RepackQ4SingleJob* jobs_ptr = repack_q4_single_jobs.data();
        dispatch_apply(repack_q4_single_jobs.size(),
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t idx) {
                           const auto& j = jobs_ptr[idx];
                           const size_t nb = size_t(j.N / 8);
                           const size_t ng = size_t(j.K / 64);
                           const size_t pk_e = size_t(j.N) * size_t(j.K / 8);
                           const size_t sb_e = size_t(j.N) * ng;
                           auto* dw = static_cast<uint8_t*>(j.dst_w) + size_t(j.e_start) * nb * ng * 32ULL * 8ULL;
                           auto* dsb = static_cast<uint8_t*>(j.dst_sb) + size_t(j.e_start) * nb * ng * 4ULL * 8ULL;
                           repack_q4_g64_single_cpu(dw, dsb,
                                                    j.w_src + size_t(j.e_start) * pk_e,
                                                    j.s_src + size_t(j.e_start) * sb_e,
                                                    j.b_src + size_t(j.e_start) * sb_e,
                                                    j.e_count, j.N, j.K);
                       });
    }

    out.resident_metal_bytes = storage->slabs.total_allocated;
    // Release every safetensors mmap that is NOT backing mmap PLE shards!
    if (ple_mode == PleMode::kResident) {
        storage->mmaps.clear();
    } else if (out.ple.present) {
        std::vector<MappedFile> kept;
        kept.reserve(storage->mmaps.size());
        for (auto& mf : storage->mmaps) {
            const uintptr_t lo = reinterpret_cast<uintptr_t>(mf.base);
            const uintptr_t hi = lo + mf.size;
            bool needed_for_ple = false;
            for (const auto& sh : out.ple.shards) {
                const uintptr_t p = reinterpret_cast<uintptr_t>(sh.weight);
                if (p >= lo && p < hi) {
                    needed_for_ple = true;
                    break;
                }
            }
            if (needed_for_ple) {
                kept.push_back(std::move(mf));
            } else {
                // Advise kernel to drop file pages immediately so macOS RAM stays free for Metal!
                (void)madvise(mf.base, mf.size, MADV_DONTNEED);
            }
        }
        storage->mmaps = std::move(kept);
    } else {
        storage->mmaps.clear();
    }
    out.storage = std::move(storage);
    return true;
}

static inline uint16_t f32_to_fp16_bits(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

void repack_q8_g64_cpu(void* dst_w_u4, void* dst_sb_h4,
                       const uint32_t* src_w, const bf16_t* src_s, const bf16_t* src_b,
                       int N, int K) {
    const int n_blks = (N + 7) / 8;
    const int n_grp = K / 64;
    const auto* w_bytes = reinterpret_cast<const uint8_t*>(src_w);
    auto* out_w = static_cast<uint8_t*>(dst_w_u4);
    auto* out_sb = static_cast<uint16_t*>(dst_sb_h4);

    for (int nb = 0; nb < n_blks; ++nb) {
        for (int g = 0; g < n_grp; ++g) {
            const size_t tile_idx = static_cast<size_t>(nb) * n_grp + g;
            // Pack 4 half4 scale/bias entries (c_pair = 0..3 -> c0 = 0,2,4,6)
            for (int cp = 0; cp < 4; ++cp) {
                const int n0 = nb * 8 + cp * 2;
                const int n1 = n0 + 1;
                uint16_t* dst = out_sb + (tile_idx * 4ULL + cp) * 4ULL;
                dst[0] = (n0 < N) ? f32_to_fp16_bits(bf16_to_f32(src_s[static_cast<size_t>(n0) * n_grp + g])) : 0;
                dst[1] = (n1 < N) ? f32_to_fp16_bits(bf16_to_f32(src_s[static_cast<size_t>(n1) * n_grp + g])) : 0;
                dst[2] = (n0 < N) ? f32_to_fp16_bits(bf16_to_f32(src_b[static_cast<size_t>(n0) * n_grp + g])) : 0;
                dst[3] = (n1 < N) ? f32_to_fp16_bits(bf16_to_f32(src_b[static_cast<size_t>(n1) * n_grp + g])) : 0;
            }
            // Pack 32 lanes x 16 bytes (Apple9 8x8 exact lane map)
            for (int lane = 0; lane < 32; ++lane) {
                const int r = ((lane >> 4) << 2) | ((lane >> 1) & 3);
                const int c0 = (((lane >> 3) & 1) << 2) | ((lane & 1) << 1);
                const int n0 = nb * 8 + c0;
                const int n1 = n0 + 1;
                uint8_t* dst = out_w + (tile_idx * 32ULL + lane) * 16ULL;
                const uint8_t* row0 = (n0 < N) ? (w_bytes + static_cast<size_t>(n0) * K + g * 64 + r) : nullptr;
                const uint8_t* row1 = (n1 < N) ? (w_bytes + static_cast<size_t>(n1) * K + g * 64 + r) : nullptr;
                for (int kk = 0; kk < 8; ++kk) {
                    dst[2 * kk + 0] = row0 ? row0[kk * 8] : 0;
                    dst[2 * kk + 1] = row1 ? row1[kk * 8] : 0;
                }
            }
        }
    }
}

void repack_q4_g64_gu_cpu(void* dst_gu_u4, void* dst_sb_h4,
                          const uint32_t* gw_src, const bf16_t* gs_src, const bf16_t* gb_src,
                          const uint32_t* uw_src, const bf16_t* us_src, const bf16_t* ub_src,
                          int E, int N, int K) {
    const int n_blks = N / 8;
    const int n_grp = K / 64;
    const int row_bytes = K / 2;
    const auto* gw_b = reinterpret_cast<const uint8_t*>(gw_src);
    const auto* uw_b = reinterpret_cast<const uint8_t*>(uw_src);
    auto* out_w = static_cast<uint8_t*>(dst_gu_u4);
    auto* out_sb = static_cast<uint16_t*>(dst_sb_h4);

    for (int e = 0; e < E; ++e) {
        const size_t e_row0 = static_cast<size_t>(e) * N;
        for (int nb = 0; nb < n_blks; ++nb) {
            for (int g = 0; g < n_grp; ++g) {
                const size_t tile_idx = (static_cast<size_t>(e) * n_blks + nb) * n_grp + g;
                for (int cp = 0; cp < 4; ++cp) {
                    const size_t r0 = e_row0 + nb * 8 + cp * 2;
                    const size_t r1 = r0 + 1;
                    uint16_t* dst = out_sb + ((tile_idx * 4ULL + cp) * 2ULL) * 4ULL;
                    dst[0] = f32_to_fp16_bits(bf16_to_f32(gs_src[r0 * n_grp + g]));
                    dst[1] = f32_to_fp16_bits(bf16_to_f32(gs_src[r1 * n_grp + g]));
                    dst[2] = f32_to_fp16_bits(bf16_to_f32(gb_src[r0 * n_grp + g]));
                    dst[3] = f32_to_fp16_bits(bf16_to_f32(gb_src[r1 * n_grp + g]));
                    dst[4] = f32_to_fp16_bits(bf16_to_f32(us_src[r0 * n_grp + g]));
                    dst[5] = f32_to_fp16_bits(bf16_to_f32(us_src[r1 * n_grp + g]));
                    dst[6] = f32_to_fp16_bits(bf16_to_f32(ub_src[r0 * n_grp + g]));
                    dst[7] = f32_to_fp16_bits(bf16_to_f32(ub_src[r1 * n_grp + g]));
                }
                for (int lane = 0; lane < 32; ++lane) {
                    const int r = ((lane >> 4) << 2) | ((lane >> 1) & 3);
                    const int c0 = (((lane >> 3) & 1) << 2) | ((lane & 1) << 1);
                    const size_t r0 = e_row0 + nb * 8 + c0;
                    const size_t r1 = r0 + 1;
                    const int sh = (r & 1) * 4;
                    const int b_off = g * 32 + (r >> 1);
                    const uint8_t* gr0 = gw_b + r0 * row_bytes + b_off;
                    const uint8_t* gr1 = gw_b + r1 * row_bytes + b_off;
                    const uint8_t* ur0 = uw_b + r0 * row_bytes + b_off;
                    const uint8_t* ur1 = uw_b + r1 * row_bytes + b_off;
                    uint8_t* dst = out_w + (tile_idx * 32ULL + lane) * 16ULL;
                    for (int kk = 0; kk < 8; ++kk) {
                        const uint8_t g0 = (gr0[kk * 4] >> sh) & 0xFu;
                        const uint8_t g1 = (gr1[kk * 4] >> sh) & 0xFu;
                        const uint8_t u0 = (ur0[kk * 4] >> sh) & 0xFu;
                        const uint8_t u1 = (ur1[kk * 4] >> sh) & 0xFu;
                        dst[kk] = static_cast<uint8_t>(g0 | (g1 << 4));
                        dst[8 + kk] = static_cast<uint8_t>(u0 | (u1 << 4));
                    }
                }
            }
        }
    }
}

void repack_q4_g64_single_cpu(void* dst_w_u2, void* dst_sb_h4,
                              const uint32_t* w_src, const bf16_t* s_src, const bf16_t* b_src,
                              int E, int N, int K) {
    const int n_blks = N / 8;
    const int n_grp = K / 64;
    const int row_bytes = K / 2;
    const auto* w_b = reinterpret_cast<const uint8_t*>(w_src);
    auto* out_w = static_cast<uint8_t*>(dst_w_u2);
    auto* out_sb = static_cast<uint16_t*>(dst_sb_h4);

    for (int e = 0; e < E; ++e) {
        const size_t e_row0 = static_cast<size_t>(e) * N;
        for (int nb = 0; nb < n_blks; ++nb) {
            for (int g = 0; g < n_grp; ++g) {
                const size_t tile_idx = (static_cast<size_t>(e) * n_blks + nb) * n_grp + g;
                for (int cp = 0; cp < 4; ++cp) {
                    const size_t r0 = e_row0 + nb * 8 + cp * 2;
                    const size_t r1 = r0 + 1;
                    uint16_t* dst = out_sb + (tile_idx * 4ULL + cp) * 4ULL;
                    dst[0] = f32_to_fp16_bits(bf16_to_f32(s_src[r0 * n_grp + g]));
                    dst[1] = f32_to_fp16_bits(bf16_to_f32(s_src[r1 * n_grp + g]));
                    dst[2] = f32_to_fp16_bits(bf16_to_f32(b_src[r0 * n_grp + g]));
                    dst[3] = f32_to_fp16_bits(bf16_to_f32(b_src[r1 * n_grp + g]));
                }
                for (int lane = 0; lane < 32; ++lane) {
                    const int r = ((lane >> 4) << 2) | ((lane >> 1) & 3);
                    const int c0 = (((lane >> 3) & 1) << 2) | ((lane & 1) << 1);
                    const size_t r0 = e_row0 + nb * 8 + c0;
                    const size_t r1 = r0 + 1;
                    const int sh = (r & 1) * 4;
                    const int b_off = g * 32 + (r >> 1);
                    const uint8_t* wr0 = w_b + r0 * row_bytes + b_off;
                    const uint8_t* wr1 = w_b + r1 * row_bytes + b_off;
                    uint8_t* dst = out_w + (tile_idx * 32ULL + lane) * 8ULL;
                    for (int kk = 0; kk < 8; ++kk) {
                        const uint8_t d0 = (wr0[kk * 4] >> sh) & 0xFu;
                        const uint8_t d1 = (wr1[kk * 4] >> sh) & 0xFu;
                        dst[kk] = static_cast<uint8_t>(d0 | (d1 << 4));
                    }
                }
            }
        }
    }
}

}  // namespace qwen4
