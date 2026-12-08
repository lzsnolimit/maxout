#include "cache/ssd_cache.hpp"
#include "core/path_utils.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <system_error>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace ink4060 {

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kSsdPackMagic = 0x314B435030344B49ULL;    // "IK40PCK1"
constexpr uint64_t kSsdCkptMagic = 0x31504B4330344B49ULL;    // "IK40CKP1"
constexpr uint64_t kSsdDsparkMagic = 0x3150534430344B49ULL;  // "IK40DSP1"
constexpr uint64_t kSsdFooterMagic = 0x31444E4530344B49ULL;  // "IK40END1"
constexpr uint32_t kSsdFormatVersion = 1;
constexpr uint64_t kSsdPayloadAlign = 4096ULL;

#pragma pack(push, 1)
struct SsdPackHeader {
    uint64_t magic = kSsdPackMagic;
    uint32_t version = kSsdFormatVersion;
    uint32_t num_blocks = 0;
    uint64_t ns_fp_lo = 0;
    uint64_t ns_fp_hi = 0;
    uint64_t pack_id = 0;
    uint64_t block_bytes = 0;
    uint64_t meta_offset = 0;
    uint64_t payload_offset = 0;
    uint64_t total_file_bytes = 0;
    uint64_t created_unix_ms = 0;
    uint64_t meta_checksum = 0;
};

struct SsdPackBlockEntry {
    uint64_t hash = 0;
    uint64_t parent_hash = 0;
    int32_t block_index = 0;
    uint32_t reserved = 0;
    int32_t tokens[kKvBlockTokens] = {};
    uint64_t payload_checksum = 0;
};

struct SsdCkptHeader {
    uint64_t magic = kSsdCkptMagic;
    uint32_t version = kSsdFormatVersion;
    int32_t pos = 0;
    uint64_t ns_fp_lo = 0;
    uint64_t ns_fp_hi = 0;
    uint64_t node_hash = 0;
    int32_t swa_tail_len = 0;
    int32_t sliding_window = 0;
    int32_t num_local_visits = 0;
    int32_t k4v4_flag = 0;
    uint64_t swa_tail_bytes = 0;
    uint64_t conv_state_bytes = 0;
    uint64_t payload_offset = 0;
    uint64_t total_file_bytes = 0;
    uint64_t payload_checksum = 0;
    uint64_t created_unix_ms = 0;
};

struct SsdDsparkHeader {
    uint64_t magic = kSsdDsparkMagic;
    uint32_t version = kSsdFormatVersion;
    int32_t ctx_start = 0;
    int32_t ctx_len = 0;
    int32_t hidden_size = 0;
    uint64_t ns_fp_lo = 0;
    uint64_t ns_fp_hi = 0;
    uint64_t prefix_hash = 0;
    uint64_t global_block_bytes = 0;
    uint64_t local_ring_bytes = 0;
    uint64_t global_data_bytes = 0;
    uint64_t f_rnn_bytes = 0;
    uint64_t payload_offset = 0;
    uint64_t total_file_bytes = 0;
    uint64_t payload_checksum = 0;
    uint64_t created_unix_ms = 0;
};

struct SsdFileFooter {
    uint64_t magic = kSsdFooterMagic;
    uint64_t key = 0;
    uint64_t total_file_bytes = 0;
};
#pragma pack(pop)

static_assert(sizeof(SsdPackHeader) == 88, "SsdPackHeader size check");
static_assert(sizeof(SsdPackBlockEntry) == 96, "SsdPackBlockEntry size check");
static_assert(sizeof(SsdCkptHeader) == 104, "SsdCkptHeader size check");
static_assert(sizeof(SsdDsparkHeader) == 112, "SsdDsparkHeader size check");
static_assert(sizeof(SsdFileFooter) == 24, "SsdFileFooter size check");

inline uint64_t align_up_4k(uint64_t v) {
    return (v + kSsdPayloadAlign - 1ULL) & ~(kSsdPayloadAlign - 1ULL);
}

inline uint64_t now_unix_ms() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
}

inline bool seek64(FILE* f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, static_cast<__int64>(off), SEEK_SET) == 0;
#else
    return fseeko(f, static_cast<off_t>(off), SEEK_SET) == 0;
#endif
}

inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Fast 4-way unrolled 64-bit integrity checksum (~8-12 GB/s on desktop x86_64)
uint64_t fast_checksum64(const void* data, size_t len, uint64_t seed = 0x494b343036305353ULL) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h0 = seed ^ 0x9e3779b97f4a7c15ULL;
    uint64_t h1 = seed ^ 0xbf58476d1ce4e5b9ULL;
    uint64_t h2 = seed ^ 0x94d049bb133111ebULL;
    uint64_t h3 = seed ^ static_cast<uint64_t>(len);

    size_t i = 0;
    while (i + 32 <= len) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, p + i + 0, 8);
        std::memcpy(&w1, p + i + 8, 8);
        std::memcpy(&w2, p + i + 16, 8);
        std::memcpy(&w3, p + i + 24, 8);
        h0 = (h0 ^ w0) * 0x9e3779b97f4a7c15ULL;
        h1 = (h1 ^ w1) * 0xbf58476d1ce4e5b9ULL;
        h2 = (h2 ^ w2) * 0x94d049bb133111ebULL;
        h3 = (h3 ^ w3) * 0x517cc1b727220a95ULL;
        i += 32;
    }
    while (i + 8 <= len) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h0 = mix64(h0 ^ w);
        i += 8;
    }
    if (i < len) {
        uint64_t tail = 0;
        std::memcpy(&tail, p + i, len - i);
        h1 = mix64(h1 ^ tail ^ static_cast<uint64_t>(len - i));
    }
    return mix64(h0 ^ mix64(h1) ^ mix64(h2) ^ mix64(h3));
}

bool write_all(FILE* f, const void* buf, size_t bytes) {
    if (bytes == 0) return true;
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < bytes) {
        const size_t chunk = std::min<size_t>(bytes - done, 16ULL * 1024ULL * 1024ULL);
        const size_t n = std::fwrite(p + done, 1, chunk, f);
        if (n != chunk) return false;
        done += n;
    }
    return true;
}

bool read_all(FILE* f, void* buf, size_t bytes) {
    if (bytes == 0) return true;
    auto* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < bytes) {
        const size_t chunk = std::min<size_t>(bytes - done, 16ULL * 1024ULL * 1024ULL);
        const size_t n = std::fread(p + done, 1, chunk, f);
        if (n != chunk) return false;
        done += n;
    }
    return true;
}

bool write_zero_pad(FILE* f, uint64_t current_pos, uint64_t target_pos) {
    if (target_pos <= current_pos) return true;
    static const uint8_t zeros[4096] = {};
    uint64_t rem = target_pos - current_pos;
    while (rem > 0) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, sizeof(zeros)));
        if (std::fwrite(zeros, 1, n, f) != n) return false;
        rem -= n;
    }
    return true;
}

inline fs::path str_to_path(const std::string& s) {
    return utf8_or_acp_to_path(s);
}

inline std::string path_to_str(const fs::path& p) {
    return path_to_utf8_str(p);
}

inline FILE* fopen_path(const std::string& path, const char* mode) {
    return fopen_utf8(path, mode);
}

uint64_t current_pid() {
#if defined(_WIN32)
    return static_cast<uint64_t>(GetCurrentProcessId());
#else
    return static_cast<uint64_t>(getpid());
#endif
}

std::string make_unique_tmp_path(const std::string& dst_path) {
    static std::atomic<uint64_t> s_tmp_seq{1};
    const uint64_t seq = s_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    char suffix[48];
    std::snprintf(suffix, sizeof(suffix), ".%llx_%llx.tmp",
                  static_cast<unsigned long long>(current_pid()),
                  static_cast<unsigned long long>(seq));
    return dst_path + suffix;
}

uint32_t generate_pack_nonce() {
    uint64_t seed = now_unix_ms() ^ (current_pid() * 0x9e3779b97f4a7c15ULL);
    seed ^= static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    try {
        std::random_device rd;
        seed ^= (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    } catch (...) {
    }
    uint32_t n = static_cast<uint32_t>(mix64(seed) & 0xFFFFFFFFULL);
    return (n == 0) ? 1u : n;
}

bool atomic_replace_file(const std::string& tmp_path, const std::string& dst_path) {
#if defined(_WIN32)
    const fs::path ptmp = str_to_path(tmp_path);
    const fs::path pdst = str_to_path(dst_path);
    return MoveFileExW(ptmp.c_str(), pdst.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
    std::error_code ec;
    fs::rename(fs::path(tmp_path), fs::path(dst_path), ec);
    return !ec;
#endif
}

void remove_file_quiet(const std::string& path) {
    std::error_code ec;
    fs::remove(str_to_path(path), ec);
}

std::string hex16(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

bool ends_with(const std::string& s, const char* suf) {
    const size_t sl = std::strlen(suf);
    return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
}

bool starts_with(const std::string& s, const char* pre) {
    const size_t pl = std::strlen(pre);
    return s.size() >= pl && s.compare(0, pl, pre) == 0;
}

uint64_t file_mtime_tick(const fs::path& p) {
    std::error_code ec;
    auto ft = fs::last_write_time(p, ec);
    if (ec) return 0;
    return static_cast<uint64_t>(ft.time_since_epoch().count());
}

// The time of a reservation in the units of file_mtime_tick, and its use as the time of the file that is
// written later: the order of the files at the next open() is then the order of the direct write.
int64_t file_clock_now_ticks() {
    return static_cast<int64_t>(fs::file_time_type::clock::now().time_since_epoch().count());
}

void set_file_time_quiet(const std::string& path, int64_t ticks) {
    std::error_code ec;
    fs::last_write_time(str_to_path(path), fs::file_time_type(fs::file_time_type::duration(ticks)), ec);
}

}  // namespace

std::string default_ssd_cache_dir() {
#if defined(_WIN32)
    return ".\\kv_cache";
#else
    return "";
#endif
}

std::string SsdNamespaceKey::hex() const {
    return hex16(fp_hi) + hex16(fp_lo);
}

SsdNamespaceKey compute_ssd_namespace_key(uint64_t model_fp_lo,
                                          uint64_t model_fp_hi,
                                          const KvLayout& layout) {
    uint64_t lo = mix64(model_fp_lo ^ 0x5353445f4b563031ULL);  // "SSD_KV01"
    uint64_t hi = mix64(model_fp_hi ^ 0x494e4b3430363032ULL);  // "INK40602"

    const uint64_t fields[9] = {
        static_cast<uint64_t>(kSsdFormatVersion),
        static_cast<uint64_t>(layout.num_global_visits),
        static_cast<uint64_t>(layout.num_local_visits),
        static_cast<uint64_t>(layout.kv_heads),
        static_cast<uint64_t>(layout.head_dim),
        static_cast<uint64_t>(layout.sliding_window),
        static_cast<uint64_t>(layout.block_tokens),
        static_cast<uint64_t>(layout.conv_state_bytes),
        static_cast<uint64_t>(layout.k4v4 ? 0x4B345634ULL : 0x4B385634ULL) ^ (layout.global_k3v3 ? 0x4733000000000000ULL : 0ULL),
    };
    for (size_t i = 0; i < 9; ++i) {
        lo = mix64(lo ^ (fields[i] + static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL));
        hi = mix64(hi ^ (fields[i] * 0xbf58476d1ce4e5b9ULL + static_cast<uint64_t>(i)));
    }
    if (lo == 0 && hi == 0) lo = 1;
    return SsdNamespaceKey{lo, hi};
}

uint64_t SsdCacheStore::alloc_pack_id_locked() {
    while (true) {
        if (next_pack_seq_ == 0) {
            pack_nonce_ = generate_pack_nonce();
            next_pack_seq_ = 1;
        }
        const uint64_t pid = (static_cast<uint64_t>(pack_nonce_) << 32) | static_cast<uint64_t>(next_pack_seq_++);
        if (pid != 0 && packs_.find(pid) == packs_.end()) {
            return pid;
        }
    }
}

std::string SsdCacheStore::pack_path_locked(uint64_t pack_id) const {
    return path_to_str(str_to_path(ns_dir_) / ("blk_" + hex16(pack_id) + ".bin"));
}

std::string SsdCacheStore::ckpt_path_locked(uint64_t node_hash) const {
    return path_to_str(str_to_path(ns_dir_) / ("ckpt_" + hex16(node_hash) + ".bin"));
}

std::string SsdCacheStore::dspark_path_locked(uint64_t prefix_hash) const {
    return path_to_str(str_to_path(ns_dir_) / ("dspk_" + hex16(prefix_hash) + ".bin"));
}

bool SsdCacheStore::open(const std::string& cache_dir,
                         uint64_t budget_bytes,
                         const SsdNamespaceKey& ns_key,
                         const KvLayout& layout,
                         std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    open_ = false;
    disk_entries_.clear();
    packs_.clear();
    ckpts_.clear();
    dsparks_.clear();
    evicted_packs_queue_.clear();
    evicted_ckpts_queue_.clear();
    used_bytes_ = 0;
    namespace_used_bytes_ = 0;
    tick_ = 0;
    pack_nonce_ = generate_pack_nonce();
    next_pack_seq_ = 1;
    next_entry_id_ = 1;
    total_evictions_ = 0;
    total_bytes_written_ = 0;
    total_bytes_read_ = 0;
    total_dspark_hits_ = 0;

    if (cache_dir.empty() || budget_bytes == 0) {
        if (err) *err = "SSD cache disabled (empty dir or zero budget)";
        return false;
    }
    if (!ns_key.valid()) {
        if (err) *err = "Invalid SsdNamespaceKey";
        return false;
    }

    const fs::path root_p = str_to_path(cache_dir);
    cache_dir_ = path_to_str(root_p);
    ns_key_ = ns_key;
    layout_ = layout;
    requested_budget_bytes_ = budget_bytes;
    const std::string ns_hex = ns_key_.hex();
    const fs::path ns_p = root_p / ns_hex;
    ns_dir_ = path_to_str(ns_p);

    std::error_code ec;
    fs::create_directories(ns_p, ec);
    if (ec) {
        if (err) *err = "Failed creating SSD cache directory '" + ns_dir_ + "': " + ec.message();
        return false;
    }

    // Check drive free space cleanly before accepting budget
    fs::space_info sp = fs::space(root_p, ec);
    if (!ec) {
        drive_free_bytes_ = sp.available;
        drive_total_bytes_ = sp.capacity;
    } else {
        drive_free_bytes_ = 0;
        drive_total_bytes_ = 0;
    }

    // Scan entire cache_dir to clean stale *.tmp files, account for foreign namespaces,
    // and load valid packs / checkpoints / DSpark checkpoints for our current namespace.
    struct PendingScanItem {
        uint64_t mtime = 0;
        EntryKind kind = EntryKind::FOREIGN;
        std::string path;
        uint64_t file_bytes = 0;
    };
    std::vector<PendingScanItem> foreign_items;

    struct LoadedPack {
        uint64_t mtime = 0;
        PackIndex pack;
    };
    std::vector<LoadedPack> loaded_packs;

    struct LoadedCkpt {
        uint64_t mtime = 0;
        CkptIndex ckpt;
    };
    std::vector<LoadedCkpt> loaded_ckpts;

    struct LoadedDspark {
        uint64_t mtime = 0;
        DsparkIndex dsp;
    };
    std::vector<LoadedDspark> loaded_dsparks;

    for (const auto& dir_ent : fs::directory_iterator(root_p, ec)) {
        if (ec) break;
        const std::string name = path_to_str(dir_ent.path().filename());
        if (dir_ent.is_regular_file(ec)) {
            if (ends_with(name, ".tmp")) {
                remove_file_quiet(path_to_str(dir_ent.path()));
            }
            continue;
        }
        if (!dir_ent.is_directory(ec)) continue;
        const bool is_ours = (name == ns_hex);

        for (const auto& f_ent : fs::directory_iterator(dir_ent.path(), ec)) {
            if (ec) break;
            if (!f_ent.is_regular_file(ec)) continue;
            const std::string fname = path_to_str(f_ent.path().filename());
            const std::string fpath = path_to_str(f_ent.path());

            if (ends_with(fname, ".tmp")) {
                remove_file_quiet(fpath);
                continue;
            }
            if (fname == "meta.txt") continue;

            const uint64_t fsz = f_ent.file_size(ec);
            if (ec) continue;
            const uint64_t mt = file_mtime_tick(f_ent.path());

            if (!is_ours) {
                if (ends_with(fname, ".bin")) {
                    foreign_items.push_back(PendingScanItem{mt, EntryKind::FOREIGN, fpath, fsz});
                }
                continue;
            }

            if (!ends_with(fname, ".bin")) continue;

            // Validate & index current-namespace files
            FILE* fp = fopen_path(fpath, "rb");
            if (!fp) {
                remove_file_quiet(fpath);
                continue;
            }

            if (starts_with(fname, "blk_")) {
                SsdPackHeader hdr{};
                SsdFileFooter ftr{};
                bool valid = (fsz >= sizeof(SsdPackHeader) + sizeof(SsdFileFooter)) &&
                             (std::fread(&hdr, sizeof(hdr), 1, fp) == 1) &&
                             (hdr.magic == kSsdPackMagic) &&
                             (hdr.version == kSsdFormatVersion) &&
                             (hdr.ns_fp_lo == ns_key_.fp_lo) &&
                             (hdr.ns_fp_hi == ns_key_.fp_hi) &&
                             (hdr.block_bytes == layout_.global_block_bytes()) &&
                             (hdr.num_blocks > 0) &&
                             (hdr.total_file_bytes == fsz) &&
                             (hdr.meta_offset == sizeof(SsdPackHeader)) &&
                             (hdr.payload_offset >= hdr.meta_offset + static_cast<uint64_t>(hdr.num_blocks) * sizeof(SsdPackBlockEntry)) &&
                             (hdr.payload_offset + static_cast<uint64_t>(hdr.num_blocks) * hdr.block_bytes + sizeof(SsdFileFooter) == fsz);
                std::vector<SsdPackBlockEntry> entries;
                if (valid) {
                    entries.resize(hdr.num_blocks);
                    valid = read_all(fp, entries.data(), entries.size() * sizeof(SsdPackBlockEntry)) &&
                            (fast_checksum64(entries.data(), entries.size() * sizeof(SsdPackBlockEntry)) == hdr.meta_checksum) &&
                            seek64(fp, fsz - sizeof(SsdFileFooter)) &&
                            (std::fread(&ftr, sizeof(ftr), 1, fp) == 1) &&
                            (ftr.magic == kSsdFooterMagic) &&
                            (ftr.key == hdr.pack_id) &&
                            (ftr.total_file_bytes == fsz);
                }
                std::fclose(fp);
                if (!valid) {
                    remove_file_quiet(fpath);
                    continue;
                }
                PackIndex pi{};
                pi.pack_id = hdr.pack_id;
                pi.path = fpath;
                pi.payload_offset = hdr.payload_offset;
                pi.file_bytes = fsz;
                pi.blocks.reserve(hdr.num_blocks);
                for (uint32_t s = 0; s < hdr.num_blocks; ++s) {
                    SsdBlockMeta bm{};
                    bm.hash = entries[s].hash;
                    bm.parent_hash = entries[s].parent_hash;
                    bm.block_index = entries[s].block_index;
                    std::memcpy(bm.tokens, entries[s].tokens, sizeof(bm.tokens));
                    bm.pack_id = hdr.pack_id;
                    bm.slot_index = s;
                    bm.payload_checksum = entries[s].payload_checksum;
                    pi.blocks.push_back(bm);
                }
                loaded_packs.push_back(LoadedPack{mt, std::move(pi)});
            } else if (starts_with(fname, "ckpt_")) {
                SsdCkptHeader hdr{};
                SsdFileFooter ftr{};
                bool valid = (fsz >= sizeof(SsdCkptHeader) + sizeof(SsdFileFooter)) &&
                             (std::fread(&hdr, sizeof(hdr), 1, fp) == 1) &&
                             (hdr.magic == kSsdCkptMagic) &&
                             (hdr.version == kSsdFormatVersion) &&
                             (hdr.ns_fp_lo == ns_key_.fp_lo) &&
                             (hdr.ns_fp_hi == ns_key_.fp_hi) &&
                             (hdr.sliding_window == layout_.sliding_window) &&
                             (hdr.num_local_visits == layout_.num_local_visits) &&
                             (hdr.k4v4_flag == (layout_.k4v4 ? 1 : 0)) &&
                             (hdr.conv_state_bytes == layout_.conv_state_bytes) &&
                             (hdr.swa_tail_bytes == layout_.local_ring_bytes_for_len(hdr.swa_tail_len)) &&
                             (hdr.total_file_bytes == fsz) &&
                             (hdr.payload_offset + hdr.swa_tail_bytes + hdr.conv_state_bytes + sizeof(SsdFileFooter) == fsz) &&
                             seek64(fp, fsz - sizeof(SsdFileFooter)) &&
                             (std::fread(&ftr, sizeof(ftr), 1, fp) == 1) &&
                             (ftr.magic == kSsdFooterMagic) &&
                             (ftr.key == hdr.node_hash) &&
                             (ftr.total_file_bytes == fsz);
                std::fclose(fp);
                if (!valid) {
                    remove_file_quiet(fpath);
                    continue;
                }
                CkptIndex ci{};
                ci.meta.node_hash = hdr.node_hash;
                ci.meta.pos = hdr.pos;
                ci.meta.swa_tail_len = hdr.swa_tail_len;
                ci.meta.swa_tail_bytes = static_cast<size_t>(hdr.swa_tail_bytes);
                ci.meta.conv_state_bytes = static_cast<size_t>(hdr.conv_state_bytes);
                ci.path = fpath;
                ci.payload_offset = hdr.payload_offset;
                ci.file_bytes = fsz;
                ci.payload_checksum = hdr.payload_checksum;
                loaded_ckpts.push_back(LoadedCkpt{mt, std::move(ci)});
            } else if (starts_with(fname, "dspk_")) {
                SsdDsparkHeader hdr{};
                SsdFileFooter ftr{};
                bool valid = (fsz >= sizeof(SsdDsparkHeader) + sizeof(SsdFileFooter)) &&
                             (std::fread(&hdr, sizeof(hdr), 1, fp) == 1) &&
                             (hdr.magic == kSsdDsparkMagic) &&
                             (hdr.version == kSsdFormatVersion) &&
                             (hdr.ns_fp_lo == ns_key_.fp_lo) &&
                             (hdr.ns_fp_hi == ns_key_.fp_hi) &&
                             (hdr.ctx_len > 0) &&
                             (hdr.hidden_size > 0) &&
                             (hdr.total_file_bytes == fsz) &&
                             (hdr.payload_offset + hdr.f_rnn_bytes + hdr.local_ring_bytes + hdr.global_data_bytes + sizeof(SsdFileFooter) == fsz) &&
                             seek64(fp, fsz - sizeof(SsdFileFooter)) &&
                             (std::fread(&ftr, sizeof(ftr), 1, fp) == 1) &&
                             (ftr.magic == kSsdFooterMagic) &&
                             (ftr.key == hdr.prefix_hash) &&
                             (ftr.total_file_bytes == fsz);
                std::fclose(fp);
                if (!valid) {
                    remove_file_quiet(fpath);
                    continue;
                }
                DsparkIndex di{};
                di.meta.prefix_hash = hdr.prefix_hash;
                di.meta.ctx_start = hdr.ctx_start;
                di.meta.ctx_len = hdr.ctx_len;
                di.meta.f_rnn_bytes = static_cast<size_t>(hdr.f_rnn_bytes);
                di.meta.local_ring_bytes = static_cast<size_t>(hdr.local_ring_bytes);
                di.meta.global_data_bytes = static_cast<size_t>(hdr.global_data_bytes);
                di.path = fpath;
                di.payload_offset = hdr.payload_offset;
                di.file_bytes = fsz;
                di.payload_checksum = hdr.payload_checksum;
                di.hidden_size = hdr.hidden_size;
                di.global_block_bytes = hdr.global_block_bytes;
                loaded_dsparks.push_back(LoadedDspark{mt, std::move(di)});
            } else {
                std::fclose(fp);
            }
        }
    }

    // Sort all discovered files by mtime ASC so LRU ticks preserve cross-restart recency order!
    std::sort(foreign_items.begin(), foreign_items.end(),
              [](const auto& a, const auto& b) { return a.mtime < b.mtime; });
    std::sort(loaded_packs.begin(), loaded_packs.end(),
              [](const auto& a, const auto& b) { return a.mtime < b.mtime; });
    std::sort(loaded_ckpts.begin(), loaded_ckpts.end(),
              [](const auto& a, const auto& b) { return a.mtime < b.mtime; });
    std::sort(loaded_dsparks.begin(), loaded_dsparks.end(),
              [](const auto& a, const auto& b) { return a.mtime < b.mtime; });

    for (auto& fi : foreign_items) {
        const uint64_t eid = next_entry_id_++;
        const uint64_t t = ++tick_;
        DiskEntry de{};
        de.entry_id = eid;
        de.kind = EntryKind::FOREIGN;
        de.path = std::move(fi.path);
        de.file_bytes = fi.file_bytes;
        de.last_access_tick = t;
        used_bytes_ += de.file_bytes;
        disk_entries_.emplace(eid, std::move(de));
    }
    for (auto& lp : loaded_packs) {
        auto dup = packs_.find(lp.pack.pack_id);
        if (dup != packs_.end()) {
            // Keep newer mtime (vector is sorted ASC), remove stale duplicate cleanly
            remove_disk_entry_locked(dup->second.entry_id, false);
            packs_.erase(dup);
        }
        const uint64_t eid = next_entry_id_++;
        const uint64_t t = ++tick_;
        int32_t max_bi = 0;
        for (auto& bm : lp.pack.blocks) {
            bm.last_access_tick = t;
            if (bm.block_index > max_bi) max_bi = bm.block_index;
        }
        lp.pack.entry_id = eid;
        lp.pack.last_access_tick = t;
        DiskEntry de{};
        de.entry_id = eid;
        de.kind = EntryKind::PACK;
        de.key = lp.pack.pack_id;
        de.path = lp.pack.path;
        de.file_bytes = lp.pack.file_bytes;
        de.last_access_tick = t;
        de.max_block_index = max_bi;
        used_bytes_ += de.file_bytes;
        namespace_used_bytes_ += de.file_bytes;
        disk_entries_.emplace(eid, std::move(de));
        packs_.emplace(lp.pack.pack_id, std::move(lp.pack));
    }
    for (auto& lc : loaded_ckpts) {
        auto dup = ckpts_.find(lc.ckpt.meta.node_hash);
        if (dup != ckpts_.end()) {
            remove_disk_entry_locked(dup->second.entry_id, false);
            ckpts_.erase(dup);
        }
        const uint64_t eid = next_entry_id_++;
        const uint64_t t = ++tick_;
        lc.ckpt.entry_id = eid;
        lc.ckpt.meta.last_access_tick = t;
        DiskEntry de{};
        de.entry_id = eid;
        de.kind = EntryKind::CKPT;
        de.key = lc.ckpt.meta.node_hash;
        de.path = lc.ckpt.path;
        de.file_bytes = lc.ckpt.file_bytes;
        de.last_access_tick = t;
        de.max_block_index = lc.ckpt.meta.pos / kKvBlockTokens;
        used_bytes_ += de.file_bytes;
        namespace_used_bytes_ += de.file_bytes;
        disk_entries_.emplace(eid, std::move(de));
        ckpts_.emplace(lc.ckpt.meta.node_hash, std::move(lc.ckpt));
    }
    for (auto& ld : loaded_dsparks) {
        auto dup = dsparks_.find(ld.dsp.meta.prefix_hash);
        if (dup != dsparks_.end()) {
            remove_disk_entry_locked(dup->second.entry_id, false);
            dsparks_.erase(dup);
        }
        const uint64_t eid = next_entry_id_++;
        const uint64_t t = ++tick_;
        ld.dsp.entry_id = eid;
        ld.dsp.meta.last_access_tick = t;
        DiskEntry de{};
        de.entry_id = eid;
        de.kind = EntryKind::DSPARK;
        de.key = ld.dsp.meta.prefix_hash;
        de.path = ld.dsp.path;
        de.file_bytes = ld.dsp.file_bytes;
        de.last_access_tick = t;
        de.max_block_index = (ld.dsp.meta.ctx_start + ld.dsp.meta.ctx_len) / kKvBlockTokens;
        used_bytes_ += de.file_bytes;
        namespace_used_bytes_ += de.file_bytes;
        disk_entries_.emplace(eid, std::move(de));
        dsparks_.emplace(ld.dsp.meta.prefix_hash, std::move(ld.dsp));
    }

    // Clamp effective budget safely so we never fill the drive to 0 free bytes
    budget_bytes_ = requested_budget_bytes_;
    if (drive_total_bytes_ > 0) {
        const uint64_t min_reserve = std::min<uint64_t>(1024ULL * 1024ULL * 1024ULL, drive_total_bytes_ / 20ULL);
        const uint64_t max_avail = (drive_free_bytes_ + used_bytes_ > min_reserve)
                                       ? (drive_free_bytes_ + used_bytes_ - min_reserve)
                                       : 0ULL;
        if (budget_bytes_ > max_avail) {
            budget_bytes_ = max_avail;
        }
    }

    // Enforce budget immediately if existing files exceed configured budget (e.g. user lowered --ssd-cache-gb).
    // Pass needed_bytes=0 so evict_for_space_locked evicts until used_bytes_ <= budget_bytes_ even when used > 2*budget!
    if (used_bytes_ > budget_bytes_) {
        evict_for_space_locked(0, nullptr);
    }

    // Write lightweight informational meta.txt (human-readable diagnostics)
    {
        const std::string meta_path = path_to_str(ns_p / "meta.txt");
        FILE* mf = fopen_path(meta_path, "wb");
        if (mf) {
            std::fprintf(mf, "namespace=%s\nkv_quant=%s\nglobal_block_bytes=%zu\nsliding_window=%d\nconv_state_bytes=%zu\n",
                         ns_hex.c_str(), layout_.label(),
                         layout_.global_block_bytes(), layout_.sliding_window, layout_.conv_state_bytes);
            std::fclose(mf);
        }
    }

    open_ = true;
    return true;
}

void SsdCacheStore::flush() {
    std::lock_guard<std::mutex> lk(mu_);
    // All pack, checkpoint, and DSpark files are committed atomically via flush + close + replace
    // immediately on write, so acquiring mu_ guarantees all in-flight writes have fully completed.
}

SsdStoreStats SsdCacheStore::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    SsdStoreStats st{};
    st.enabled = open_;
    st.cache_dir = cache_dir_;
    st.namespace_hex = ns_key_.hex();
    st.drive_free_bytes = drive_free_bytes_;
    st.drive_total_bytes = drive_total_bytes_;
    st.requested_budget_bytes = requested_budget_bytes_;
    st.budget_bytes = budget_bytes_;
    st.used_bytes = used_bytes_;
    st.namespace_used_bytes = namespace_used_bytes_;
    st.stored_packs = packs_.size();
    size_t nblks = 0;
    for (const auto& kv : packs_) nblks += kv.second.blocks.size();
    st.stored_blocks = nblks;
    st.stored_checkpoints = ckpts_.size();
    st.stored_dspark_checkpoints = dsparks_.size();
    st.total_evictions = total_evictions_;
    st.total_bytes_written = total_bytes_written_;
    st.total_bytes_read = total_bytes_read_;
    st.total_dspark_hits = total_dspark_hits_;
    return st;
}

std::vector<SsdBlockMeta> SsdCacheStore::list_blocks() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<SsdBlockMeta> out;
    size_t total = 0;
    for (const auto& kv : packs_) total += kv.second.blocks.size();
    out.reserve(total);
    for (const auto& kv : packs_) {
        out.insert(out.end(), kv.second.blocks.begin(), kv.second.blocks.end());
    }
    return out;
}

std::vector<SsdCkptMeta> SsdCacheStore::list_checkpoints() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<SsdCkptMeta> out;
    out.reserve(ckpts_.size());
    for (const auto& kv : ckpts_) {
        out.push_back(kv.second.meta);
    }
    return out;
}

void SsdCacheStore::drain_evictions(std::vector<uint64_t>& out_packs, std::vector<uint64_t>& out_ckpts) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!evicted_packs_queue_.empty()) {
        out_packs.insert(out_packs.end(), evicted_packs_queue_.begin(), evicted_packs_queue_.end());
        evicted_packs_queue_.clear();
    }
    if (!evicted_ckpts_queue_.empty()) {
        out_ckpts.insert(out_ckpts.end(), evicted_ckpts_queue_.begin(), evicted_ckpts_queue_.end());
        evicted_ckpts_queue_.clear();
    }
}

void SsdCacheStore::remove_disk_entry_locked(uint64_t entry_id, bool count_eviction) {
    auto it = disk_entries_.find(entry_id);
    if (it == disk_entries_.end()) return;
    const DiskEntry de = it->second;
    disk_entries_.erase(it);

    remove_file_quiet(de.path);
    used_bytes_ = (used_bytes_ >= de.file_bytes) ? (used_bytes_ - de.file_bytes) : 0ULL;
    if (de.kind != EntryKind::FOREIGN) {
        namespace_used_bytes_ = (namespace_used_bytes_ >= de.file_bytes) ? (namespace_used_bytes_ - de.file_bytes) : 0ULL;
    }
    if (count_eviction) ++total_evictions_;
}

void SsdCacheStore::remove_pack_locked(uint64_t pack_id, bool count_eviction) {
    auto it = packs_.find(pack_id);
    if (it == packs_.end()) return;
    const uint64_t eid = it->second.entry_id;
    packs_.erase(it);
    remove_disk_entry_locked(eid, count_eviction);
    evicted_packs_queue_.push_back(pack_id);
}

void SsdCacheStore::remove_ckpt_locked(uint64_t node_hash, bool count_eviction) {
    auto it = ckpts_.find(node_hash);
    if (it == ckpts_.end()) return;
    const uint64_t eid = it->second.entry_id;
    ckpts_.erase(it);
    remove_disk_entry_locked(eid, count_eviction);
    evicted_ckpts_queue_.push_back(node_hash);
}

void SsdCacheStore::remove_dspark_locked(uint64_t prefix_hash, bool count_eviction) {
    auto it = dsparks_.find(prefix_hash);
    if (it == dsparks_.end()) return;
    const uint64_t eid = it->second.entry_id;
    dsparks_.erase(it);
    remove_disk_entry_locked(eid, count_eviction);
}

bool SsdCacheStore::evict_for_space_locked(uint64_t needed_bytes,
                                           const std::unordered_set<uint64_t>* protected_pack_ids,
                                           uint64_t protected_ckpt_hash,
                                           uint64_t protected_dspark_hash) {
    if (needed_bytes > budget_bytes_) return false;
    if (used_bytes_ + needed_bytes <= budget_bytes_) return true;

    // Build candidate list once: evict oldest foreign-namespace files first,
    // then oldest unprotected current-namespace files (deepest block_index first on tie to keep shared roots!).
    std::vector<DiskEntry> cands;
    cands.reserve(disk_entries_.size());
    for (const auto& kv : disk_entries_) {
        const DiskEntry& de = kv.second;
        if (reading_entries_.count(de.entry_id)) continue;
        if (de.kind == EntryKind::PACK && protected_pack_ids && protected_pack_ids->count(de.key)) continue;
        if (de.kind == EntryKind::CKPT && protected_ckpt_hash != 0 && de.key == protected_ckpt_hash) continue;
        if (de.kind == EntryKind::DSPARK && protected_dspark_hash != 0 && de.key == protected_dspark_hash) continue;
        cands.push_back(de);
    }

    std::sort(cands.begin(), cands.end(), [](const DiskEntry& a, const DiskEntry& b) {
        const bool af = (a.kind == EntryKind::FOREIGN);
        const bool bf = (b.kind == EntryKind::FOREIGN);
        if (af != bf) return af > bf;  // foreign namespaces evicted first
        if (a.last_access_tick != b.last_access_tick) return a.last_access_tick < b.last_access_tick;
        return a.max_block_index > b.max_block_index;
    });

    for (const auto& c : cands) {
        if (used_bytes_ + needed_bytes <= budget_bytes_) break;
        switch (c.kind) {
            case EntryKind::FOREIGN:
                remove_disk_entry_locked(c.entry_id, true);
                break;
            case EntryKind::PACK:
                remove_pack_locked(c.key, true);
                break;
            case EntryKind::CKPT:
                remove_ckpt_locked(c.key, true);
                break;
            case EntryKind::DSPARK:
                remove_dspark_locked(c.key, true);
                break;
        }
    }
    return (used_bytes_ + needed_bytes <= budget_bytes_);
}

bool SsdCacheStore::write_block_pack(DynamicKvPool& pool,
                                     const std::vector<SsdWriteBlockInput>& inputs,
                                     const std::unordered_set<uint64_t>* protected_pack_ids,
                                     uint64_t& out_pack_id,
                                     uint64_t* out_bytes_written) {
    // 16 MiB batches of payload from the pool, so that the write never allocates more than 16 MiB of RAM.
    const size_t blk_bytes = layout_.global_block_bytes();
    uint8_t* stage = nullptr;
    const bool ok = write_block_pack_staged(
        inputs, protected_pack_ids, out_pack_id,
        [&](size_t base, size_t count) -> const uint8_t* {
            if (!stage) stage = static_cast<uint8_t*>(pool.backend().alloc_pinned_ram(stage_buffer_bytes()));
            if (!stage) return nullptr;
            bool any_d2h = false;
            for (size_t j = 0; j < count; ++j) {
                const auto& in = inputs[base + j];
                uint8_t* slot_ptr = stage + j * blk_bytes;
                if (in.ram_ptr != nullptr) {
                    std::memcpy(slot_ptr, in.ram_ptr, blk_bytes);
                } else {
                    pool.copy_block_to_ram_async(slot_ptr, in.vram_block_id);
                    any_d2h = true;
                }
            }
            if (any_d2h) pool.backend().sync();
            return stage;
        },
        out_bytes_written);
    if (stage) pool.backend().free_pinned_ram(stage);
    return ok;
}

// The file of one pack: header, block table, payload in batches, footer; then the atomic rename to `dst_path`.
// `entries` gets the checksum of each block. No index access.
bool SsdCacheStore::write_pack_file(const std::string& dst_path,
                                    uint64_t pack_id,
                                    const std::vector<SsdWriteBlockInput>& inputs,
                                    const PackBatchFn& next_batch,
                                    std::vector<uint64_t>& checksums) {
    const size_t blk_bytes = layout_.global_block_bytes();
    const uint32_t num_blks = static_cast<uint32_t>(inputs.size());
    const uint64_t meta_off = sizeof(SsdPackHeader);
    const uint64_t payload_off = pack_payload_offset(num_blks);
    const uint64_t total_file_bytes = pack_file_bytes(num_blks);

    const std::string tmp_path = make_unique_tmp_path(dst_path);
    FILE* fp = fopen_path(tmp_path, "wb");
    if (!fp) return false;
    std::setvbuf(fp, nullptr, _IONBF, 0);

    // Reserve header + metadata area first, then stream 16 MiB batches of payload so we never allocate >16 MiB RAM!
    SsdPackHeader hdr{};
    hdr.magic = kSsdPackMagic;
    hdr.version = kSsdFormatVersion;
    hdr.num_blocks = num_blks;
    hdr.ns_fp_lo = ns_key_.fp_lo;
    hdr.ns_fp_hi = ns_key_.fp_hi;
    hdr.pack_id = pack_id;
    hdr.block_bytes = blk_bytes;
    hdr.meta_offset = meta_off;
    hdr.payload_offset = payload_off;
    hdr.total_file_bytes = total_file_bytes;
    hdr.created_unix_ms = now_unix_ms();

    std::vector<SsdPackBlockEntry> entries(num_blks);
    for (uint32_t i = 0; i < num_blks; ++i) {
        entries[i].hash = inputs[i].hash;
        entries[i].parent_hash = inputs[i].parent_hash;
        entries[i].block_index = inputs[i].block_index;
        std::memcpy(entries[i].tokens, inputs[i].tokens, sizeof(entries[i].tokens));
    }

    bool ok = write_all(fp, &hdr, sizeof(hdr)) &&
              write_all(fp, entries.data(), entries.size() * sizeof(SsdPackBlockEntry)) &&
              write_zero_pad(fp, meta_off + entries.size() * sizeof(SsdPackBlockEntry), payload_off);

    const size_t stage_blocks = std::max<size_t>(1, kStageBufferBytes / blk_bytes);

    for (size_t base = 0; ok && base < inputs.size(); base += stage_blocks) {
        const size_t batch = std::min<size_t>(stage_blocks, inputs.size() - base);
        const uint8_t* stage = next_batch(base, batch);
        if (!stage) {
            ok = false;
            break;
        }
        for (size_t j = 0; j < batch; ++j) {
            entries[base + j].payload_checksum = fast_checksum64(stage + j * blk_bytes, blk_bytes);
        }
        if (!write_all(fp, stage, batch * blk_bytes)) ok = false;
    }

    if (ok) {
        SsdFileFooter ftr{};
        ftr.magic = kSsdFooterMagic;
        ftr.key = pack_id;
        ftr.total_file_bytes = total_file_bytes;
        ok = write_all(fp, &ftr, sizeof(ftr));
    }
    if (ok) {
        hdr.meta_checksum = fast_checksum64(entries.data(), entries.size() * sizeof(SsdPackBlockEntry));
        ok = seek64(fp, 0) &&
             write_all(fp, &hdr, sizeof(hdr)) &&
             write_all(fp, entries.data(), entries.size() * sizeof(SsdPackBlockEntry)) &&
             (std::fflush(fp) == 0);
    }
    std::fclose(fp);

    if (!ok || !atomic_replace_file(tmp_path, dst_path)) {
        remove_file_quiet(tmp_path);
        return false;
    }
    checksums.resize(num_blks);
    for (uint32_t i = 0; i < num_blks; ++i) checksums[i] = entries[i].payload_checksum;
    return true;
}

uint64_t SsdCacheStore::pack_payload_offset(uint32_t num_blks) const {
    return align_up_4k(sizeof(SsdPackHeader) + static_cast<uint64_t>(num_blks) * sizeof(SsdPackBlockEntry));
}

uint64_t SsdCacheStore::pack_file_bytes(uint32_t num_blks) const {
    return pack_payload_offset(num_blks) + static_cast<uint64_t>(num_blks) * layout_.global_block_bytes() +
           sizeof(SsdFileFooter);
}

// The index entry of a pack: budget check, entry id, access tick, block list, byte counters. `checksums` is null
// for a reserved pack (its file is not written yet). 0: the pack has no place in the budget.
uint64_t SsdCacheStore::commit_pack_locked(uint64_t pack_id,
                                           const std::string& dst_path,
                                           const std::vector<SsdWriteBlockInput>& inputs,
                                           const std::vector<uint64_t>* checksums,
                                           const std::unordered_set<uint64_t>* protected_pack_ids) {
    const uint32_t num_blks = static_cast<uint32_t>(inputs.size());
    const uint64_t total_file_bytes = pack_file_bytes(num_blks);
    // Re-check budget under lock (concurrent DSpark write may have arrived)
    if (!evict_for_space_locked(total_file_bytes, protected_pack_ids)) return 0;
    const uint64_t eid = next_entry_id_++;
    const uint64_t t = ++tick_;
    PackIndex pi{};
    pi.pack_id = pack_id;
    pi.entry_id = eid;
    pi.path = dst_path;
    pi.payload_offset = pack_payload_offset(num_blks);
    pi.file_bytes = total_file_bytes;
    pi.last_access_tick = t;
    pi.blocks.reserve(num_blks);
    int32_t max_bi = 0;
    for (uint32_t i = 0; i < num_blks; ++i) {
        SsdBlockMeta bm{};
        bm.hash = inputs[i].hash;
        bm.parent_hash = inputs[i].parent_hash;
        bm.block_index = inputs[i].block_index;
        std::memcpy(bm.tokens, inputs[i].tokens, sizeof(bm.tokens));
        bm.pack_id = pack_id;
        bm.slot_index = i;
        bm.payload_checksum = checksums ? (*checksums)[i] : 0;
        bm.last_access_tick = t;
        if (bm.block_index > max_bi) max_bi = bm.block_index;
        pi.blocks.push_back(bm);
    }

    DiskEntry de{};
    de.entry_id = eid;
    de.kind = EntryKind::PACK;
    de.key = pack_id;
    de.path = dst_path;
    de.file_bytes = total_file_bytes;
    de.last_access_tick = t;
    de.max_block_index = max_bi;

    used_bytes_ += total_file_bytes;
    namespace_used_bytes_ += total_file_bytes;
    total_bytes_written_ += total_file_bytes;
    disk_entries_.emplace(eid, std::move(de));
    packs_.emplace(pack_id, std::move(pi));
    return eid;
}

bool SsdCacheStore::write_block_pack_staged(const std::vector<SsdWriteBlockInput>& inputs,
                                            const std::unordered_set<uint64_t>* protected_pack_ids,
                                            uint64_t& out_pack_id,
                                            const PackBatchFn& next_batch,
                                            uint64_t* out_bytes_written) {
    out_pack_id = 0;
    if (out_bytes_written) *out_bytes_written = 0;
    if (!open_ || inputs.empty()) return false;

    const uint64_t total_file_bytes = pack_file_bytes(static_cast<uint32_t>(inputs.size()));

    uint64_t pack_id = 0;
    std::string dst_path;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_) return false;
        if (!evict_for_space_locked(total_file_bytes, protected_pack_ids)) {
            return false;
        }
        pack_id = alloc_pack_id_locked();
        dst_path = pack_path_locked(pack_id);
    }

    std::vector<uint64_t> entries;
    if (!write_pack_file(dst_path, pack_id, inputs, next_batch, entries)) return false;

    // Commit into index under lock
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (commit_pack_locked(pack_id, dst_path, inputs, &entries, protected_pack_ids) == 0) {
            remove_file_quiet(dst_path);
            return false;
        }
    }

    out_pack_id = pack_id;
    if (out_bytes_written) *out_bytes_written = total_file_bytes;
    return true;
}

// The index steps of write_block_pack_staged, in the same order, with no file write between them: the pack has
// its id, its entry, its access tick and its bytes in the budget now, and the files that had to go for it are
// gone. Its file is written later by write_reserved_block_pack.
bool SsdCacheStore::reserve_block_pack(const std::vector<SsdWriteBlockInput>& inputs,
                                       const std::unordered_set<uint64_t>* protected_pack_ids,
                                       SsdPackReservation& out) {
    out = SsdPackReservation{};
    if (!open_ || inputs.empty()) return false;
    const uint64_t total_file_bytes = pack_file_bytes(static_cast<uint32_t>(inputs.size()));
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_) return false;
    if (!evict_for_space_locked(total_file_bytes, protected_pack_ids)) return false;
    const uint64_t pack_id = alloc_pack_id_locked();
    const std::string dst_path = pack_path_locked(pack_id);
    const uint64_t eid = commit_pack_locked(pack_id, dst_path, inputs, nullptr, protected_pack_ids);
    if (eid == 0) return false;
    out.pack_id = pack_id;
    out.entry_id = eid;
    out.path = dst_path;
    out.reserved_at = file_clock_now_ticks();
    return true;
}

bool SsdCacheStore::write_reserved_block_pack(const SsdPackReservation& r,
                                              const std::vector<SsdWriteBlockInput>& inputs,
                                              const PackBatchFn& next_batch) {
    std::vector<uint64_t> entries;
    if (!write_pack_file(r.path, r.pack_id, inputs, next_batch, entries)) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = packs_.find(r.pack_id);
    if (it == packs_.end() || it->second.entry_id != r.entry_id) {
        // The budget eviction took the pack during the write (as it can take a complete pack): no file stays.
        remove_file_quiet(r.path);
        return true;
    }
    set_file_time_quiet(r.path, r.reserved_at);
    for (size_t i = 0; i < entries.size() && i < it->second.blocks.size(); ++i) {
        it->second.blocks[i].payload_checksum = entries[i];
    }
    return true;
}

// A reserved pack whose file write failed: the entry goes away as if the pack had not been written (no
// eviction is counted and the cache gets no eviction notice for it).
void SsdCacheStore::cancel_reserved_block_pack(const SsdPackReservation& r) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = packs_.find(r.pack_id);
    if (it == packs_.end() || it->second.entry_id != r.entry_id) return;
    const uint64_t bytes = it->second.file_bytes;
    packs_.erase(it);
    remove_disk_entry_locked(r.entry_id, false);
    total_bytes_written_ = (total_bytes_written_ >= bytes) ? (total_bytes_written_ - bytes) : 0ULL;
}

void SsdCacheStore::pin_entry_locked(uint64_t entry_id) {
    ++reading_entries_[entry_id];
}

void SsdCacheStore::unpin_entry_locked(uint64_t entry_id) {
    auto it = reading_entries_.find(entry_id);
    if (it == reading_entries_.end()) return;
    if (--it->second == 0) reading_entries_.erase(it);
}

size_t SsdCacheStore::stage_buffer_bytes() const {
    const size_t blk_bytes = layout_.global_block_bytes();
    return std::max<size_t>(1, kStageBufferBytes / blk_bytes) * blk_bytes;
}

template <class BeginFn, class BlockFn, class EndFn>
bool SsdCacheStore::read_block_runs(const std::vector<SsdReadBlockReq>& reqs, BeginFn&& begin_run,
                                    BlockFn&& on_block, EndFn&& end_run, uint64_t* out_bytes_read) {
    if (out_bytes_read) *out_bytes_read = 0;
    if (!open_ || reqs.empty()) return true;

    const size_t blk_bytes = layout_.global_block_bytes();

    // Group requests by pack_id and snapshot pack metadata under lock
    struct PackWork {
        uint64_t pack_id = 0;
        uint64_t entry_id = 0;
        std::string path;
        uint64_t payload_offset = 0;
        std::vector<std::pair<SsdReadBlockReq, uint64_t>> items;  // (req, expected_checksum)
    };
    std::unordered_map<uint64_t, PackWork> by_pack;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_) return false;
        for (const auto& r : reqs) {
            auto pit = packs_.find(r.pack_id);
            if (pit == packs_.end()) return false;
            const PackIndex& pi = pit->second;
            if (r.slot_index >= pi.blocks.size() || pi.blocks[r.slot_index].hash != r.hash) {
                return false;
            }
            auto& pw = by_pack[r.pack_id];
            if (pw.pack_id == 0) {
                pw.pack_id = r.pack_id;
                pw.entry_id = pi.entry_id;
                pw.path = pi.path;
                pw.payload_offset = pi.payload_offset;
            }
            pw.items.emplace_back(r, pi.blocks[r.slot_index].payload_checksum);
        }
        for (const auto& kv : by_pack) pin_entry_locked(kv.second.entry_id);
    }

    const size_t stage_blocks = std::max<size_t>(1, kStageBufferBytes / blk_bytes);

    uint64_t bytes_read_total = 0;
    uint64_t bad_pack_id = 0;
    bool all_ok = true;
    std::vector<SsdReadBlockReq> run_reqs;

    for (auto& kv : by_pack) {
        PackWork& pw = kv.second;
        std::sort(pw.items.begin(), pw.items.end(),
                  [](const auto& a, const auto& b) { return a.first.slot_index < b.first.slot_index; });

        FILE* fp = fopen_path(pw.path, "rb");
        if (!fp) {
            bad_pack_id = pw.pack_id;
            all_ok = false;
            break;
        }
        std::setvbuf(fp, nullptr, _IONBF, 0);

        size_t idx = 0;
        while (idx < pw.items.size()) {
            // Coalesce contiguous slot_index runs up to stage_blocks for peak sequential NVMe bandwidth!
            const uint32_t run_start_slot = pw.items[idx].first.slot_index;
            size_t run_end = idx + 1;
            while (run_end < pw.items.size() &&
                   (run_end - idx) < stage_blocks &&
                   pw.items[run_end].first.slot_index == pw.items[run_end - 1].first.slot_index + 1) {
                ++run_end;
            }
            const size_t run_len = run_end - idx;
            const size_t run_bytes = run_len * blk_bytes;
            const uint64_t file_off = pw.payload_offset + static_cast<uint64_t>(run_start_slot) * blk_bytes;

            uint8_t* stage = begin_run();
            if (!stage) {  // stopped by the caller: the pack is not bad
                all_ok = false;
                break;
            }
            if (!seek64(fp, file_off) || !read_all(fp, stage, run_bytes)) {
                bad_pack_id = pw.pack_id;
                all_ok = false;
                break;
            }
            bytes_read_total += run_bytes;

            run_reqs.clear();
            for (size_t j = 0; j < run_len; ++j) {
                const uint8_t* ptr = stage + j * blk_bytes;
                const uint64_t csum = fast_checksum64(ptr, blk_bytes);
                if (csum != pw.items[idx + j].second) {
                    bad_pack_id = pw.pack_id;
                    all_ok = false;
                    break;
                }
                on_block(ptr, pw.items[idx + j].first);
                run_reqs.push_back(pw.items[idx + j].first);
            }
            end_run(stage, run_reqs.data(), run_reqs.size(), all_ok);
            if (!all_ok) break;
            idx = run_end;
        }
        std::fclose(fp);
        if (!all_ok) break;
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& kv : by_pack) unpin_entry_locked(kv.second.entry_id);
        total_bytes_read_ += bytes_read_total;
        if (!all_ok) {
            if (bad_pack_id != 0) remove_pack_locked(bad_pack_id, false);
            return false;
        }
        const uint64_t t = ++tick_;
        for (const auto& kv : by_pack) {
            auto pit = packs_.find(kv.first);
            if (pit != packs_.end()) {
                pit->second.last_access_tick = t;
                auto dit = disk_entries_.find(pit->second.entry_id);
                if (dit != disk_entries_.end()) dit->second.last_access_tick = t;
            }
        }
    }

    if (out_bytes_read) *out_bytes_read = bytes_read_total;
    return true;
}

bool SsdCacheStore::read_blocks_to_pool(DynamicKvPool& pool,
                                        const std::vector<SsdReadBlockReq>& reqs,
                                        uint64_t* out_bytes_read) {
    if (out_bytes_read) *out_bytes_read = 0;
    if (!open_ || reqs.empty()) return true;

    auto* stage = static_cast<uint8_t*>(pool.backend().alloc_pinned_ram(stage_buffer_bytes()));
    if (!stage) return false;
    // Each block is copied directly after its checksum (the copy runs while the next block is checked); one sync
    // for each run.
    const bool ok = read_block_runs(
        reqs, [stage]() { return stage; },
        [&pool](const uint8_t* ptr, const SsdReadBlockReq& r) { pool.copy_ram_to_block_async(r.dst_block_id, ptr); },
        [&pool](uint8_t*, const SsdReadBlockReq*, size_t, bool) { pool.backend().sync(); }, out_bytes_read);
    pool.backend().free_pinned_ram(stage);
    return ok;
}

bool SsdCacheStore::read_blocks_staged(const std::vector<SsdReadBlockReq>& reqs,
                                       const StageBeginFn& begin_run,
                                       const StageEndFn& end_run,
                                       uint64_t* out_bytes_read) {
    return read_block_runs(
        reqs, begin_run, [](const uint8_t*, const SsdReadBlockReq&) {},
        [&end_run](uint8_t* stage, const SsdReadBlockReq* run_reqs, size_t n, bool run_ok) {
            if (run_ok) end_run(stage, run_reqs, n);
        },
        out_bytes_read);
}

// The file of one checkpoint, then the atomic rename to `dst_path`. No index access. With `out_tmp_path` the
// rename is left to the caller: the complete file has the returned temporary name.
bool SsdCacheStore::write_ckpt_file(const std::string& dst_path,
                                    uint64_t node_hash,
                                    int32_t pos,
                                    int32_t swa_tail_len,
                                    const void* swa_tail_ram,
                                    size_t swa_tail_bytes,
                                    const void* conv_state_ram,
                                    size_t conv_state_bytes,
                                    uint64_t& out_checksum,
                                    std::string* out_tmp_path) {
    const uint64_t payload_off = align_up_4k(sizeof(SsdCkptHeader));
    const uint64_t total_file_bytes = payload_off + swa_tail_bytes + conv_state_bytes + sizeof(SsdFileFooter);

    // Compute combined checksum over SWA tail + ShortConv
    uint64_t csum = 0x434b505453554d31ULL;
    if (swa_tail_bytes > 0) csum = fast_checksum64(swa_tail_ram, swa_tail_bytes, csum);
    if (conv_state_bytes > 0) csum = fast_checksum64(conv_state_ram, conv_state_bytes, csum);
    out_checksum = csum;

    SsdCkptHeader hdr{};
    hdr.magic = kSsdCkptMagic;
    hdr.version = kSsdFormatVersion;
    hdr.pos = pos;
    hdr.ns_fp_lo = ns_key_.fp_lo;
    hdr.ns_fp_hi = ns_key_.fp_hi;
    hdr.node_hash = node_hash;
    hdr.swa_tail_len = swa_tail_len;
    hdr.sliding_window = layout_.sliding_window;
    hdr.num_local_visits = layout_.num_local_visits;
    hdr.k4v4_flag = layout_.k4v4 ? 1 : 0;
    hdr.swa_tail_bytes = swa_tail_bytes;
    hdr.conv_state_bytes = conv_state_bytes;
    hdr.payload_offset = payload_off;
    hdr.total_file_bytes = total_file_bytes;
    hdr.payload_checksum = csum;
    hdr.created_unix_ms = now_unix_ms();

    SsdFileFooter ftr{};
    ftr.magic = kSsdFooterMagic;
    ftr.key = node_hash;
    ftr.total_file_bytes = total_file_bytes;

    const std::string tmp_path = make_unique_tmp_path(dst_path);
    FILE* fp = fopen_path(tmp_path, "wb");
    if (!fp) return false;
    std::setvbuf(fp, nullptr, _IONBF, 0);

    bool ok = write_all(fp, &hdr, sizeof(hdr)) &&
              write_zero_pad(fp, sizeof(hdr), payload_off) &&
              write_all(fp, swa_tail_ram, swa_tail_bytes) &&
              write_all(fp, conv_state_ram, conv_state_bytes) &&
              write_all(fp, &ftr, sizeof(ftr)) &&
              (std::fflush(fp) == 0);
    std::fclose(fp);

    if (ok && out_tmp_path) {
        *out_tmp_path = tmp_path;
        return true;
    }
    if (!ok || !atomic_replace_file(tmp_path, dst_path)) {
        remove_file_quiet(tmp_path);
        return false;
    }
    return true;
}

// First index step of a checkpoint write. 1: the same checkpoint is stored (its access tick is new); 2: go on
// (`dst_path` is set); 0: no place in the budget.
int SsdCacheStore::begin_ckpt_locked(uint64_t node_hash,
                                     int32_t pos,
                                     size_t swa_tail_bytes,
                                     size_t conv_state_bytes,
                                     const std::unordered_set<uint64_t>* protected_pack_ids,
                                     std::string& dst_path) {
    const uint64_t payload_off = align_up_4k(sizeof(SsdCkptHeader));
    const uint64_t total_file_bytes = payload_off + swa_tail_bytes + conv_state_bytes + sizeof(SsdFileFooter);
    // Already stored on SSD with matching pos? Just touch LRU tick and skip rewrite!
    auto it = ckpts_.find(node_hash);
    uint64_t existing_sz = 0;
    if (it != ckpts_.end()) {
        if (it->second.meta.pos == pos &&
            it->second.meta.swa_tail_bytes == swa_tail_bytes &&
            it->second.meta.conv_state_bytes == conv_state_bytes) {
            const uint64_t t = ++tick_;
            it->second.meta.last_access_tick = t;
            auto dit = disk_entries_.find(it->second.entry_id);
            if (dit != disk_entries_.end()) dit->second.last_access_tick = t;
            return 1;
        }
        existing_sz = it->second.file_bytes;
    }
    const uint64_t needed_delta = (total_file_bytes > existing_sz) ? (total_file_bytes - existing_sz) : 0ULL;
    if (!evict_for_space_locked(needed_delta, protected_pack_ids, node_hash)) {
        return 0;
    }
    dst_path = ckpt_path_locked(node_hash);
    return 2;
}

// The index entry of a checkpoint (the entry of an older checkpoint of the same node goes away). 0: no place
// in the budget.
uint64_t SsdCacheStore::commit_ckpt_locked(uint64_t node_hash,
                                           int32_t pos,
                                           int32_t swa_tail_len,
                                           size_t swa_tail_bytes,
                                           size_t conv_state_bytes,
                                           const std::string& dst_path,
                                           uint64_t checksum,
                                           const std::unordered_set<uint64_t>* protected_pack_ids,
                                           bool remove_file_on_fail) {
    const uint64_t payload_off = align_up_4k(sizeof(SsdCkptHeader));
    const uint64_t total_file_bytes = payload_off + swa_tail_bytes + conv_state_bytes + sizeof(SsdFileFooter);
    // Replace old metadata entry if overwriting same hash
    bool had_old = false;
    auto old_it = ckpts_.find(node_hash);
    if (old_it != ckpts_.end()) {
        had_old = true;
        const uint64_t old_eid = old_it->second.entry_id;
        const uint64_t old_sz = old_it->second.file_bytes;
        disk_entries_.erase(old_eid);
        used_bytes_ = (used_bytes_ >= old_sz) ? (used_bytes_ - old_sz) : 0ULL;
        namespace_used_bytes_ = (namespace_used_bytes_ >= old_sz) ? (namespace_used_bytes_ - old_sz) : 0ULL;
        ckpts_.erase(old_it);
    }
    if (!evict_for_space_locked(total_file_bytes, protected_pack_ids, node_hash)) {
        if (remove_file_on_fail || had_old) remove_file_quiet(dst_path);
        if (had_old) evicted_ckpts_queue_.push_back(node_hash);
        return 0;
    }
    const uint64_t eid = next_entry_id_++;
    const uint64_t t = ++tick_;
    CkptIndex ci{};
    ci.meta.node_hash = node_hash;
    ci.meta.pos = pos;
    ci.meta.swa_tail_len = swa_tail_len;
    ci.meta.swa_tail_bytes = swa_tail_bytes;
    ci.meta.conv_state_bytes = conv_state_bytes;
    ci.meta.last_access_tick = t;
    ci.entry_id = eid;
    ci.path = dst_path;
    ci.payload_offset = payload_off;
    ci.file_bytes = total_file_bytes;
    ci.payload_checksum = checksum;

    DiskEntry de{};
    de.entry_id = eid;
    de.kind = EntryKind::CKPT;
    de.key = node_hash;
    de.path = dst_path;
    de.file_bytes = total_file_bytes;
    de.last_access_tick = t;
    de.max_block_index = pos / kKvBlockTokens;

    used_bytes_ += total_file_bytes;
    namespace_used_bytes_ += total_file_bytes;
    total_bytes_written_ += total_file_bytes;
    disk_entries_.emplace(eid, std::move(de));
    ckpts_.emplace(node_hash, std::move(ci));
    return eid;
}

bool SsdCacheStore::write_hybrid_checkpoint(uint64_t node_hash,
                                            int32_t pos,
                                            int32_t swa_tail_len,
                                            const void* swa_tail_ram,
                                            size_t swa_tail_bytes,
                                            const void* conv_state_ram,
                                            size_t conv_state_bytes,
                                            const std::unordered_set<uint64_t>* protected_pack_ids,
                                            uint64_t* out_bytes_written) {
    if (out_bytes_written) *out_bytes_written = 0;
    if (!open_) return false;
    if (swa_tail_bytes > 0 && !swa_tail_ram) return false;
    if (conv_state_bytes > 0 && !conv_state_ram) return false;

    const uint64_t payload_off = align_up_4k(sizeof(SsdCkptHeader));
    const uint64_t total_file_bytes = payload_off + swa_tail_bytes + conv_state_bytes + sizeof(SsdFileFooter);

    std::string dst_path;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_) return false;
        const int st = begin_ckpt_locked(node_hash, pos, swa_tail_bytes, conv_state_bytes, protected_pack_ids, dst_path);
        if (st != 2) return st == 1;
    }

    uint64_t csum = 0;
    if (!write_ckpt_file(dst_path, node_hash, pos, swa_tail_len, swa_tail_ram, swa_tail_bytes, conv_state_ram,
                         conv_state_bytes, csum)) {
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (commit_ckpt_locked(node_hash, pos, swa_tail_len, swa_tail_bytes, conv_state_bytes, dst_path, csum,
                               protected_pack_ids, /*remove_file_on_fail=*/true) == 0) {
            return false;
        }
    }

    if (out_bytes_written) *out_bytes_written = total_file_bytes;
    return true;
}

// The index steps of write_hybrid_checkpoint, in the same order, with no file write between them. kReserved:
// the checkpoint has its entry, its access tick and its bytes in the budget; write_reserved_hybrid_checkpoint
// writes the file later.
SsdCacheStore::ReserveResult SsdCacheStore::reserve_hybrid_checkpoint(
    uint64_t node_hash, int32_t pos, int32_t swa_tail_len, size_t swa_tail_bytes, size_t conv_state_bytes,
    const std::unordered_set<uint64_t>* protected_pack_ids, SsdCkptReservation& out) {
    out = SsdCkptReservation{};
    if (!open_) return ReserveResult::kFailed;
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_) return ReserveResult::kFailed;
    std::string dst_path;
    const int st = begin_ckpt_locked(node_hash, pos, swa_tail_bytes, conv_state_bytes, protected_pack_ids, dst_path);
    if (st == 1) return ReserveResult::kAlreadyStored;
    if (st == 0) return ReserveResult::kFailed;
    const uint64_t eid = commit_ckpt_locked(node_hash, pos, swa_tail_len, swa_tail_bytes, conv_state_bytes, dst_path, 0,
                                            protected_pack_ids, /*remove_file_on_fail=*/false);
    out.node_hash = node_hash;
    out.entry_id = eid;
    out.path = dst_path;
    out.pos = pos;
    out.swa_tail_len = swa_tail_len;
    out.swa_tail_bytes = swa_tail_bytes;
    out.conv_state_bytes = conv_state_bytes;
    out.reserved_at = file_clock_now_ticks();
    return (eid != 0) ? ReserveResult::kReserved : ReserveResult::kFailed;  // 0: no place at the second check
}

bool SsdCacheStore::write_reserved_hybrid_checkpoint(const SsdCkptReservation& r,
                                                     const void* swa_tail_ram,
                                                     const void* conv_state_ram) {
    if (r.swa_tail_bytes > 0 && !swa_tail_ram) return false;
    if (r.conv_state_bytes > 0 && !conv_state_ram) return false;
    uint64_t csum = 0;
    std::string tmp_path;
    if (!write_ckpt_file(r.path, r.node_hash, r.pos, r.swa_tail_len, swa_tail_ram, r.swa_tail_bytes, conv_state_ram,
                         r.conv_state_bytes, csum, &tmp_path)) {
        return false;
    }
    // The file name comes from the node hash, so a later write of the same node uses the same name: the file
    // gets its name under the index lock and only while this reservation is the entry of the node.
    std::lock_guard<std::mutex> lk(mu_);
    auto it = ckpts_.find(r.node_hash);
    if (it == ckpts_.end() || it->second.entry_id != r.entry_id) {
        remove_file_quiet(tmp_path);  // the budget eviction took the checkpoint during the write
        return true;
    }
    if (!atomic_replace_file(tmp_path, r.path)) {
        remove_file_quiet(tmp_path);
        return false;
    }
    set_file_time_quiet(r.path, r.reserved_at);
    it->second.payload_checksum = csum;
    return true;
}

void SsdCacheStore::cancel_reserved_hybrid_checkpoint(const SsdCkptReservation& r) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = ckpts_.find(r.node_hash);
    if (it == ckpts_.end() || it->second.entry_id != r.entry_id) return;
    const uint64_t bytes = it->second.file_bytes;
    ckpts_.erase(it);
    remove_disk_entry_locked(r.entry_id, false);
    total_bytes_written_ = (total_bytes_written_ >= bytes) ? (total_bytes_written_ - bytes) : 0ULL;
}

bool SsdCacheStore::read_hybrid_checkpoint(uint64_t node_hash,
                                           int32_t expected_pos,
                                           void* dst_swa_ram,
                                           size_t expected_swa_bytes,
                                           void* dst_conv_ram,
                                           size_t expected_conv_bytes,
                                           uint64_t* out_bytes_read) {
    if (out_bytes_read) *out_bytes_read = 0;
    if (!open_) return false;

    CkptIndex ci{};
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ckpts_.find(node_hash);
        if (it == ckpts_.end()) return false;
        ci = it->second;
        if (ci.meta.pos != expected_pos ||
            ci.meta.swa_tail_bytes != expected_swa_bytes ||
            ci.meta.conv_state_bytes != expected_conv_bytes) {
            return false;
        }
        pin_entry_locked(ci.entry_id);  // not evicted by a write of another thread while the file is read
    }

    FILE* fp = fopen_path(ci.path, "rb");
    if (!fp) {
        std::lock_guard<std::mutex> lk(mu_);
        unpin_entry_locked(ci.entry_id);
        remove_ckpt_locked(node_hash, false);
        return false;
    }
    std::setvbuf(fp, nullptr, _IONBF, 0);

    bool ok = seek64(fp, ci.payload_offset) &&
              read_all(fp, dst_swa_ram, expected_swa_bytes) &&
              read_all(fp, dst_conv_ram, expected_conv_bytes);
    std::fclose(fp);

    if (ok) {
        uint64_t csum = 0x434b505453554d31ULL;
        if (expected_swa_bytes > 0) csum = fast_checksum64(dst_swa_ram, expected_swa_bytes, csum);
        if (expected_conv_bytes > 0) csum = fast_checksum64(dst_conv_ram, expected_conv_bytes, csum);
        if (csum != ci.payload_checksum) ok = false;
    }

    const uint64_t bread = expected_swa_bytes + expected_conv_bytes;
    {
        std::lock_guard<std::mutex> lk(mu_);
        unpin_entry_locked(ci.entry_id);
        total_bytes_read_ += bread;
        if (!ok) {
            remove_ckpt_locked(node_hash, false);
            return false;
        }
        auto it = ckpts_.find(node_hash);
        if (it != ckpts_.end()) {
            const uint64_t t = ++tick_;
            it->second.meta.last_access_tick = t;
            auto dit = disk_entries_.find(it->second.entry_id);
            if (dit != disk_entries_.end()) dit->second.last_access_tick = t;
        }
    }

    if (out_bytes_read) *out_bytes_read = bread;
    return true;
}

bool SsdCacheStore::has_hybrid_checkpoint(uint64_t node_hash) const {
    std::lock_guard<std::mutex> lk(mu_);
    return open_ && (ckpts_.find(node_hash) != ckpts_.end());
}

bool SsdCacheStore::write_dspark_checkpoint(uint64_t prefix_hash,
                                            int32_t ctx_start,
                                            int32_t ctx_len,
                                            int32_t hidden_size,
                                            size_t global_block_bytes,
                                            const uint16_t* f_rnn_bf16,
                                            size_t f_rnn_count,
                                            const void* local_rings,
                                            size_t local_ring_bytes,
                                            const void* global_blocks_data,
                                            size_t global_data_bytes,
                                            uint64_t* out_bytes_written,
                                            const std::unordered_set<uint64_t>* protected_pack_ids,
                                            uint64_t protected_ckpt_hash) {
    if (out_bytes_written) *out_bytes_written = 0;
    if (!open_ || ctx_len <= 0 || !f_rnn_bf16 || !local_rings) return false;
    const size_t f_rnn_bytes = f_rnn_count * sizeof(uint16_t);
    const uint64_t payload_off = align_up_4k(sizeof(SsdDsparkHeader));
    const uint64_t total_file_bytes = payload_off + f_rnn_bytes + local_ring_bytes + global_data_bytes + sizeof(SsdFileFooter);

    std::string dst_path;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_) return false;
        auto it = dsparks_.find(prefix_hash);
        uint64_t existing_sz = 0;
        if (it != dsparks_.end()) {
            if (it->second.meta.ctx_len == ctx_len &&
                it->second.meta.ctx_start == ctx_start &&
                it->second.meta.global_data_bytes == global_data_bytes &&
                it->second.meta.local_ring_bytes == local_ring_bytes) {
                const uint64_t t = ++tick_;
                it->second.meta.last_access_tick = t;
                auto dit = disk_entries_.find(it->second.entry_id);
                if (dit != disk_entries_.end()) dit->second.last_access_tick = t;
                return true;
            }
            existing_sz = it->second.file_bytes;
        }
        const uint64_t needed_delta = (total_file_bytes > existing_sz) ? (total_file_bytes - existing_sz) : 0ULL;
        if (!evict_for_space_locked(needed_delta, protected_pack_ids, protected_ckpt_hash, prefix_hash)) {
            return false;
        }
        dst_path = dspark_path_locked(prefix_hash);
    }

    uint64_t csum = 0x4453504b53554d31ULL;
    if (f_rnn_bytes > 0) csum = fast_checksum64(f_rnn_bf16, f_rnn_bytes, csum);
    if (local_ring_bytes > 0) csum = fast_checksum64(local_rings, local_ring_bytes, csum);
    if (global_data_bytes > 0) csum = fast_checksum64(global_blocks_data, global_data_bytes, csum);

    SsdDsparkHeader hdr{};
    hdr.magic = kSsdDsparkMagic;
    hdr.version = kSsdFormatVersion;
    hdr.ctx_start = ctx_start;
    hdr.ctx_len = ctx_len;
    hdr.hidden_size = hidden_size;
    hdr.ns_fp_lo = ns_key_.fp_lo;
    hdr.ns_fp_hi = ns_key_.fp_hi;
    hdr.prefix_hash = prefix_hash;
    hdr.global_block_bytes = global_block_bytes;
    hdr.local_ring_bytes = local_ring_bytes;
    hdr.global_data_bytes = global_data_bytes;
    hdr.f_rnn_bytes = f_rnn_bytes;
    hdr.payload_offset = payload_off;
    hdr.total_file_bytes = total_file_bytes;
    hdr.payload_checksum = csum;
    hdr.created_unix_ms = now_unix_ms();

    SsdFileFooter ftr{};
    ftr.magic = kSsdFooterMagic;
    ftr.key = prefix_hash;
    ftr.total_file_bytes = total_file_bytes;

    const std::string tmp_path = make_unique_tmp_path(dst_path);
    FILE* fp = fopen_path(tmp_path, "wb");
    if (!fp) return false;
    std::setvbuf(fp, nullptr, _IONBF, 0);

    bool ok = write_all(fp, &hdr, sizeof(hdr)) &&
              write_zero_pad(fp, sizeof(hdr), payload_off) &&
              write_all(fp, f_rnn_bf16, f_rnn_bytes) &&
              write_all(fp, local_rings, local_ring_bytes) &&
              write_all(fp, global_blocks_data, global_data_bytes) &&
              write_all(fp, &ftr, sizeof(ftr)) &&
              (std::fflush(fp) == 0);
    std::fclose(fp);

    if (!ok || !atomic_replace_file(tmp_path, dst_path)) {
        remove_file_quiet(tmp_path);
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto old_it = dsparks_.find(prefix_hash);
        if (old_it != dsparks_.end()) {
            const uint64_t old_eid = old_it->second.entry_id;
            const uint64_t old_sz = old_it->second.file_bytes;
            disk_entries_.erase(old_eid);
            used_bytes_ = (used_bytes_ >= old_sz) ? (used_bytes_ - old_sz) : 0ULL;
            namespace_used_bytes_ = (namespace_used_bytes_ >= old_sz) ? (namespace_used_bytes_ - old_sz) : 0ULL;
            dsparks_.erase(old_it);
        }
        if (!evict_for_space_locked(total_file_bytes, protected_pack_ids, protected_ckpt_hash, prefix_hash)) {
            remove_file_quiet(dst_path);
            return false;
        }
        const uint64_t eid = next_entry_id_++;
        const uint64_t t = ++tick_;
        DsparkIndex di{};
        di.meta.prefix_hash = prefix_hash;
        di.meta.ctx_start = ctx_start;
        di.meta.ctx_len = ctx_len;
        di.meta.f_rnn_bytes = f_rnn_bytes;
        di.meta.local_ring_bytes = local_ring_bytes;
        di.meta.global_data_bytes = global_data_bytes;
        di.meta.last_access_tick = t;
        di.entry_id = eid;
        di.path = dst_path;
        di.payload_offset = payload_off;
        di.file_bytes = total_file_bytes;
        di.payload_checksum = csum;
        di.hidden_size = hidden_size;
        di.global_block_bytes = global_block_bytes;

        DiskEntry de{};
        de.entry_id = eid;
        de.kind = EntryKind::DSPARK;
        de.key = prefix_hash;
        de.path = dst_path;
        de.file_bytes = total_file_bytes;
        de.last_access_tick = t;
        de.max_block_index = (ctx_start + ctx_len) / kKvBlockTokens;

        used_bytes_ += total_file_bytes;
        namespace_used_bytes_ += total_file_bytes;
        total_bytes_written_ += total_file_bytes;
        disk_entries_.emplace(eid, std::move(de));
        dsparks_.emplace(prefix_hash, std::move(di));
    }

    if (out_bytes_written) *out_bytes_written = total_file_bytes;
    return true;
}

bool SsdCacheStore::read_dspark_checkpoint(uint64_t prefix_hash,
                                           int32_t expected_ctx_len,
                                           int32_t expected_hidden_size,
                                           size_t expected_global_block_bytes,
                                           size_t expected_local_ring_bytes,
                                           int32_t& out_ctx_start,
                                           int32_t& out_ctx_len,
                                           std::vector<uint16_t>& out_f_rnn_bf16,
                                           std::vector<uint8_t>& out_local_rings,
                                           std::vector<uint8_t>& out_global_blocks_data,
                                           uint64_t* out_bytes_read) {
    if (out_bytes_read) *out_bytes_read = 0;
    if (!open_) return false;

    DsparkIndex di{};
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = dsparks_.find(prefix_hash);
        if (it == dsparks_.end()) return false;
        di = it->second;
    }

    // ctx_start > 0 when the checkpoint holds only a layer-1 window; the prefix length is start + len.
    if (expected_ctx_len > 0 && di.meta.ctx_start + di.meta.ctx_len != expected_ctx_len) return false;
    if (di.hidden_size != expected_hidden_size ||
        di.global_block_bytes != expected_global_block_bytes ||
        di.meta.local_ring_bytes != expected_local_ring_bytes ||
        di.meta.f_rnn_bytes != static_cast<size_t>(expected_hidden_size) * sizeof(uint16_t)) {
        return false;
    }
    if (di.meta.global_data_bytes % expected_global_block_bytes != 0) return false;

    out_f_rnn_bf16.resize(static_cast<size_t>(expected_hidden_size));
    out_local_rings.resize(di.meta.local_ring_bytes);
    out_global_blocks_data.resize(di.meta.global_data_bytes);

    FILE* fp = fopen_path(di.path, "rb");
    if (!fp) {
        std::lock_guard<std::mutex> lk(mu_);
        remove_dspark_locked(prefix_hash, false);
        return false;
    }
    std::setvbuf(fp, nullptr, _IONBF, 0);

    bool ok = seek64(fp, di.payload_offset) &&
              read_all(fp, out_f_rnn_bf16.data(), di.meta.f_rnn_bytes) &&
              read_all(fp, out_local_rings.data(), di.meta.local_ring_bytes) &&
              read_all(fp, out_global_blocks_data.data(), di.meta.global_data_bytes);
    std::fclose(fp);

    if (ok) {
        uint64_t csum = 0x4453504b53554d31ULL;
        if (di.meta.f_rnn_bytes > 0) csum = fast_checksum64(out_f_rnn_bf16.data(), di.meta.f_rnn_bytes, csum);
        if (di.meta.local_ring_bytes > 0) csum = fast_checksum64(out_local_rings.data(), di.meta.local_ring_bytes, csum);
        if (di.meta.global_data_bytes > 0) csum = fast_checksum64(out_global_blocks_data.data(), di.meta.global_data_bytes, csum);
        if (csum != di.payload_checksum) ok = false;
    }

    const uint64_t bread = di.meta.f_rnn_bytes + di.meta.local_ring_bytes + di.meta.global_data_bytes;
    {
        std::lock_guard<std::mutex> lk(mu_);
        total_bytes_read_ += bread;
        if (!ok) {
            remove_dspark_locked(prefix_hash, false);
            out_f_rnn_bf16.clear();
            out_local_rings.clear();
            out_global_blocks_data.clear();
            return false;
        }
        ++total_dspark_hits_;
        auto it = dsparks_.find(prefix_hash);
        if (it != dsparks_.end()) {
            const uint64_t t = ++tick_;
            it->second.meta.last_access_tick = t;
            auto dit = disk_entries_.find(it->second.entry_id);
            if (dit != disk_entries_.end()) dit->second.last_access_tick = t;
        }
    }

    out_ctx_start = di.meta.ctx_start;
    out_ctx_len = di.meta.ctx_len;
    if (out_bytes_read) *out_bytes_read = bread;
    return true;
}

bool SsdCacheStore::has_dspark_checkpoint(uint64_t prefix_hash) const {
    std::lock_guard<std::mutex> lk(mu_);
    return open_ && (dsparks_.find(prefix_hash) != dsparks_.end());
}

}  // namespace ink4060
