#include "cache/prefix_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#else
#include <unistd.h>
#endif

namespace ink4060 {

namespace {

void query_system_ram(uint64_t& total_phys, uint64_t& avail_phys) {
    total_phys = 0;
    avail_phys = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        total_phys = static_cast<uint64_t>(ms.ullTotalPhys);
        avail_phys = static_cast<uint64_t>(ms.ullAvailPhys);
    }
#elif defined(__APPLE__)
    uint64_t memsize = 0;
    size_t sz = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &sz, nullptr, 0) == 0) {
        total_phys = memsize;
    }
    vm_size_t page_size = 0;
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_page_size(mach_host_self(), &page_size) == KERN_SUCCESS &&
        host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
        avail_phys = static_cast<uint64_t>(vm_stat.free_count + vm_stat.inactive_count) * static_cast<uint64_t>(page_size);
    }
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_sz = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_sz > 0) {
        total_phys = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_sz);
    }
#ifdef _SC_AVPHYS_PAGES
    long av_pages = sysconf(_SC_AVPHYS_PAGES);
    if (av_pages > 0 && page_sz > 0) {
        avail_phys = static_cast<uint64_t>(av_pages) * static_cast<uint64_t>(page_sz);
    }
#endif
#endif
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

}  // namespace

uint64_t hash_token_block(uint64_t parent_hash, const int32_t* tokens_16) {
    uint64_t h = splitmix64(parent_hash ^ 0x494e4b3430363031ULL);  // "INK40601"
    for (int i = 0; i < kKvBlockTokens; ++i) {
        h = splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(tokens_16[i])) +
                            static_cast<uint64_t>(i) * 0x517cc1b727220a95ULL));
    }
    return h == 0 ? 1ULL : h;
}

AutoRamCacheBudget compute_auto_ram_cache_budget(bool has_explicit_mib,
                                                 size_t explicit_ram_cache_mib,
                                                 double fraction_of_total_ram) {
    AutoRamCacheBudget res{};
    query_system_ram(res.total_phys_bytes, res.avail_phys_bytes);
    if (has_explicit_mib) {
        res.auto_sized = false;
        res.budget_bytes = explicit_ram_cache_mib * 1024ULL * 1024ULL;
        return res;
    }

    res.auto_sized = true;
    const double frac = std::clamp(fraction_of_total_ram, 0.05, 0.75);
    uint64_t target = (res.total_phys_bytes > 0)
                          ? static_cast<uint64_t>(std::llround(static_cast<double>(res.total_phys_bytes) * frac))
                          : (2048ULL * 1024ULL * 1024ULL);

    // Safety guard: never starve OS or active runtime buffers when available physical RAM is tight
    if (res.avail_phys_bytes > 0) {
        const uint64_t os_reserve = std::min<uint64_t>(2048ULL * 1024ULL * 1024ULL, res.total_phys_bytes / 6ULL);
        const uint64_t max_safe = (res.avail_phys_bytes > os_reserve)
                                      ? (res.avail_phys_bytes - os_reserve)
                                      : (256ULL * 1024ULL * 1024ULL);
        if (target > max_safe) {
            target = std::max<uint64_t>(256ULL * 1024ULL * 1024ULL, max_safe);
            res.clamped_by_avail = true;
        }
    }

    // Align cleanly to 1 MiB
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    target = (target / kMiB) * kMiB;
    res.budget_bytes = static_cast<size_t>(std::max<uint64_t>(256ULL * kMiB, target));
    return res;
}

PrefixCache::PrefixCache(DynamicKvPool& pool, size_t ram_budget_bytes)
    : pool_(pool), ram_budget_bytes_(ram_budget_bytes) {}

PrefixCache::~PrefixCache() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& kv : nodes_) {
        free_node_storage_locked(kv.second);
    }
    nodes_.clear();
    vram_node_hashes_.clear();
    ram_node_hashes_.clear();
    pack_to_nodes_.clear();
}

void PrefixCache::update_node_index_sets_locked(const CachedNode& node) {
    if (node.loc == BlockLocation::VRAM && node.vram_block_id != kInvalidBlock) {
        vram_node_hashes_.insert(node.hash);
    } else {
        vram_node_hashes_.erase(node.hash);
    }
    if (node.ram_block_ptr != nullptr || node.ckpt_in_ram) {
        ram_node_hashes_.insert(node.hash);
    } else {
        ram_node_hashes_.erase(node.hash);
    }
}

void PrefixCache::bind_node_pack_locked(CachedNode& node, uint64_t pack_id, uint32_t slot_index) {
    if (node.ssd_pack_id == pack_id && node.ssd_slot_index == slot_index) return;
    if (node.ssd_pack_id != 0) unbind_node_pack_locked(node);
    node.ssd_pack_id = pack_id;
    node.ssd_slot_index = slot_index;
    if (pack_id != 0) {
        pack_to_nodes_[pack_id].push_back(node.hash);
    }
}

void PrefixCache::unbind_node_pack_locked(CachedNode& node) {
    const uint64_t old_pid = node.ssd_pack_id;
    node.ssd_pack_id = 0;
    node.ssd_slot_index = 0;
    if (old_pid == 0) return;
    auto it = pack_to_nodes_.find(old_pid);
    if (it != pack_to_nodes_.end()) {
        auto& vec = it->second;
        vec.erase(std::remove(vec.begin(), vec.end(), node.hash), vec.end());
        if (vec.empty()) pack_to_nodes_.erase(it);
    }
}

void PrefixCache::free_node_checkpoint_ram_locked(CachedNode& node, bool clear_ssd_flag) {
    if (node.ckpt.swa_tail_ram) {
        pool_.backend().free_pinned_ram(node.ckpt.swa_tail_ram);
        ram_used_bytes_ -= node.ckpt.swa_tail_bytes;
        node.ckpt.swa_tail_ram = nullptr;
    }
    if (node.ckpt.conv_state_ram) {
        pool_.backend().free_pinned_ram(node.ckpt.conv_state_ram);
        ram_used_bytes_ -= node.ckpt.conv_state_bytes;
        node.ckpt.conv_state_ram = nullptr;
    }
    node.ckpt_in_ram = false;
    if (clear_ssd_flag) {
        node.ckpt_on_ssd = false;
    }
    node.has_checkpoint = node.ckpt_in_ram || node.ckpt_on_ssd;
    if (!node.has_checkpoint) {
        node.ckpt = HybridCheckpoint{};
    }
    update_node_index_sets_locked(node);
}

void PrefixCache::free_node_storage_locked(CachedNode& node) {
    free_node_checkpoint_ram_locked(node, true);
    if (node.loc == BlockLocation::VRAM && node.vram_block_id != kInvalidBlock) {
        pool_.release_vram_block(node.vram_block_id);
        node.vram_block_id = kInvalidBlock;
    }
    if (node.ram_block_ptr) {
        pool_.backend().free_pinned_ram(node.ram_block_ptr);
        ram_used_bytes_ -= pool_.layout().global_block_bytes();
        node.ram_block_ptr = nullptr;
    }
    vram_node_hashes_.erase(node.hash);
    ram_node_hashes_.erase(node.hash);
    unbind_node_pack_locked(node);
}

void PrefixCache::prune_node_subtree_locked(uint64_t root_hash) {
    auto it = nodes_.find(root_hash);
    if (it == nodes_.end()) return;

    // Collect entire subtree iteratively (avoid deep recursion on 10,000-block 150K chains!)
    std::vector<uint64_t> stack;
    std::vector<uint64_t> to_erase;
    stack.push_back(root_hash);
    while (!stack.empty()) {
        const uint64_t cur = stack.back();
        stack.pop_back();
        auto nit = nodes_.find(cur);
        if (nit == nodes_.end()) continue;
        to_erase.push_back(cur);
        for (uint64_t ch : nit->second.children) {
            stack.push_back(ch);
        }
    }

    const uint64_t root_parent = it->second.parent_hash;
    if (root_parent != 0) {
        auto pit = nodes_.find(root_parent);
        if (pit != nodes_.end()) pit->second.children.erase(root_hash);
    }

    for (uint64_t h : to_erase) {
        auto nit = nodes_.find(h);
        if (nit == nodes_.end()) continue;
        free_node_storage_locked(nit->second);
        nodes_.erase(nit);
    }
}

void PrefixCache::reconcile_ssd_evictions_locked() {
    if (!ssd_store_) return;
    std::vector<uint64_t> ev_packs;
    std::vector<uint64_t> ev_ckpts;
    ssd_store_->drain_evictions(ev_packs, ev_ckpts);

    for (uint64_t ch : ev_ckpts) {
        auto it = nodes_.find(ch);
        if (it == nodes_.end()) continue;
        it->second.ckpt_on_ssd = false;
        it->second.has_checkpoint = it->second.ckpt_in_ram;
        if (!it->second.has_checkpoint) {
            it->second.ckpt = HybridCheckpoint{};
        }
    }

    std::vector<uint64_t> prune_roots;
    for (uint64_t pid : ev_packs) {
        auto pit = pack_to_nodes_.find(pid);
        if (pit == pack_to_nodes_.end()) continue;
        std::vector<uint64_t> hashes = std::move(pit->second);
        pack_to_nodes_.erase(pit);

        for (uint64_t h : hashes) {
            auto nit = nodes_.find(h);
            if (nit == nodes_.end()) continue;
            if (nit->second.ssd_pack_id == pid) {
                nit->second.ssd_pack_id = 0;
                nit->second.ssd_slot_index = 0;
                if (nit->second.loc == BlockLocation::SSD_OFFLOADED) {
                    prune_roots.push_back(h);
                }
            }
        }
    }

    for (uint64_t rh : prune_roots) {
        prune_node_subtree_locked(rh);
    }
}

void PrefixCache::collect_protected_pack_ids_locked(const std::unordered_set<uint64_t>* protected_hashes,
                                                    std::unordered_set<uint64_t>& out_packs) const {
    if (protected_hashes) {
        detail::collect_chain_pack_ids(
            *protected_hashes,
            [&](uint64_t h, uint64_t& parent_hash, uint64_t& pack_id) {
                auto it = nodes_.find(h);
                if (it == nodes_.end()) return false;
                parent_hash = it->second.parent_hash;
                pack_id = it->second.ssd_pack_id;
                return true;
            },
            out_packs);
    }
    // Also protect packs backing any active VRAM-referenced nodes (avoid evicting live ancestor packs)
    for (uint64_t vh : vram_node_hashes_) {
        auto it = nodes_.find(vh);
        if (it != nodes_.end() && it->second.vram_block_id != kInvalidBlock &&
            pool_.block_refcount(it->second.vram_block_id) > 1) {
            if (it->second.ssd_pack_id != 0) out_packs.insert(it->second.ssd_pack_id);
        }
    }
}

void PrefixCache::restore_checkpoint_to_slot(ActiveLocalSlot* slot,
                                             const void* swa_ram,
                                             const void* conv_ram,
                                             int swa_tail_len,
                                             size_t swa_tail_bytes,
                                             size_t conv_state_bytes) const {
    const KvLayout& layout = pool_.layout();
    if (conv_state_bytes > 0 && conv_ram) {
        pool_.backend().copy_h2d(slot->conv_state_vram, conv_ram, conv_state_bytes);
    }
    if (swa_tail_len == layout.sliding_window && swa_tail_bytes > 0 && swa_ram) {
        pool_.backend().copy_h2d(slot->swa_rings_vram, swa_ram, swa_tail_bytes);
    } else if (swa_tail_len > 0 && swa_ram) {
        const size_t tok_bytes = layout.bytes_per_token_per_visit();
        const size_t copy_per_visit = static_cast<size_t>(swa_tail_len) * tok_bytes;
        const size_t dst_stride = static_cast<size_t>(layout.sliding_window) * tok_bytes;
        const auto* src_base = static_cast<const uint8_t*>(swa_ram);
        auto* dst_base = static_cast<uint8_t*>(slot->swa_rings_vram);
        for (int lv = 0; lv < layout.num_local_visits; ++lv) {
            pool_.backend().copy_h2d(dst_base + static_cast<size_t>(lv) * dst_stride,
                                     src_base + static_cast<size_t>(lv) * copy_per_visit,
                                     copy_per_visit);
        }
    }
}

size_t PrefixCache::attach_ssd_store(std::shared_ptr<SsdCacheStore> store, bool write_through) {
    std::lock_guard<std::mutex> lk(mu_);
    ssd_store_ = std::move(store);
    ssd_write_through_ = write_through;
    if (!ssd_store_ || !ssd_store_->is_open()) return 0;

    // Hydrate persisted prefix blocks from SSD, keeping only nodes with intact parent chains back to root.
    const auto all_blocks = ssd_store_->list_blocks();
    std::unordered_map<uint64_t, SsdBlockMeta> cand_map;
    cand_map.reserve(all_blocks.size());
    for (const auto& bm : all_blocks) {
        auto it = cand_map.find(bm.hash);
        if (it == cand_map.end() || bm.last_access_tick >= it->second.last_access_tick) {
            cand_map[bm.hash] = bm;
        }
    }

    // Memoized chain validation (0=unknown, 1=visiting, 2=valid, 3=invalid)
    std::unordered_map<uint64_t, uint8_t> valid_state;
    valid_state.reserve(cand_map.size());
    std::vector<uint64_t> chain;
    for (const auto& kv : cand_map) {
        uint64_t cur = kv.first;
        if (valid_state[cur] != 0) continue;
        chain.clear();
        bool ok = false;
        while (true) {
            auto st_it = valid_state.find(cur);
            if (st_it != valid_state.end() && st_it->second != 0) {
                ok = (st_it->second == 2);
                break;
            }
            auto cit = cand_map.find(cur);
            if (cit == cand_map.end()) {
                // Also accept parent already in memory (`nodes_`)
                auto nit = nodes_.find(cur);
                ok = (nit != nodes_.end());
                break;
            }
            valid_state[cur] = 1;
            chain.push_back(cur);
            const SsdBlockMeta& bm = cit->second;
            if (bm.block_index == 0) {
                ok = (bm.parent_hash == 0);
                break;
            }
            if (bm.parent_hash == 0) {
                ok = false;
                break;
            }
            // Check parent block_index matches bm.block_index - 1
            auto pcit = cand_map.find(bm.parent_hash);
            if (pcit != cand_map.end()) {
                if (pcit->second.block_index != bm.block_index - 1) {
                    ok = false;
                    break;
                }
            } else {
                auto pnit = nodes_.find(bm.parent_hash);
                if (pnit == nodes_.end() || pnit->second.block_index != bm.block_index - 1) {
                    ok = false;
                    break;
                }
            }
            cur = bm.parent_hash;
        }
        const uint8_t final_st = ok ? 2 : 3;
        for (uint64_t h : chain) valid_state[h] = final_st;
    }

    size_t restored_nodes = 0;
    uint64_t max_tick = clock_;
    for (const auto& kv : cand_map) {
        if (valid_state[kv.first] != 2) continue;
        const SsdBlockMeta& bm = kv.second;
        auto existing = nodes_.find(bm.hash);
        if (existing != nodes_.end()) {
            // Node already in RAM/VRAM: just bind its SSD pack metadata!
            if (existing->second.ssd_pack_id == 0) {
                bind_node_pack_locked(existing->second, bm.pack_id, bm.slot_index);
            }
            continue;
        }
        CachedNode node{};
        node.hash = bm.hash;
        node.parent_hash = bm.parent_hash;
        node.block_index = bm.block_index;
        std::memcpy(node.tokens, bm.tokens, sizeof(node.tokens));
        node.loc = BlockLocation::SSD_OFFLOADED;
        node.vram_block_id = kInvalidBlock;
        node.ram_block_ptr = nullptr;
        node.last_access_tick = bm.last_access_tick;
        if (bm.last_access_tick > max_tick) max_tick = bm.last_access_tick;

        auto [ins_it, inserted] = nodes_.emplace(bm.hash, std::move(node));
        if (inserted) {
            bind_node_pack_locked(ins_it->second, bm.pack_id, bm.slot_index);
            ++restored_nodes;
        }
    }
    clock_ = max_tick + 1;

    // Wire parent -> child links for all restored nodes
    for (const auto& kv : cand_map) {
        if (valid_state[kv.first] != 2) continue;
        const SsdBlockMeta& bm = kv.second;
        if (bm.parent_hash != 0) {
            auto pit = nodes_.find(bm.parent_hash);
            if (pit != nodes_.end()) pit->second.children.insert(bm.hash);
        }
    }

    // Attach persisted HybridCheckpoints from SSD
    const auto all_ckpts = ssd_store_->list_checkpoints();
    for (const auto& cm : all_ckpts) {
        auto nit = nodes_.find(cm.node_hash);
        if (nit == nodes_.end()) continue;
        CachedNode& n = nit->second;
        if (cm.pos != (n.block_index + 1) * kKvBlockTokens) continue;
        n.ckpt_on_ssd = true;
        n.has_checkpoint = true;
        if (!n.ckpt_in_ram) {
            n.ckpt.pos = cm.pos;
            n.ckpt.swa_tail_len = cm.swa_tail_len;
            n.ckpt.swa_tail_bytes = cm.swa_tail_bytes;
            n.ckpt.conv_state_bytes = cm.conv_state_bytes;
            n.ckpt.swa_tail_ram = nullptr;
            n.ckpt.conv_state_ram = nullptr;
        }
    }

    return restored_nodes;
}

bool PrefixCache::has_ssd_store() const {
    std::lock_guard<std::mutex> lk(mu_);
    return ssd_store_ != nullptr && ssd_store_->is_open();
}

void PrefixCache::flush_ssd() {
    std::shared_ptr<SsdCacheStore> s;
    {
        std::lock_guard<std::mutex> lk(mu_);
        s = ssd_store_;
    }
    if (s) s->flush();
}

void PrefixCache::reconcile_ssd_evictions() {
    std::lock_guard<std::mutex> lk(mu_);
    reconcile_ssd_evictions_locked();
}

void PrefixCache::collect_prefix_ssd_protection(const std::vector<int32_t>& tokens,
                                                std::unordered_set<uint64_t>& out_packs,
                                                uint64_t& out_ckpt_hash) const {
    out_packs.clear();
    out_ckpt_hash = 0;
    const size_t full_blocks = tokens.size() / kKvBlockTokens;
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t parent_h = 0;
    uint64_t last_h = 0;
    for (size_t b = 0; b < full_blocks; ++b) {
        const int32_t* blk_toks = tokens.data() + b * kKvBlockTokens;
        const uint64_t h = hash_token_block(parent_h, blk_toks);
        auto it = nodes_.find(h);
        if (it == nodes_.end()) break;
        if (it->second.parent_hash != parent_h ||
            std::memcmp(it->second.tokens, blk_toks, sizeof(it->second.tokens)) != 0) {
            break;
        }
        if (it->second.ssd_pack_id != 0) out_packs.insert(it->second.ssd_pack_id);
        last_h = h;
        parent_h = h;
    }
    if (last_h != 0) {
        auto it = nodes_.find(last_h);
        if (it != nodes_.end() && it->second.ckpt_on_ssd) {
            out_ckpt_hash = last_h;
        }
    }
    // Also protect packs backing any active VRAM-referenced nodes
    for (uint64_t vh : vram_node_hashes_) {
        auto it = nodes_.find(vh);
        if (it != nodes_.end() && it->second.vram_block_id != kInvalidBlock &&
            pool_.block_refcount(it->second.vram_block_id) > 1) {
            if (it->second.ssd_pack_id != 0) out_packs.insert(it->second.ssd_pack_id);
        }
    }
}

bool PrefixCache::ensure_ram_budget_locked(size_t needed_bytes,
                                           const std::unordered_set<uint64_t>* protected_hashes) {
    if (needed_bytes > ram_budget_bytes_) return false;
    if (ram_used_bytes_ + needed_bytes <= ram_budget_bytes_) return true;
    const size_t deficit = (ram_used_bytes_ + needed_bytes) - ram_budget_bytes_;
    evict_ram_lru_locked(deficit, protected_hashes);
    return (ram_used_bytes_ + needed_bytes <= ram_budget_bytes_);
}

size_t PrefixCache::evict_ram_lru_locked(size_t needed_bytes,
                                         const std::unordered_set<uint64_t>* protected_hashes) {
    size_t freed_bytes = 0;

    // Tier-2 SSD Offload Path: demote oldest RAM-held blocks & checkpoints cleanly to SSD
    // WITHOUT erasing tree nodes or losing cached prefixes!
    if (ssd_store_ && ssd_store_->is_open() && !ram_node_hashes_.empty()) {
        struct RamCand {
            uint64_t hash = 0;
            uint64_t tick = 0;
            int depth = 0;
        };
        std::vector<RamCand> cands;
        cands.reserve(ram_node_hashes_.size());
        for (uint64_t h : ram_node_hashes_) {
            if (protected_hashes && protected_hashes->count(h)) continue;
            auto it = nodes_.find(h);
            if (it == nodes_.end()) continue;
            cands.push_back(RamCand{h, it->second.last_access_tick, it->second.block_index});
        }
        std::sort(cands.begin(), cands.end(), [](const RamCand& a, const RamCand& b) {
            if (a.tick != b.tick) return a.tick < b.tick;
            return a.depth > b.depth;  // deepest first on tied tick -> keep shared roots in RAM!
        });

        std::unordered_set<uint64_t> prot_packs;
        collect_protected_pack_ids_locked(protected_hashes, prot_packs);

        // Batch-write any unpersisted RAM blocks among candidates up to covering needed_bytes
        const size_t gblk_bytes = pool_.layout().global_block_bytes();
        const size_t max_blks_per_pack = std::max<size_t>(1, SsdCacheStore::kMaxPackPayloadBytes / gblk_bytes);
        std::vector<SsdWriteBlockInput> unpersisted;
        size_t planned_free = 0;
        for (const auto& c : cands) {
            if (planned_free >= needed_bytes) break;
            auto it = nodes_.find(c.hash);
            if (it == nodes_.end()) continue;
            const CachedNode& n = it->second;
            if (n.ckpt_in_ram) {
                planned_free += n.ckpt.swa_tail_bytes + n.ckpt.conv_state_bytes;
            }
            if (n.loc == BlockLocation::RAM_PARKED && n.ram_block_ptr != nullptr) {
                if (n.ssd_pack_id == 0) {
                    SsdWriteBlockInput inp{};
                    inp.hash = n.hash;
                    inp.parent_hash = n.parent_hash;
                    inp.block_index = n.block_index;
                    std::memcpy(inp.tokens, n.tokens, sizeof(inp.tokens));
                    inp.ram_ptr = n.ram_block_ptr;
                    unpersisted.push_back(inp);
                }
                planned_free += gblk_bytes;
            }
        }
        for (size_t base = 0; base < unpersisted.size(); base += max_blks_per_pack) {
            const size_t cnt = std::min<size_t>(max_blks_per_pack, unpersisted.size() - base);
            std::vector<SsdWriteBlockInput> chunk(unpersisted.begin() + static_cast<ptrdiff_t>(base),
                                                  unpersisted.begin() + static_cast<ptrdiff_t>(base + cnt));
            uint64_t pack_id = 0;
            if (ssd_store_->write_block_pack(pool_, chunk, &prot_packs, pack_id)) {
                prot_packs.insert(pack_id);
                for (uint32_t s = 0; s < static_cast<uint32_t>(chunk.size()); ++s) {
                    auto nit = nodes_.find(chunk[s].hash);
                    if (nit != nodes_.end()) bind_node_pack_locked(nit->second, pack_id, s);
                }
            } else {
                break;
            }
        }

        if (!unpersisted.empty()) {
            // Reconcile immediately so we never demote a RAM block onto a pack evicted by write_block_pack above!
            reconcile_ssd_evictions_locked();
        }

        // Now release RAM on sorted candidates (zero disk I/O for already-persisted nodes!)
        for (const auto& c : cands) {
            if (freed_bytes >= needed_bytes) break;
            auto it = nodes_.find(c.hash);
            if (it == nodes_.end()) continue;

            if (it->second.ckpt_in_ram) {
                bool wrote_ckpt = false;
                if (!it->second.ckpt_on_ssd) {
                    if (ssd_store_->write_hybrid_checkpoint(it->second.hash, it->second.ckpt.pos,
                                                            it->second.ckpt.swa_tail_len,
                                                            it->second.ckpt.swa_tail_ram, it->second.ckpt.swa_tail_bytes,
                                                            it->second.ckpt.conv_state_ram, it->second.ckpt.conv_state_bytes,
                                                            &prot_packs)) {
                        it->second.ckpt_on_ssd = true;
                        wrote_ckpt = true;
                    }
                }
                if (it->second.ckpt_on_ssd) {
                    const size_t before = ram_used_bytes_;
                    free_node_checkpoint_ram_locked(it->second, /*clear_ssd_flag=*/false);
                    freed_bytes += (before - ram_used_bytes_);
                    ++total_ram_to_ssd_offloads_;
                }
                if (wrote_ckpt) {
                    reconcile_ssd_evictions_locked();
                    it = nodes_.find(c.hash);
                    if (it == nodes_.end()) continue;
                }
            }

            CachedNode& n = it->second;
            if (freed_bytes < needed_bytes && n.loc == BlockLocation::RAM_PARKED &&
                n.ram_block_ptr != nullptr && n.ssd_pack_id != 0) {
                pool_.backend().free_pinned_ram(n.ram_block_ptr);
                ram_used_bytes_ -= gblk_bytes;
                n.ram_block_ptr = nullptr;
                n.loc = BlockLocation::SSD_OFFLOADED;
                update_node_index_sets_locked(n);
                freed_bytes += gblk_bytes;
                ++total_ram_to_ssd_offloads_;
            }
        }
        reconcile_ssd_evictions_locked();
        if (freed_bytes >= needed_bytes) return freed_bytes;
    }

    // Pure 2-tier RAM fallback (or if SSD write failed / SSD budget < entry size):
    // drop oldest LRU leaves from RAM (exact original Priority-B semantics).
    while (freed_bytes < needed_bytes) {
        // Priority 1: oldest LRU leaf node holding RAM (and not actively referenced in VRAM).
        // Priority 2: oldest LRU non-leaf node holding a RAM HybridCheckpoint (shed checkpoint RAM only).
        // Priority 3: oldest idle unprotected VRAM-only leaf blocking a RAM-holding ancestor.
        uint64_t victim_hash = 0;
        uint64_t best_tick = UINT64_MAX;
        int best_depth = -1;
        int victim_kind = 0;  // 1=ram_leaf, 2=nonleaf_ckpt, 3=blocking_vram_leaf

        auto is_better = [&](int kind, uint64_t tick, int depth) {
            if (victim_hash == 0) return true;
            if (kind != victim_kind) return kind < victim_kind;
            if (tick != best_tick) return tick < best_tick;
            return depth > best_depth;
        };

        auto has_ram_ancestor = [&](uint64_t parent_h) {
            uint64_t cur = parent_h;
            while (cur != 0) {
                auto ait = nodes_.find(cur);
                if (ait == nodes_.end()) break;
                if (ait->second.ram_block_ptr != nullptr || ait->second.ckpt_in_ram) return true;
                cur = ait->second.parent_hash;
            }
            return false;
        };

        for (uint64_t rh : ram_node_hashes_) {
            if (protected_hashes && protected_hashes->count(rh)) continue;
            auto it = nodes_.find(rh);
            if (it == nodes_.end()) continue;
            const CachedNode& n = it->second;
            const bool active_vram = (n.loc == BlockLocation::VRAM && n.vram_block_id != kInvalidBlock &&
                                      pool_.block_refcount(n.vram_block_id) > 1);
            if (n.children.empty()) {
                if (active_vram) continue;
                if (is_better(1, n.last_access_tick, n.block_index)) {
                    victim_hash = n.hash;
                    best_tick = n.last_access_tick;
                    best_depth = n.block_index;
                    victim_kind = 1;
                }
            } else if (n.ckpt_in_ram) {
                if (is_better(2, n.last_access_tick, n.block_index)) {
                    victim_hash = n.hash;
                    best_tick = n.last_access_tick;
                    best_depth = n.block_index;
                    victim_kind = 2;
                }
            }
        }

        if (victim_hash == 0) {
            for (uint64_t vh : vram_node_hashes_) {
                if (protected_hashes && protected_hashes->count(vh)) continue;
                auto it = nodes_.find(vh);
                if (it == nodes_.end()) continue;
                const CachedNode& n = it->second;
                if (!n.children.empty()) continue;
                const bool active_vram = (n.vram_block_id != kInvalidBlock &&
                                          pool_.block_refcount(n.vram_block_id) > 1);
                if (active_vram) continue;
                if (has_ram_ancestor(n.parent_hash) &&
                    is_better(3, n.last_access_tick, n.block_index)) {
                    victim_hash = n.hash;
                    best_tick = n.last_access_tick;
                    best_depth = n.block_index;
                    victim_kind = 3;
                }
            }
        }

        if (victim_hash == 0) break;

        auto it = nodes_.find(victim_hash);
        if (it == nodes_.end()) break;

        if (victim_kind == 1 || victim_kind == 3) {
            const size_t before = ram_used_bytes_;
            const uint64_t parent = it->second.parent_hash;
            free_node_storage_locked(it->second);
            nodes_.erase(it);
            if (parent != 0) {
                auto pit = nodes_.find(parent);
                if (pit != nodes_.end()) pit->second.children.erase(victim_hash);
            }
            freed_bytes += (before - ram_used_bytes_);
            if (victim_kind == 1) ++total_ram_evictions_;
        } else {
            const size_t before = ram_used_bytes_;
            free_node_checkpoint_ram_locked(it->second, /*clear_ssd_flag=*/!it->second.ckpt_on_ssd);
            freed_bytes += (before - ram_used_bytes_);
            ++total_ram_evictions_;
        }
    }
    return freed_bytes;
}

size_t PrefixCache::evict_vram_to_ram_locked(size_t target_blocks,
                                             const std::unordered_set<uint64_t>* protected_hashes,
                                             bool vram_tier_only) {
    if (target_blocks == 0 || vram_node_hashes_.empty()) return 0;
    const size_t gblk_bytes = pool_.layout().global_block_bytes();
    size_t freed_vram = 0;

    auto tracked_used = [&]() -> size_t {
        const auto st = pool_.stats();
        return vram_tier_only ? st.used_vram_blocks : (st.used_vram_blocks + st.used_host_blocks);
    };

    // Collect idle VRAM candidates ONCE from vram_node_hashes_ (O(N_vram log N_vram), independent of SSD size!)
    struct VramCand {
        uint64_t hash = 0;
        uint64_t tick = 0;
        int depth = 0;
    };
    std::vector<VramCand> cands;
    cands.reserve(vram_node_hashes_.size());
    for (uint64_t h : vram_node_hashes_) {
        if (protected_hashes && protected_hashes->count(h)) continue;
        auto it = nodes_.find(h);
        if (it == nodes_.end()) continue;
        const CachedNode& n = it->second;
        if (n.loc != BlockLocation::VRAM || n.vram_block_id == kInvalidBlock) continue;
        if (vram_tier_only && pool_.is_host_block(n.vram_block_id)) continue;
        if (pool_.block_refcount(n.vram_block_id) > 1) continue;
        cands.push_back(VramCand{h, n.last_access_tick, n.block_index});
    }
    std::sort(cands.begin(), cands.end(), [](const VramCand& a, const VramCand& b) {
        if (a.tick != b.tick) return a.tick < b.tick;
        return a.depth > b.depth;  // deepest first on tied tick so shared roots stay resident!
    });

    for (const auto& cand : cands) {
        if (freed_vram >= target_blocks) break;
        const uint64_t best_hash = cand.hash;
        auto it = nodes_.find(best_hash);
        if (it == nodes_.end()) continue;
        if (it->second.loc != BlockLocation::VRAM || it->second.vram_block_id == kInvalidBlock) continue;
        if (vram_tier_only && pool_.is_host_block(it->second.vram_block_id)) continue;
        if (pool_.block_refcount(it->second.vram_block_id) > 1) continue;

        // Protect this node and its ancestors while freeing RAM budget if needed. The set is made only when a
        // step below reads it: a block that fits in the RAM budget needs no set, and the set costs one insert for
        // each ancestor (about 4,500 for a 72K-token prefix, for each of the 64 blocks of a prefill chunk).
        // nodes_ does not change between this point and the two places that make the set.
        std::unordered_set<uint64_t> prot;
        bool prot_made = false;
        auto make_prot = [&]() {
            if (prot_made) return;
            prot_made = true;
            if (protected_hashes) prot = *protected_hashes;
            for (uint64_t cur = best_hash; cur != 0;) {
                prot.insert(cur);
                auto ait = nodes_.find(cur);
                cur = (ait != nodes_.end()) ? ait->second.parent_hash : 0;
            }
        };

        const size_t used_before_ram_evict = tracked_used();
        bool have_ram = false;
        if (ram_budget_bytes_ >= gblk_bytes) {
            if (ram_used_bytes_ + gblk_bytes <= ram_budget_bytes_) {
                have_ram = true;
            } else {
                // Batch-free RAM (up to min(remaining, half RAM budget)) in one pass to avoid O(N^2) sorts!
                make_prot();
                const size_t rem_blks = target_blocks - freed_vram;
                const size_t max_batch = std::max<size_t>(1, (ram_budget_bytes_ / 2) / gblk_bytes);
                const size_t batch_bytes = std::min<size_t>(rem_blks, max_batch) * gblk_bytes;
                if (batch_bytes > gblk_bytes) {
                    (void)ensure_ram_budget_locked(batch_bytes, &prot);
                }
                have_ram = ensure_ram_budget_locked(gblk_bytes, &prot);
            }
        }
        const size_t used_after_ram_evict = tracked_used();
        if (used_before_ram_evict > used_after_ram_evict) {
            freed_vram += (used_before_ram_evict - used_after_ram_evict);
            if (freed_vram >= target_blocks) break;
        }

        it = nodes_.find(best_hash);
        if (it == nodes_.end() || it->second.loc != BlockLocation::VRAM ||
            it->second.vram_block_id == kInvalidBlock ||
            (vram_tier_only && pool_.is_host_block(it->second.vram_block_id)) ||
            pool_.block_refcount(it->second.vram_block_id) > 1) {
            continue;
        }

        if (have_ram) {
            void* ram_ptr = pool_.backend().alloc_pinned_ram(gblk_bytes);
            if (ram_ptr) {
                CachedNode& node = it->second;
                pool_.copy_block_to_ram(ram_ptr, node.vram_block_id);
                pool_.release_vram_block(node.vram_block_id);
                node.vram_block_id = kInvalidBlock;
                node.ram_block_ptr = ram_ptr;
                node.loc = BlockLocation::RAM_PARKED;
                ram_used_bytes_ += gblk_bytes;
                update_node_index_sets_locked(node);
                ++total_vram_to_ram_parks_;
                ++freed_vram;
                continue;
            }
        }

        // If RAM budget is 0 / exhausted AND SSD is attached:
        // persist unpersisted VRAM block to SSD if needed, then demote directly VRAM -> SSD_OFFLOADED!
        if (ssd_store_ && ssd_store_->is_open()) {
            if (it->second.ssd_pack_id == 0) {
                std::unordered_set<uint64_t> prot_packs;
                make_prot();
                collect_protected_pack_ids_locked(&prot, prot_packs);
                SsdWriteBlockInput inp{};
                inp.hash = it->second.hash;
                inp.parent_hash = it->second.parent_hash;
                inp.block_index = it->second.block_index;
                std::memcpy(inp.tokens, it->second.tokens, sizeof(inp.tokens));
                inp.vram_block_id = it->second.vram_block_id;
                uint64_t pack_id = 0;
                if (ssd_store_->write_block_pack(pool_, {inp}, &prot_packs, pack_id)) {
                    bind_node_pack_locked(it->second, pack_id, 0);
                }
                reconcile_ssd_evictions_locked();
                it = nodes_.find(best_hash);
                if (it == nodes_.end() || it->second.loc != BlockLocation::VRAM ||
                    it->second.vram_block_id == kInvalidBlock) {
                    continue;
                }
            }
            if (it->second.ssd_pack_id != 0) {
                CachedNode& node = it->second;
                pool_.release_vram_block(node.vram_block_id);
                node.vram_block_id = kInvalidBlock;
                node.loc = BlockLocation::SSD_OFFLOADED;
                update_node_index_sets_locked(node);
                ++total_ram_to_ssd_offloads_;
                ++freed_vram;
                continue;
            }
        }
    }

    // Final fallback (pure 2-tier RAM mode with exhausted RAM budget): drop oldest idle VRAM leaves directly.
    while (freed_vram < target_blocks) {
        uint64_t best_leaf_hash = 0;
        uint64_t best_leaf_tick = UINT64_MAX;
        int best_leaf_depth = -1;

        for (uint64_t h : vram_node_hashes_) {
            if (protected_hashes && protected_hashes->count(h)) continue;
            auto it = nodes_.find(h);
            if (it == nodes_.end()) continue;
            const CachedNode& n = it->second;
            if (!n.children.empty()) continue;
            if (n.loc != BlockLocation::VRAM || n.vram_block_id == kInvalidBlock) continue;
            if (vram_tier_only && pool_.is_host_block(n.vram_block_id)) continue;
            if (pool_.block_refcount(n.vram_block_id) > 1) continue;
            if (best_leaf_hash == 0 || n.last_access_tick < best_leaf_tick ||
                (n.last_access_tick == best_leaf_tick && n.block_index > best_leaf_depth)) {
                best_leaf_hash = n.hash;
                best_leaf_tick = n.last_access_tick;
                best_leaf_depth = n.block_index;
            }
        }

        if (best_leaf_hash == 0) break;
        auto lit = nodes_.find(best_leaf_hash);
        if (lit == nodes_.end()) break;
        const uint64_t parent = lit->second.parent_hash;
        free_node_storage_locked(lit->second);
        nodes_.erase(lit);
        if (parent != 0) {
            auto pit = nodes_.find(parent);
            if (pit != nodes_.end()) pit->second.children.erase(best_leaf_hash);
        }
        ++freed_vram;
    }

    return freed_vram;
}

size_t PrefixCache::evict_vram_to_ram(size_t target_blocks,
                                      const std::unordered_set<uint64_t>* protected_hashes,
                                      bool vram_tier_only) {
    std::lock_guard<std::mutex> lk(mu_);
    reconcile_ssd_evictions_locked();
    return evict_vram_to_ram_locked(target_blocks, protected_hashes, vram_tier_only);
}

size_t PrefixCache::evict_ram_lru(size_t needed_bytes,
                                  const std::unordered_set<uint64_t>* protected_hashes) {
    std::lock_guard<std::mutex> lk(mu_);
    reconcile_ssd_evictions_locked();
    return evict_ram_lru_locked(needed_bytes, protected_hashes);
}

PrefixAcquireResult PrefixCache::acquire_prefix(const std::vector<int32_t>& tokens, SequenceKvState& seq) {
    return acquire_prefix_impl(tokens, seq, nullptr);
}

std::unique_ptr<PrefixRestore> PrefixCache::acquire_prefix_async(const std::vector<int32_t>& tokens,
                                                                 SequenceKvState& seq,
                                                                 PrefixAcquireResult& out) {
    std::unique_ptr<PrefixRestore> restore;
    out = acquire_prefix_impl(tokens, seq, &restore);
    return restore;
}

PrefixAcquireResult PrefixCache::acquire_prefix_impl(const std::vector<int32_t>& tokens, SequenceKvState& seq,
                                                     std::unique_ptr<PrefixRestore>* out_restore) {
    PrefixAcquireResult res{};
    if (seq.local_slot_id < 0 && seq.virtual_slot_id < 0) {
        throw std::logic_error("PrefixCache::acquire_prefix requires an active local_slot_id or virtual_slot_id");
    }
    if (!seq.global_blocks.empty() || seq.num_tokens != 0) {
        throw std::logic_error("PrefixCache::acquire_prefix requires an empty SequenceKvState");
    }

    const size_t full_blocks = tokens.size() / kKvBlockTokens;
    if (full_blocks == 0) return res;

    std::lock_guard<std::mutex> lk(mu_);
    reconcile_ssd_evictions_locked();
    ++total_acquires_;

    std::vector<uint64_t> matched_hashes;
    matched_hashes.reserve(full_blocks);
    int best_ckpt_idx = -1;

    uint64_t parent_h = 0;
    for (size_t b = 0; b < full_blocks; ++b) {
        const int32_t* blk_toks = tokens.data() + b * kKvBlockTokens;
        const uint64_t h = hash_token_block(parent_h, blk_toks);
        auto it = nodes_.find(h);
        if (it == nodes_.end()) break;
        if (it->second.parent_hash != parent_h ||
            std::memcmp(it->second.tokens, blk_toks, sizeof(it->second.tokens)) != 0) {
            break;
        }
        matched_hashes.push_back(h);
        if (it->second.has_checkpoint) {
            best_ckpt_idx = static_cast<int>(b);
        }
        parent_h = h;
    }

    if (best_ckpt_idx < 0) {
        return res;
    }

    const size_t reuse_blocks = static_cast<size_t>(best_ckpt_idx + 1);
    std::unordered_set<uint64_t> protected_set(matched_hashes.begin(), matched_hashes.begin() + reuse_blocks);

    // Asynchronous mode (acquire_prefix_async): when the prefix needs an SSD read, this call only reserves the
    // blocks; another thread reads the data and restore_finish completes the acquire (and pins the slot).
    bool defer = false;
    if (out_restore && ssd_store_) {
        defer = !nodes_.at(matched_hashes[reuse_blocks - 1]).ckpt_in_ram;
        for (size_t b = 0; b < reuse_blocks && !defer; ++b) {
            defer = (nodes_.at(matched_hashes[b]).loc == BlockLocation::SSD_OFFLOADED);
        }
    }

    ActiveLocalSlot* slot = defer ? nullptr : seq.pin_active_slot(pool_);
    if (!defer && !slot) return PrefixAcquireResult{};

    // Pre-reserve all VRAM blocks required for promoting RAM-parked & SSD-offloaded nodes
    // so any failure leaves ZERO partial promotions or leaked blocks.
    size_t need_promote = 0;
    for (size_t b = 0; b < reuse_blocks; ++b) {
        const BlockLocation loc = nodes_.at(matched_hashes[b]).loc;
        if (loc == BlockLocation::RAM_PARKED || loc == BlockLocation::SSD_OFFLOADED) {
            ++need_promote;
        }
    }

    std::vector<BlockId> reserved_vram;
    reserved_vram.reserve(need_promote);
    for (size_t i = 0; i < need_promote; ++i) {
        // Prefer fast Tier-0 VRAM by evicting idle Tier-0 blocks BEFORE falling back to slow Tier-1 Host RAM.
        BlockId bid = pool_.alloc_vram_only_block();
        if (bid == kInvalidBlock) {
            if (evict_vram_to_ram_locked(need_promote - i, &protected_set, /*vram_tier_only=*/true) > 0) {
                bid = pool_.alloc_vram_only_block();
            }
        }
        if (bid == kInvalidBlock) {
            bid = pool_.alloc_host_only_block();
        }
        if (bid == kInvalidBlock) {
            evict_vram_to_ram_locked(need_promote - i, &protected_set, /*vram_tier_only=*/false);
            bid = pool_.alloc_vram_block();
        }
        if (bid == kInvalidBlock) {
            for (BlockId rb : reserved_vram) pool_.release_vram_block(rb);
            return PrefixAcquireResult{};
        }
        reserved_vram.push_back(bid);
    }

    // Assign reserved BlockIds for each promoted node (RAM or SSD) without mutating nodes_ yet!
    std::vector<BlockId> assigned_bid(reuse_blocks, kInvalidBlock);
    std::vector<SsdReadBlockReq> ssd_reqs;
    size_t res_cursor = 0;
    for (size_t b = 0; b < reuse_blocks; ++b) {
        const CachedNode& node = nodes_.at(matched_hashes[b]);
        if (node.loc == BlockLocation::RAM_PARKED) {
            assigned_bid[b] = reserved_vram[res_cursor++];
        } else if (node.loc == BlockLocation::SSD_OFFLOADED) {
            const BlockId bid = reserved_vram[res_cursor++];
            assigned_bid[b] = bid;
            ssd_reqs.push_back(SsdReadBlockReq{node.hash, node.ssd_pack_id, node.ssd_slot_index, bid});
        }
    }

    if (defer) {
        *out_restore = begin_restore_locked(matched_hashes, reuse_blocks, assigned_bid, std::move(ssd_reqs));
        return res;
    }

    // Phase 1 (Fallible SSD I/O): read all SSD-offloaded blocks + SSD HybridCheckpoint BEFORE mutating nodes_!
    if (!ssd_reqs.empty()) {
        if (!ssd_store_ || !ssd_store_->read_blocks_to_pool(pool_, ssd_reqs)) {
            for (BlockId rb : reserved_vram) pool_.release_vram_block(rb);
            reconcile_ssd_evictions_locked();
            return PrefixAcquireResult{};
        }
    }

    CachedNode& ckpt_node_ref = nodes_.at(matched_hashes[reuse_blocks - 1]);
    void* ssd_ckpt_swa = nullptr;
    void* ssd_ckpt_conv = nullptr;
    bool loaded_ckpt_from_ssd = false;
    if (!ckpt_node_ref.ckpt_in_ram) {
        const size_t swa_b = ckpt_node_ref.ckpt.swa_tail_bytes;
        const size_t conv_b = ckpt_node_ref.ckpt.conv_state_bytes;
        ssd_ckpt_swa = (swa_b > 0) ? pool_.backend().alloc_pinned_ram(swa_b) : nullptr;
        ssd_ckpt_conv = (conv_b > 0) ? pool_.backend().alloc_pinned_ram(conv_b) : nullptr;
        bool ckpt_ok = (swa_b == 0 || ssd_ckpt_swa != nullptr) &&
                       (conv_b == 0 || ssd_ckpt_conv != nullptr) &&
                       ssd_store_ != nullptr &&
                       ssd_store_->read_hybrid_checkpoint(ckpt_node_ref.hash, ckpt_node_ref.ckpt.pos,
                                                          ssd_ckpt_swa, swa_b,
                                                          ssd_ckpt_conv, conv_b);
        if (!ckpt_ok) {
            pool_.backend().free_pinned_ram(ssd_ckpt_swa);
            pool_.backend().free_pinned_ram(ssd_ckpt_conv);
            for (BlockId rb : reserved_vram) pool_.release_vram_block(rb);
            reconcile_ssd_evictions_locked();
            return PrefixAcquireResult{};
        }
        loaded_ckpt_from_ssd = true;
    }

    // Phase 2 (Infallible Commit): promote all nodes, restore checkpoint to VRAM slot, update stats.
    const size_t gblk_bytes = pool_.layout().global_block_bytes();
    const uint64_t now_tick = ++clock_;
    std::vector<BlockId> acquired_vram;
    acquired_vram.reserve(reuse_blocks);

    for (size_t b = 0; b < reuse_blocks; ++b) {
        CachedNode& node = nodes_.at(matched_hashes[b]);
        if (node.loc == BlockLocation::RAM_PARKED) {
            const BlockId new_bid = assigned_bid[b];
            pool_.copy_ram_to_block(new_bid, node.ram_block_ptr);
            pool_.backend().free_pinned_ram(node.ram_block_ptr);
            ram_used_bytes_ -= gblk_bytes;
            node.ram_block_ptr = nullptr;
            node.vram_block_id = new_bid;
            node.loc = BlockLocation::VRAM;
            update_node_index_sets_locked(node);
            ++total_ram_to_vram_promotions_;
            ++res.ram_promoted_blocks;
        } else if (node.loc == BlockLocation::SSD_OFFLOADED) {
            const BlockId new_bid = assigned_bid[b];
            node.vram_block_id = new_bid;
            node.loc = BlockLocation::VRAM;
            // Keep node.ssd_pack_id intact so future RAM/VRAM eviction needs ZERO re-write!
            update_node_index_sets_locked(node);
            ++total_ssd_to_vram_promotions_;
            ++res.ssd_promoted_blocks;
        } else {
            ++res.vram_hit_blocks;
        }
        pool_.retain_vram_block(node.vram_block_id);
        acquired_vram.push_back(node.vram_block_id);
        node.last_access_tick = now_tick;
    }

    // Restore HybridCheckpoint into active VRAM slot (from RAM or newly read SSD buffers)
    CachedNode& ckpt_node = nodes_.at(matched_hashes[reuse_blocks - 1]);
    if (loaded_ckpt_from_ssd) {
        restore_checkpoint_to_slot(slot, ssd_ckpt_swa, ssd_ckpt_conv,
                                   ckpt_node.ckpt.swa_tail_len,
                                   ckpt_node.ckpt.swa_tail_bytes,
                                   ckpt_node.ckpt.conv_state_bytes);
        const size_t ckpt_total = ckpt_node.ckpt.swa_tail_bytes + ckpt_node.ckpt.conv_state_bytes;
        if (ckpt_total <= ram_budget_bytes_ && ensure_ram_budget_locked(ckpt_total, &protected_set)) {
            ckpt_node.ckpt.swa_tail_ram = ssd_ckpt_swa;
            ckpt_node.ckpt.conv_state_ram = ssd_ckpt_conv;
            ckpt_node.ckpt_in_ram = true;
            ram_used_bytes_ += ckpt_total;
            update_node_index_sets_locked(ckpt_node);
        } else {
            // RAM budget tight: free temporary staging buffers; checkpoint stays safely on SSD!
            pool_.backend().free_pinned_ram(ssd_ckpt_swa);
            pool_.backend().free_pinned_ram(ssd_ckpt_conv);
        }
        res.checkpoint_from_ssd = true;
    } else {
        restore_checkpoint_to_slot(slot, ckpt_node.ckpt.swa_tail_ram, ckpt_node.ckpt.conv_state_ram,
                                   ckpt_node.ckpt.swa_tail_len,
                                   ckpt_node.ckpt.swa_tail_bytes,
                                   ckpt_node.ckpt.conv_state_bytes);
    }

    if (res.ssd_promoted_blocks > 0 || res.checkpoint_from_ssd) {
        ++total_ssd_hits_;
    }

    seq.global_blocks = std::move(acquired_vram);
    seq.num_tokens = ckpt_node.ckpt.pos;
    slot->current_pos = ckpt_node.ckpt.pos;

    res.reused_tokens = ckpt_node.ckpt.pos;
    res.restored_checkpoint = true;
    total_reused_tokens_ += static_cast<uint64_t>(res.reused_tokens);
    return res;
}

std::unique_ptr<PrefixRestore> PrefixCache::begin_restore_locked(const std::vector<uint64_t>& matched_hashes,
                                                                 size_t reuse_blocks,
                                                                 const std::vector<BlockId>& assigned_bid,
                                                                 std::vector<SsdReadBlockReq>&& ssd_reqs) {
    auto r = std::make_unique<PrefixRestore>();
    const size_t gblk_bytes = pool_.layout().global_block_bytes();
    r->store = ssd_store_;
    r->block_bytes = gblk_bytes;
    r->ssd_reqs = std::move(ssd_reqs);
    {
        const CachedNode& ck = nodes_.at(matched_hashes[reuse_blocks - 1]);
        r->ckpt_hash = ck.hash;
        r->ckpt_pos = ck.ckpt.pos;
        r->ckpt_swa_tail_len = ck.ckpt.swa_tail_len;
        r->ckpt_swa_bytes = ck.ckpt.swa_tail_bytes;
        r->ckpt_conv_bytes = ck.ckpt.conv_state_bytes;
        r->need_ckpt_read = !ck.ckpt_in_ram;
    }

    // All buffers first (on this thread: the I/O thread makes no backend call). A failure here leaves the cache
    // as it was, as in the synchronous path.
    bool ok = true;
    if (r->need_ckpt_read) {
        r->ckpt_swa = (r->ckpt_swa_bytes > 0) ? pool_.backend().alloc_pinned_ram(r->ckpt_swa_bytes) : nullptr;
        r->ckpt_conv = (r->ckpt_conv_bytes > 0) ? pool_.backend().alloc_pinned_ram(r->ckpt_conv_bytes) : nullptr;
        ok = (r->ckpt_swa_bytes == 0 || r->ckpt_swa != nullptr) && (r->ckpt_conv_bytes == 0 || r->ckpt_conv != nullptr);
    }
    if (ok && !r->ssd_reqs.empty()) {
        const size_t stage_bytes = r->store->stage_buffer_bytes();
        const size_t stage_blocks = stage_bytes / gblk_bytes;
        const size_t n_stage = std::min(kRestoreStageBuffers, (r->ssd_reqs.size() + stage_blocks - 1) / stage_blocks);
        for (size_t i = 0; i < n_stage; ++i) {
            auto* buf = static_cast<uint8_t*>(pool_.backend().alloc_pinned_ram(stage_bytes));
            if (buf) r->stage_bufs.push_back(buf);
        }
        ok = !r->stage_bufs.empty();
    }
    if (!ok) {
        pool_.backend().free_pinned_ram(r->ckpt_swa);
        pool_.backend().free_pinned_ram(r->ckpt_conv);
        for (uint8_t* buf : r->stage_bufs) pool_.backend().free_pinned_ram(buf);
        for (BlockId rb : assigned_bid) {
            if (rb != kInvalidBlock) pool_.release_vram_block(rb);
        }
        return nullptr;
    }
    r->free_bufs = r->stage_bufs;

    // Hold each block that is not on SSD, so that no eviction can move it during the read: a block in VRAM gets
    // one more reference; a block parked in RAM is moved to VRAM now (an eviction could drop the RAM copy).
    // The prefix is in use from now on: its nodes get a new access tick, so that a RAM eviction during the read
    // takes the entries of other prefixes before the RAM copy of this checkpoint.
    const uint64_t now_tick = ++clock_;
    r->hashes.assign(matched_hashes.begin(), matched_hashes.begin() + static_cast<ptrdiff_t>(reuse_blocks));
    r->blocks.assign(reuse_blocks, kInvalidBlock);
    r->pending.assign(reuse_blocks, 0);
    for (size_t b = 0; b < reuse_blocks; ++b) {
        CachedNode& node = nodes_.at(matched_hashes[b]);
        node.last_access_tick = now_tick;
        if (node.loc == BlockLocation::RAM_PARKED) {
            const BlockId new_bid = assigned_bid[b];
            pool_.copy_ram_to_block(new_bid, node.ram_block_ptr);
            pool_.backend().free_pinned_ram(node.ram_block_ptr);
            ram_used_bytes_ -= gblk_bytes;
            node.ram_block_ptr = nullptr;
            node.vram_block_id = new_bid;
            node.loc = BlockLocation::VRAM;
            update_node_index_sets_locked(node);
            ++total_ram_to_vram_promotions_;
            ++r->ram_promoted_blocks;
        }
        if (node.loc == BlockLocation::VRAM) {
            pool_.retain_vram_block(node.vram_block_id);
            r->blocks[b] = node.vram_block_id;
        } else {
            r->blocks[b] = assigned_bid[b];
            r->pending[b] = 1;
        }
    }
    return r;
}

void PrefixCache::restore_read(PrefixRestore& r) {
    bool ok = true;
    if (!r.ssd_reqs.empty()) {
        ok = r.store->read_blocks_staged(
            r.ssd_reqs,
            [&r]() -> uint8_t* {
                std::unique_lock<std::mutex> lk(r.mu);
                r.cv_free.wait(lk, [&r]() { return r.stop || !r.free_bufs.empty(); });
                if (r.stop) return nullptr;
                uint8_t* buf = r.free_bufs.back();
                r.free_bufs.pop_back();
                return buf;
            },
            [&r](uint8_t* stage, const SsdReadBlockReq* run_reqs, size_t n) {
                PrefixRestore::Run run;
                run.buf = stage;
                run.dst.reserve(n);
                for (size_t j = 0; j < n; ++j) run.dst.push_back(run_reqs[j].dst_block_id);
                {
                    std::lock_guard<std::mutex> lk(r.mu);
                    r.ready.push_back(std::move(run));
                }
                if (r.notify) r.notify();
            });
    }
    if (ok && r.need_ckpt_read) {
        bool stopped = false;
        {
            std::lock_guard<std::mutex> lk(r.mu);
            stopped = r.stop;
        }
        ok = !stopped && r.store->read_hybrid_checkpoint(r.ckpt_hash, r.ckpt_pos, r.ckpt_swa, r.ckpt_swa_bytes,
                                                         r.ckpt_conv, r.ckpt_conv_bytes);
    }
    {
        std::lock_guard<std::mutex> lk(r.mu);
        r.io_ok = ok;
        r.io_done = true;
    }
    if (r.notify) r.notify();
}

bool PrefixCache::restore_pump(PrefixRestore& r) {
    for (;;) {
        PrefixRestore::Run run;
        {
            std::lock_guard<std::mutex> lk(r.mu);
            if (r.ready.empty()) return r.io_done;
            run = std::move(r.ready.front());
            r.ready.pop_front();
        }
        if (!r.cancelled) {  // after a cancel the blocks are released: drop the data
            for (size_t j = 0; j < run.dst.size(); ++j) {
                pool_.copy_ram_to_block_async(run.dst[j], run.buf + j * r.block_bytes);
            }
            pool_.backend().sync();
        }
        {
            std::lock_guard<std::mutex> lk(r.mu);
            r.free_bufs.push_back(run.buf);
        }
        r.cv_free.notify_one();
    }
}

void PrefixCache::restore_cancel(PrefixRestore& r) {
    if (r.cancelled) return;
    r.cancelled = true;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        r.stop = true;
    }
    r.cv_free.notify_all();
    for (BlockId b : r.blocks) pool_.release_vram_block(b);
    r.blocks.clear();
}

PrefixAcquireResult PrefixCache::restore_finish(std::unique_ptr<PrefixRestore>&& rp, SequenceKvState& seq) {
    PrefixRestore& r = *rp;
    if (seq.local_slot_id < 0 && seq.virtual_slot_id < 0) {
        throw std::logic_error("PrefixCache::restore_finish requires an active local_slot_id or virtual_slot_id");
    }
    if (!seq.global_blocks.empty() || seq.num_tokens != 0) {
        throw std::logic_error("PrefixCache::restore_finish requires an empty SequenceKvState");
    }
    std::unique_ptr<PrefixRestore> owned;  // freed at the end of this call (after the locks below)
    std::unique_lock<std::mutex> rlk(r.mu);
    if (!r.io_done || !r.ready.empty()) {
        throw std::logic_error("PrefixCache::restore_finish before restore_pump returned true");
    }
    const bool io_ok = r.io_ok;
    rlk.unlock();
    owned = std::move(rp);

    std::lock_guard<std::mutex> lk(mu_);
    reconcile_ssd_evictions_locked();
    for (uint8_t* buf : r.stage_bufs) pool_.backend().free_pinned_ram(buf);
    r.stage_bufs.clear();

    // The cache was not locked during the read. Use the restore only if each node is in a state that it can
    // complete: a held block is still the block of its node; a node read from SSD is still on SSD (it gets the
    // read block now) or was put in VRAM by another path (its block is used, the read block is dropped).
    PrefixAcquireResult res{};
    const size_t n = r.hashes.size();
    bool ok = !r.cancelled && io_ok;
    for (size_t b = 0; ok && b < n; ++b) {
        auto it = nodes_.find(r.hashes[b]);
        if (it == nodes_.end() || it->second.parent_hash != (b ? r.hashes[b - 1] : 0ULL)) {
            ok = false;
        } else if (r.pending[b]) {
            ok = (it->second.loc != BlockLocation::RAM_PARKED);
        } else {
            ok = (it->second.loc == BlockLocation::VRAM && it->second.vram_block_id == r.blocks[b]);
        }
    }
    if (ok) {
        const CachedNode& ck = nodes_.at(r.hashes[n - 1]);
        ok = ck.has_checkpoint && ck.ckpt.pos == r.ckpt_pos && ck.ckpt.swa_tail_len == r.ckpt_swa_tail_len &&
             ck.ckpt.swa_tail_bytes == r.ckpt_swa_bytes && ck.ckpt.conv_state_bytes == r.ckpt_conv_bytes &&
             (ck.ckpt_in_ram || r.need_ckpt_read);
    }
    ActiveLocalSlot* slot = ok ? seq.pin_active_slot(pool_) : nullptr;
    if (!slot) {
        for (BlockId b : r.blocks) pool_.release_vram_block(b);  // empty after restore_cancel
        pool_.backend().free_pinned_ram(r.ckpt_swa);
        pool_.backend().free_pinned_ram(r.ckpt_conv);
        return res;
    }

    const uint64_t now_tick = ++clock_;
    std::vector<BlockId> acquired_vram;
    acquired_vram.reserve(n);
    for (size_t b = 0; b < n; ++b) {
        CachedNode& node = nodes_.at(r.hashes[b]);
        if (!r.pending[b]) {
            // the held reference becomes the reference of `seq`
        } else if (node.loc == BlockLocation::SSD_OFFLOADED) {
            node.vram_block_id = r.blocks[b];  // the reserved reference becomes the reference of the node
            node.loc = BlockLocation::VRAM;
            update_node_index_sets_locked(node);
            pool_.retain_vram_block(node.vram_block_id);
            ++total_ssd_to_vram_promotions_;
            ++res.ssd_promoted_blocks;
        } else {
            pool_.retain_vram_block(node.vram_block_id);
            pool_.release_vram_block(r.blocks[b]);
        }
        acquired_vram.push_back(node.vram_block_id);
        node.last_access_tick = now_tick;
    }
    res.ram_promoted_blocks = r.ram_promoted_blocks;
    res.vram_hit_blocks = n - res.ssd_promoted_blocks - res.ram_promoted_blocks;

    CachedNode& ckpt_node = nodes_.at(r.hashes[n - 1]);
    if (!ckpt_node.ckpt_in_ram) {
        restore_checkpoint_to_slot(slot, r.ckpt_swa, r.ckpt_conv, r.ckpt_swa_tail_len, r.ckpt_swa_bytes,
                                   r.ckpt_conv_bytes);
        const std::unordered_set<uint64_t> protected_set(r.hashes.begin(), r.hashes.end());
        const size_t ckpt_total = r.ckpt_swa_bytes + r.ckpt_conv_bytes;
        if (ckpt_total <= ram_budget_bytes_ && ensure_ram_budget_locked(ckpt_total, &protected_set)) {
            ckpt_node.ckpt.swa_tail_ram = r.ckpt_swa;
            ckpt_node.ckpt.conv_state_ram = r.ckpt_conv;
            ckpt_node.ckpt_in_ram = true;
            ram_used_bytes_ += ckpt_total;
            update_node_index_sets_locked(ckpt_node);
            r.ckpt_swa = nullptr;
            r.ckpt_conv = nullptr;
        }
        res.checkpoint_from_ssd = true;
    } else {
        restore_checkpoint_to_slot(slot, ckpt_node.ckpt.swa_tail_ram, ckpt_node.ckpt.conv_state_ram,
                                   r.ckpt_swa_tail_len, r.ckpt_swa_bytes, r.ckpt_conv_bytes);
    }
    pool_.backend().free_pinned_ram(r.ckpt_swa);
    pool_.backend().free_pinned_ram(r.ckpt_conv);

    if (res.ssd_promoted_blocks > 0 || res.checkpoint_from_ssd) {
        ++total_ssd_hits_;
    }

    seq.global_blocks = std::move(acquired_vram);
    seq.num_tokens = r.ckpt_pos;
    slot->current_pos = r.ckpt_pos;

    res.reused_tokens = r.ckpt_pos;
    res.restored_checkpoint = true;
    total_reused_tokens_ += static_cast<uint64_t>(res.reused_tokens);
    return res;
}

int PrefixCache::insert_checkpoint(const std::vector<int32_t>& tokens, SequenceKvState& seq) {
    // HybridCheckpoint captures SWA-1024 rings & ShortConv 3-tap state at exact seq.num_tokens.
    // Refuse unaligned or mismatched lengths so we never store a corrupted future conv/SWA state at an earlier block.
    if (seq.num_tokens <= 0 || (seq.num_tokens % kKvBlockTokens) != 0) return 0;
    if (tokens.size() != static_cast<size_t>(seq.num_tokens)) return 0;
    const size_t full_blocks = static_cast<size_t>(seq.num_tokens / kKvBlockTokens);
    if (seq.global_blocks.size() < full_blocks) return 0;

    const ActiveLocalSlot* slot = seq.pin_active_slot(pool_);
    if (!slot) return 0;

    std::lock_guard<std::mutex> lk(mu_);
    reconcile_ssd_evictions_locked();

    // 1. Pre-compute path hashes and verify no hash collision with existing nodes.
    std::vector<uint64_t> path_vec;
    path_vec.reserve(full_blocks);
    std::unordered_set<uint64_t> path_hashes;
    path_hashes.reserve(full_blocks);
    uint64_t parent_h = 0;
    for (size_t b = 0; b < full_blocks; ++b) {
        const int32_t* blk_toks = tokens.data() + b * kKvBlockTokens;
        const uint64_t h = hash_token_block(parent_h, blk_toks);
        auto it = nodes_.find(h);
        if (it != nodes_.end()) {
            if (it->second.parent_hash != parent_h ||
                std::memcmp(it->second.tokens, blk_toks, sizeof(it->second.tokens)) != 0) {
                return 0;  // hash collision: do not corrupt existing node
            }
        }
        path_vec.push_back(h);
        path_hashes.insert(h);
        parent_h = h;
    }

    // 2. Check RAM budget & allocate checkpoint buffers BEFORE mutating nodes_.
    const int ckpt_pos = seq.num_tokens;
    const KvLayout& layout = pool_.layout();
    const int tail_len = std::min(ckpt_pos, layout.sliding_window);
    const size_t swa_bytes = layout.local_ring_bytes_for_len(tail_len);
    const size_t conv_bytes = layout.conv_state_bytes;
    const size_t total_ckpt_ram = swa_bytes + conv_bytes;
    const bool ssd_ready = (ssd_store_ != nullptr && ssd_store_->is_open());

    bool keep_ckpt_in_ram = false;
    if (total_ckpt_ram <= ram_budget_bytes_) {
        size_t existing_ckpt_ram = 0;
        auto term_it = nodes_.find(path_vec.back());
        if (term_it != nodes_.end() && term_it->second.ckpt_in_ram) {
            existing_ckpt_ram = term_it->second.ckpt.swa_tail_bytes + term_it->second.ckpt.conv_state_bytes;
        }
        const size_t net_needed = (total_ckpt_ram > existing_ckpt_ram) ? (total_ckpt_ram - existing_ckpt_ram) : 0;
        if (net_needed == 0 || ensure_ram_budget_locked(net_needed, &path_hashes)) {
            keep_ckpt_in_ram = true;
        }
    }

    if (!keep_ckpt_in_ram && !ssd_ready) {
        return 0;  // RAM budget too small and no SSD attached; leave cache & VRAM untouched
    }

    void* swa_ram = swa_bytes > 0 ? pool_.backend().alloc_pinned_ram(swa_bytes) : nullptr;
    void* conv_ram = conv_bytes > 0 ? pool_.backend().alloc_pinned_ram(conv_bytes) : nullptr;
    if ((swa_bytes > 0 && !swa_ram) || (conv_bytes > 0 && !conv_ram)) {
        pool_.backend().free_pinned_ram(swa_ram);
        pool_.backend().free_pinned_ram(conv_ram);
        return 0;
    }

    // 3. Copy HybridCheckpoint D2H into newly allocated pinned buffers.
    pool_.backend().copy_d2h(conv_ram, slot->conv_state_vram, conv_bytes);
    if (tail_len == layout.sliding_window) {
        pool_.backend().copy_d2h(swa_ram, slot->swa_rings_vram, swa_bytes);
    } else if (tail_len > 0) {
        const size_t tok_bytes = layout.bytes_per_token_per_visit();
        const size_t copy_per_visit = static_cast<size_t>(tail_len) * tok_bytes;
        const size_t src_stride = static_cast<size_t>(layout.sliding_window) * tok_bytes;
        const auto* src_base = static_cast<const uint8_t*>(slot->swa_rings_vram);
        auto* dst_base = static_cast<uint8_t*>(swa_ram);
        for (int lv = 0; lv < layout.num_local_visits; ++lv) {
            pool_.backend().copy_d2h(dst_base + static_cast<size_t>(lv) * copy_per_visit,
                                     src_base + static_cast<size_t>(lv) * src_stride,
                                     copy_per_visit);
        }
    }

    // 4. Commit all nodes along the path with one shared tick so deeper blocks evict before shared roots.
    const uint64_t now_tick = ++clock_;
    parent_h = 0;
    for (size_t b = 0; b < full_blocks; ++b) {
        const int32_t* blk_toks = tokens.data() + b * kKvBlockTokens;
        const uint64_t h = path_vec[b];
        auto it = nodes_.find(h);
        if (it == nodes_.end()) {
            CachedNode node{};
            node.hash = h;
            node.parent_hash = parent_h;
            node.block_index = static_cast<int>(b);
            std::memcpy(node.tokens, blk_toks, sizeof(node.tokens));
            node.loc = BlockLocation::VRAM;
            node.vram_block_id = seq.global_blocks[b];
            pool_.retain_vram_block(node.vram_block_id);
            node.last_access_tick = now_tick;
            auto [ins_it, ok_ins] = nodes_.emplace(h, std::move(node));
            if (ok_ins) update_node_index_sets_locked(ins_it->second);
            if (parent_h != 0) {
                auto pit = nodes_.find(parent_h);
                if (pit != nodes_.end()) pit->second.children.insert(h);
            }
        } else {
            CachedNode& existing = it->second;
            if (existing.loc == BlockLocation::SSD_OFFLOADED) {
                // Re-bind live VRAM block from `seq` while preserving its existing SSD pack!
                existing.loc = BlockLocation::VRAM;
                existing.vram_block_id = seq.global_blocks[b];
                pool_.retain_vram_block(existing.vram_block_id);
                update_node_index_sets_locked(existing);
            }
            existing.last_access_tick = now_tick;
        }
        parent_h = h;
    }

    CachedNode& term = nodes_.at(path_vec.back());
    if (keep_ckpt_in_ram) {
        if (term.ckpt_in_ram) {
            free_node_checkpoint_ram_locked(term, /*clear_ssd_flag=*/false);
        }
        term.ckpt_in_ram = true;
        term.has_checkpoint = true;
        term.ckpt.pos = ckpt_pos;
        term.ckpt.swa_tail_len = tail_len;
        term.ckpt.swa_tail_bytes = swa_bytes;
        term.ckpt.conv_state_bytes = conv_bytes;
        term.ckpt.swa_tail_ram = swa_ram;
        term.ckpt.conv_state_ram = conv_ram;
        ram_used_bytes_ += total_ckpt_ram;
        update_node_index_sets_locked(term);
    }
    term.last_access_tick = now_tick;

    // 5. Tier-2 SSD Write-Through: persist ONLY unpersisted blocks along the path + HybridCheckpoint
    //    so multi-turn tails write only the delta and full server restarts recover immediately!
    if (ssd_ready && (ssd_write_through_ || !keep_ckpt_in_ram)) {
        std::unordered_set<uint64_t> prot_packs;
        collect_protected_pack_ids_locked(&path_hashes, prot_packs);

        const size_t gblk_bytes = layout.global_block_bytes();
        const size_t max_blks_per_pack = std::max<size_t>(1, SsdCacheStore::kMaxPackPayloadBytes / gblk_bytes);

        std::vector<SsdWriteBlockInput> to_write;
        for (size_t b = 0; b < full_blocks; ++b) {
            const CachedNode& n = nodes_.at(path_vec[b]);
            if (n.ssd_pack_id != 0) continue;  // Already persisted on SSD!
            SsdWriteBlockInput inp{};
            inp.hash = n.hash;
            inp.parent_hash = n.parent_hash;
            inp.block_index = n.block_index;
            std::memcpy(inp.tokens, n.tokens, sizeof(inp.tokens));
            if (n.loc == BlockLocation::RAM_PARKED && n.ram_block_ptr != nullptr) {
                inp.ram_ptr = n.ram_block_ptr;
            } else {
                inp.vram_block_id = seq.global_blocks[b];
            }
            to_write.push_back(inp);
        }

        bool all_packs_ok = true;
        for (size_t base = 0; base < to_write.size(); base += max_blks_per_pack) {
            const size_t cnt = std::min<size_t>(max_blks_per_pack, to_write.size() - base);
            std::vector<SsdWriteBlockInput> chunk(to_write.begin() + static_cast<ptrdiff_t>(base),
                                                  to_write.begin() + static_cast<ptrdiff_t>(base + cnt));
            uint64_t pack_id = 0;
            if (ssd_store_->write_block_pack(pool_, chunk, &prot_packs, pack_id)) {
                prot_packs.insert(pack_id);
                for (uint32_t s = 0; s < static_cast<uint32_t>(chunk.size()); ++s) {
                    auto nit = nodes_.find(chunk[s].hash);
                    if (nit != nodes_.end()) bind_node_pack_locked(nit->second, pack_id, s);
                }
            } else {
                all_packs_ok = false;
                break;
            }
        }

        // Persist terminal HybridCheckpoint to SSD ONLY if all path blocks are persisted on SSD
        // (prevents writing an orphaned ckpt_<hash>.bin whose parent packs failed to fit in SSD budget!)
        if (all_packs_ok && !term.ckpt_on_ssd) {
            if (ssd_store_->write_hybrid_checkpoint(term.hash, ckpt_pos, tail_len,
                                                    swa_ram, swa_bytes, conv_ram, conv_bytes,
                                                    &prot_packs)) {
                term.ckpt_on_ssd = true;
                term.has_checkpoint = true;
                if (!keep_ckpt_in_ram) {
                    term.ckpt.pos = ckpt_pos;
                    term.ckpt.swa_tail_len = tail_len;
                    term.ckpt.swa_tail_bytes = swa_bytes;
                    term.ckpt.conv_state_bytes = conv_bytes;
                    term.ckpt.swa_tail_ram = nullptr;
                    term.ckpt.conv_state_ram = nullptr;
                }
            }
        }
        reconcile_ssd_evictions_locked();
    }

    if (!keep_ckpt_in_ram) {
        pool_.backend().free_pinned_ram(swa_ram);
        pool_.backend().free_pinned_ram(conv_ram);
        if (!term.ckpt_on_ssd) return 0;
    }

    return ckpt_pos;
}

size_t PrefixCache::park_prefix_to_ram(const std::vector<int32_t>& tokens) {
    const size_t full_blocks = tokens.size() / kKvBlockTokens;
    if (full_blocks == 0) return 0;

    std::lock_guard<std::mutex> lk(mu_);
    reconcile_ssd_evictions_locked();
    const size_t gblk_bytes = pool_.layout().global_block_bytes();

    std::vector<uint64_t> hashes;
    hashes.reserve(full_blocks);
    uint64_t parent_h = 0;
    for (size_t b = 0; b < full_blocks; ++b) {
        const int32_t* blk_toks = tokens.data() + b * kKvBlockTokens;
        const uint64_t h = hash_token_block(parent_h, blk_toks);
        auto it = nodes_.find(h);
        if (it == nodes_.end()) break;
        if (it->second.parent_hash != parent_h ||
            std::memcmp(it->second.tokens, blk_toks, sizeof(it->second.tokens)) != 0) {
            break;
        }
        hashes.push_back(h);
        parent_h = h;
    }

    std::unordered_set<uint64_t> prot(hashes.begin(), hashes.end());
    size_t parked = 0;
    // Park deepest blocks first so shared roots remain in VRAM longest if budget stops mid-way.
    for (size_t idx = hashes.size(); idx > 0; --idx) {
        const uint64_t h = hashes[idx - 1];
        auto it = nodes_.find(h);
        if (it == nodes_.end()) continue;
        CachedNode& node = it->second;
        if (node.loc != BlockLocation::VRAM || node.vram_block_id == kInvalidBlock) continue;
        if (pool_.block_refcount(node.vram_block_id) > 1) continue;

        if (!ensure_ram_budget_locked(gblk_bytes, &prot)) break;
        void* ram_ptr = pool_.backend().alloc_pinned_ram(gblk_bytes);
        if (!ram_ptr) break;
        pool_.copy_block_to_ram(ram_ptr, node.vram_block_id);
        pool_.release_vram_block(node.vram_block_id);
        node.vram_block_id = kInvalidBlock;
        node.ram_block_ptr = ram_ptr;
        node.loc = BlockLocation::RAM_PARKED;
        ram_used_bytes_ += gblk_bytes;
        update_node_index_sets_locked(node);
        ++total_vram_to_ram_parks_;
        ++parked;
    }
    return parked;
}

bool PrefixCache::ensure_seq_capacity(SequenceKvState& seq, int target_tokens) {
    if (target_tokens <= 0) return true;
    const size_t needed_blocks =
        static_cast<size_t>((target_tokens + kKvBlockTokens - 1) / kKvBlockTokens);
    while (seq.global_blocks.size() < needed_blocks) {
        const size_t remaining = needed_blocks - seq.global_blocks.size();
        // 1. Always prefer fast Tier-0 VRAM: evict idle cached Tier-0 blocks to cold RAM/SSD before spilling to PCIe Tier-1!
        BlockId b = pool_.alloc_vram_only_block();
        if (b == kInvalidBlock) {
            if (evict_vram_to_ram(remaining, nullptr, /*vram_tier_only=*/true) > 0) {
                b = pool_.alloc_vram_only_block();
            }
        }
        // 2. Only fall back to Tier-1 GPU-mapped Host RAM when Tier-0 VRAM is 100% held by active in-flight sequences.
        if (b == kInvalidBlock) {
            b = pool_.alloc_host_only_block();
        }
        if (b == kInvalidBlock) {
            const size_t freed = evict_vram_to_ram(remaining, nullptr, /*vram_tier_only=*/false);
            if (freed == 0) return false;
            b = pool_.alloc_vram_block();
            if (b == kInvalidBlock) return false;
        }
        seq.global_blocks.push_back(b);
    }
    return true;
}

PrefixCacheStats PrefixCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    PrefixCacheStats st{};
    st.cached_nodes = nodes_.size();
    for (const auto& kv : nodes_) {
        if (kv.second.loc == BlockLocation::VRAM) ++st.vram_blocks_cached;
        else if (kv.second.loc == BlockLocation::RAM_PARKED) ++st.ram_blocks_parked;
        else ++st.ssd_blocks_offloaded;
        if (kv.second.has_checkpoint) ++st.checkpoints_stored;
    }
    st.ram_used_bytes = ram_used_bytes_;
    st.ram_budget_bytes = ram_budget_bytes_;
    st.total_acquires = total_acquires_;
    st.total_reused_tokens = total_reused_tokens_;
    st.total_vram_to_ram_parks = total_vram_to_ram_parks_;
    st.total_ram_to_vram_promotions = total_ram_to_vram_promotions_;
    st.total_ram_evictions = total_ram_evictions_;
    st.total_ram_to_ssd_offloads = total_ram_to_ssd_offloads_;
    st.total_ssd_hits = total_ssd_hits_;
    st.total_ssd_to_vram_promotions = total_ssd_to_vram_promotions_;

    if (ssd_store_ && ssd_store_->is_open()) {
        const SsdStoreStats sst = ssd_store_->stats();
        st.ssd_blocks_stored = sst.stored_blocks;
        st.ssd_checkpoints_stored = sst.stored_checkpoints;
        st.ssd_dspark_checkpoints_stored = sst.stored_dspark_checkpoints;
        st.ssd_used_bytes = sst.used_bytes;
        st.ssd_budget_bytes = sst.budget_bytes;
        st.total_ssd_dspark_hits = sst.total_dspark_hits;
        st.total_ssd_evictions = sst.total_evictions;
        st.total_ssd_bytes_written = sst.total_bytes_written;
        st.total_ssd_bytes_read = sst.total_bytes_read;
    }
    return st;
}

}  // namespace ink4060
