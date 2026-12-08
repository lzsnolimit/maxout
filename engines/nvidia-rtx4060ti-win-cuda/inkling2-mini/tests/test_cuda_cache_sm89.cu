#include "cache/cuda_backend.hpp"
#include "cache/kv_pool.hpp"
#include "cache/prefix_cache.hpp"
#include "core/config.hpp"
#include "format/ik4060_loader.hpp"
#include "test_config_fixture.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace ink4060;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static void fill_host(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ULL;
    for (auto& b : buf) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        b = static_cast<uint8_t>(x & 0xffu);
    }
}

int main(int argc, char** argv) {
    const std::string cfg_path = (argc > 1) ? argv[1] : "";
    InklingConfig cfg;
    std::string cfg_str;
    std::string err;
    CHECK(test_fixture::load_test_config(cfg_path, cfg, &cfg_str, &err));
    const KvLayout layout = KvLayout::from_config(cfg);

    auto backend = std::make_shared<CudaMemoryBackend>();
    // 1024-token VRAM global pool (64 blocks = 13 MiB) + 2 active local slots (~145 MiB) -> safe alongside Strata
    DynamicKvPool pool(layout, 64 * layout.global_block_bytes(), 2, backend);
    PrefixCache cache(pool, 512ULL * 1024 * 1024);

    // Prepare 1024-token prompt and unique host verification patterns
    std::vector<int32_t> prompt(1024);
    for (int i = 0; i < 1024; ++i) prompt[i] = 500 + i;

    std::vector<uint8_t> gblk_ref(layout.global_block_bytes());
    std::vector<uint8_t> swa_ref(layout.local_ring_full_bytes());
    std::vector<uint8_t> conv_ref(layout.conv_state_bytes);
    fill_host(gblk_ref, 0x1111ULL);
    fill_host(swa_ref, 0x2222ULL);
    fill_host(conv_ref, 0x3333ULL);

    // 1. Populate Session 1 on real RTX 4060 Ti VRAM
    SequenceKvState s1;
    s1.seq_id = 1;
    s1.local_slot_id = pool.acquire_local_slot();
    CHECK(s1.local_slot_id >= 0);
    CHECK(s1.ensure_capacity(pool, 1024));
    s1.num_tokens = 1024;
    for (size_t b = 0; b < 64; ++b) {
        backend->copy_h2d(pool.vram_block_ptr(s1.global_blocks[b]), gblk_ref.data(), gblk_ref.size());
    }
    auto* slot1 = pool.local_slot(s1.local_slot_id);
    backend->copy_h2d(slot1->swa_rings_vram, swa_ref.data(), swa_ref.size());
    backend->copy_h2d(slot1->conv_state_vram, conv_ref.data(), conv_ref.size());

    // 2. Measure real VRAM -> Pinned RAM Checkpoint Save (SWA-1024 + ShortConv = 68.66 MiB)
    auto t0 = std::chrono::steady_clock::now();
    CHECK(cache.insert_checkpoint(prompt, s1) == 1024);
    auto t1 = std::chrono::steady_clock::now();
    s1.release_all(pool);

    // 3. Measure real VRAM -> Pinned RAM Global KV Parking (64 blocks = 13.00 MiB)
    auto t2 = std::chrono::steady_clock::now();
    CHECK(cache.park_prefix_to_ram(prompt) == 64);
    auto t3 = std::chrono::steady_clock::now();
    CHECK(pool.stats().free_vram_blocks == 64);

    // 4. Measure real Pinned RAM -> VRAM Turn-2 Promotion + Hybrid Checkpoint Restore (81.66 MiB)
    SequenceKvState s2;
    s2.seq_id = 2;
    s2.local_slot_id = pool.acquire_local_slot();
    CHECK(s2.local_slot_id >= 0);
    auto t4 = std::chrono::steady_clock::now();
    const PrefixAcquireResult res = cache.acquire_prefix(prompt, s2);
    auto t5 = std::chrono::steady_clock::now();
    CHECK(res.reused_tokens == 1024);
    CHECK(res.ram_promoted_blocks == 64);
    CHECK(res.restored_checkpoint);

    // 5. Verify bit-exact GPU VRAM readback of Global KV, SWA-1024 rings, and ShortConv state!
    std::vector<uint8_t> check_gblk(layout.global_block_bytes());
    std::vector<uint8_t> check_swa(layout.local_ring_full_bytes());
    std::vector<uint8_t> check_conv(layout.conv_state_bytes);
    backend->copy_d2h(check_gblk.data(), pool.vram_block_ptr(s2.global_blocks[0]), check_gblk.size());
    backend->copy_d2h(check_gblk.data(), pool.vram_block_ptr(s2.global_blocks[63]), check_gblk.size());
    CHECK(std::memcmp(check_gblk.data(), gblk_ref.data(), gblk_ref.size()) == 0);
    auto* slot2 = pool.local_slot(s2.local_slot_id);
    backend->copy_d2h(check_swa.data(), slot2->swa_rings_vram, check_swa.size());
    backend->copy_d2h(check_conv.data(), slot2->conv_state_vram, check_conv.size());
    CHECK(std::memcmp(check_swa.data(), swa_ref.data(), swa_ref.size()) == 0);
    CHECK(std::memcmp(check_conv.data(), conv_ref.data(), conv_ref.size()) == 0);
    s2.release_all(pool);

    const double ckpt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double park_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    const double prom_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();
    const double ckpt_mib = (swa_ref.size() + conv_ref.size()) / (1024.0 * 1024.0);
    const double gkv_mib = (64.0 * gblk_ref.size()) / (1024.0 * 1024.0);

    std::printf("=== STEP 1 REAL CUDA PCIe 3.0 x8 CACHE PARKING BASELINE (RTX 4060 Ti) ===\n");
    std::printf("1K Hybrid Ckpt D2H  : %.2f ms (%.2f MiB => %.2f GB/s PCIe D2H)\n",
                ckpt_ms, ckpt_mib, (ckpt_mib / 1024.0) / (ckpt_ms * 1e-3));
    std::printf("1K Global Park D2H  : %.2f ms (%.2f MiB => %.2f GB/s PCIe D2H)\n",
                park_ms, gkv_mib, (gkv_mib / 1024.0) / (park_ms * 1e-3));
    std::printf("1K Promote+Rest H2D : %.2f ms (%.2f MiB => %.2f GB/s PCIe H2D)\n",
                prom_ms, gkv_mib + ckpt_mib, ((gkv_mib + ckpt_mib) / 1024.0) / (prom_ms * 1e-3));
    // 6. Real CUDA VRAM Ik4060ModelWeights::load() verification (4 slabs: GPU Normal, GPU L2, GPU Drafter, Host-Pinned)
    {
        if (!cfg_path.empty()) {
            std::ifstream cfg_in(cfg_path, std::ios::binary);
            CHECK(static_cast<bool>(cfg_in));
            cfg_str.assign((std::istreambuf_iterator<char>(cfg_in)), std::istreambuf_iterator<char>());
        }
        const std::string tmp_path = "test_cuda_loader.ik4060";
        auto align_up = [](uint64_t v) { return (v + kIk4060Align - 1) & ~(kIk4060Align - 1); };
        auto write_pad = [&](FILE* fp) {
            uint64_t cur = static_cast<uint64_t>(std::ftell(fp));
            uint64_t nxt = align_up(cur);
            std::vector<uint8_t> z(static_cast<size_t>(nxt - cur), 0);
            if (!z.empty()) std::fwrite(z.data(), 1, z.size(), fp);
        };

        std::vector<uint8_t> p_norm(4096), p_l2(2048), p_draft(1024), p_host(8192);
        fill_host(p_norm, 0xAAAA1ULL);
        fill_host(p_l2, 0xBBBB2ULL);
        fill_host(p_draft, 0xCCCC3ULL);
        fill_host(p_host, 0xDDDD4ULL);

        FILE* fp = std::fopen(tmp_path.c_str(), "wb");
        CHECK(fp != nullptr);
        Ik4060Header hdr{};
        std::fwrite(&hdr, sizeof(hdr), 1, fp);
        write_pad(fp);
        hdr.config_json_offset = static_cast<uint64_t>(std::ftell(fp));
        hdr.config_json_bytes = cfg_str.size();
        std::fwrite(cfg_str.data(), 1, cfg_str.size(), fp);
        write_pad(fp);
        hdr.data_offset = static_cast<uint64_t>(std::ftell(fp));

        std::vector<Ik4060TensorEntry> entries;
        auto add_t = [&](const char* name, QuantType qt, uint32_t flags, const std::vector<uint8_t>& d) {
            write_pad(fp);
            Ik4060TensorEntry e{};
            std::strncpy(e.name, name, sizeof(e.name) - 1);
            e.qtype = qt;
            e.flags = flags;
            e.ndim = 1;
            e.shape[0] = d.size();
            e.data_offset = static_cast<uint64_t>(std::ftell(fp));
            e.data_bytes = d.size();
            std::fwrite(d.data(), 1, d.size(), fp);
            entries.push_back(e);
        };
        add_t("gpu.normal", QuantType::Q6_G32, TENSOR_FLAG_GPU_RESIDENT, p_norm);
        add_t("gpu.l2", QuantType::BF16, TENSOR_FLAG_GPU_RESIDENT | TENSOR_FLAG_L2_PERSIST, p_l2);
        add_t("mtp.draft", QuantType::Q8_G32, TENSOR_FLAG_GPU_RESIDENT | TENSOR_FLAG_DRAFTER, p_draft);
        add_t("model.llm.embed.weight", QuantType::BF16, TENSOR_FLAG_HOST_PINNED, p_host);

        write_pad(fp);
        hdr.num_tensors = static_cast<uint32_t>(entries.size());
        hdr.tensor_table_offset = static_cast<uint64_t>(std::ftell(fp));
        std::fwrite(entries.data(), sizeof(Ik4060TensorEntry), entries.size(), fp);
        std::fseek(fp, 0, SEEK_SET);
        std::fwrite(&hdr, sizeof(hdr), 1, fp);
        std::fclose(fp);

        Ik4060ModelWeights weights;
        CHECK(weights.load(tmp_path, backend, true, &err));
        std::vector<uint8_t> rb_norm(p_norm.size()), rb_l2(p_l2.size()), rb_draft(p_draft.size());
        backend->copy_d2h(rb_norm.data(), weights.find("gpu.normal")->ptr, rb_norm.size());
        backend->copy_d2h(rb_l2.data(), weights.find("gpu.l2")->ptr, rb_l2.size());
        backend->copy_d2h(rb_draft.data(), weights.find("mtp.draft")->ptr, rb_draft.size());
        CHECK(std::memcmp(rb_norm.data(), p_norm.data(), p_norm.size()) == 0);
        CHECK(std::memcmp(rb_l2.data(), p_l2.data(), p_l2.size()) == 0);
        CHECK(std::memcmp(rb_draft.data(), p_draft.data(), p_draft.size()) == 0);
        CHECK(std::memcmp(weights.find("model.llm.embed.weight")->ptr, p_host.data(), p_host.size()) == 0);
        weights.unload();
        std::filesystem::remove(tmp_path);
        std::printf("[PASS] CUDA Ik4060ModelWeights::load() 4-slab GPU VRAM + Host-Pinned roundtrip verified!\n");
    }

    std::printf("[PASS] CUDA VRAM <-> Pinned RAM bit-exact roundtrip verified!\n");
    return 0;
}
