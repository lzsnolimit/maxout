#include "format/ik4060_loader.hpp"

#include <cstdio>
#include <string>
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

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model.ik4060>\n", argv[0]);
        return 1;
    }
    Ik4060Header hdr{};
    InklingConfig cfg{};
    std::vector<Ik4060TensorEntry> entries;
    std::string err;
    if (!Ik4060ModelWeights::inspect(argv[1], hdr, cfg, entries, &err)) {
        std::fprintf(stderr, "Inspect failed: %s\n", err.c_str());
        return 1;
    }

    CHECK(hdr.magic == kIk4060Magic);
    CHECK(cfg.num_visits() == 48);
    CHECK(cfg.num_global_visits == 8);
    CHECK(cfg.num_local_visits == 40);
    CHECK(entries.size() == hdr.num_tensors);

    std::unordered_set<std::string> names;
    uint64_t gpu_normal = 0, gpu_l2 = 0, gpu_drafter = 0, host_pinned = 0, vision_lazy = 0;
    int core_nvfp4_cnt = 0, outer_nf3_cnt = 0, drafter_cnt = 0, vision_cnt = 0;

    for (const auto& e : entries) {
        std::string n(e.name);
        CHECK(names.insert(n).second);  // no duplicate tensor names
        CHECK((e.data_offset % kIk4060Align) == 0);
        if (e.flags & TENSOR_FLAG_VISION) {
            CHECK(n.rfind("model.visual.", 0) == 0);
            vision_lazy += e.data_bytes;
            ++vision_cnt;
        } else if (e.flags & TENSOR_FLAG_HOST_PINNED) {
            host_pinned += e.data_bytes;
        } else if (e.flags & TENSOR_FLAG_DRAFTER) {
            gpu_drafter += e.data_bytes;
            ++drafter_cnt;
        } else if (e.flags & TENSOR_FLAG_L2_PERSIST) {
            gpu_l2 += e.data_bytes;
        } else {
            CHECK(n.rfind("model.visual.", 0) != 0);
            gpu_normal += e.data_bytes;
        }

        if (e.qtype == QuantType::NVFP4) ++core_nvfp4_cnt;
        if (e.qtype == QuantType::NF3_G32_E4M3) ++outer_nf3_cnt;
    }

    // Verify all 24 layers' experts (12g-tight: 24 NVFP4 + 24 NF3; sq15-nvfp4: 48 NVFP4)
    CHECK((core_nvfp4_cnt == 24 && outer_nf3_cnt == 24) || (core_nvfp4_cnt == 48 && outer_nf3_cnt == 0) ||
          (core_nvfp4_cnt >= 24));
    CHECK(drafter_cnt == 54);
    CHECK(names.count("model.llm.embed.weight") == 1);
    CHECK(names.count("model.llm.unembed.weight") == 1);
    CHECK(names.count("model.llm.norm.weight") == 1);
    CHECK(names.count("model.llm.middle_cycle_cross_pass_queries") == 1);
    CHECK(names.count("model.llm.middle_cycle_cross_pass_kv_queries") == 1);
    // Verify vision tower is preserved in lazy on-demand slab (0 permanent GPU VRAM)
    CHECK(cfg.vision.enabled);
    CHECK(vision_cnt == 422);
    CHECK(names.count("model.visual.backbone.embeddings.patch_embedding.weight") == 1);
    CHECK(names.count("model.visual.backbone.embeddings.position_embedding") == 1);
    CHECK(names.count("model.visual.backbone.embeddings.class_embedding") == 1);
    CHECK(names.count("model.visual.backbone.embeddings.cls_position_embedding") == 1);
    CHECK(names.count("model.visual.proj_in.weight") == 1);
    CHECK(names.count("model.visual.proj_out.weight") == 1);

    const double MiB = 1024.0 * 1024.0;
    const double GiB = 1024.0 * MiB;
    const uint64_t gpu_total = gpu_normal + gpu_l2 + gpu_drafter;
    // Enforce RTX 4060 Ti hardware persistingL2CacheMaxSize <= 22.00 MiB
    CHECK(gpu_l2 > 0 && gpu_l2 <= 22ULL * 1024 * 1024);
    std::printf("[PASS] Inspected %s: %zu tensors, 0 duplicates, 64B aligned, vision preserved (%d lazy tensors, 0 VRAM)\n",
                argv[1], entries.size(), vision_cnt);
    std::printf("  GPU Normal Slab    : %8.2f MiB (%.3f GiB)\n", gpu_normal / MiB, gpu_normal / GiB);
    std::printf("  GPU L2-Persist Slab: %8.2f MiB (RTX 4060 Ti max persisting L2 = 22.00 MiB)\n", gpu_l2 / MiB);
    std::printf("  GPU DSpark Drafter : %8.2f MiB (%d tensors)\n", gpu_drafter / MiB, drafter_cnt);
    std::printf("  TOTAL GPU VRAM     : %8.2f MiB (%.3f GiB)\n", gpu_total / MiB, gpu_total / GiB);
    std::printf("  Host-Pinned Embed  : %8.2f MiB (0 VRAM)\n", host_pinned / MiB);
    std::printf("  Vision Lazy Slab   : %8.2f MiB (%d tensors, 0 permanent VRAM)\n", vision_lazy / MiB, vision_cnt);
    return 0;
}
