// Host tests of the layer application plan (src/core/config.hpp).
#include <cmath>

#include "core/config.hpp"
#include "mini_test.hpp"

using namespace mx;

int main(int, char**) {
    CHECK(Model::kVisits == 48);
    CHECK(kVisits.size() == 48u);
    int global = 0, local = 0, looped = 0;
    for (const Visit& v : kVisits) {
        (layer_is_global(v.layer) ? global : local)++;
        looped += v.pass > 0;
        CHECK(v.pass == 0 || layer_is_loop(v.layer));
    }
    CHECK(global == 8 && local == 40 && looped == 24);
    for (int i = 0; i < 6; ++i) CHECK(kVisits[i].layer == i && kVisits[i].pass == 0);
    for (int p = 0; p < 3; ++p)
        for (int i = 0; i < 12; ++i) CHECK(kVisits[6 + p * 12 + i].layer == 6 + i && kVisits[6 + p * 12 + i].pass == p);
    for (int i = 0; i < 6; ++i) CHECK(kVisits[42 + i].layer == 18 + i && kVisits[42 + i].pass == 0);
    for (int l = 0; l < Model::kLayers; ++l) {
        CHECK(layer_is_global(l) == (l == 5 || l == 11 || l == 17 || l == 23));
        CHECK(layer_is_block_start(l) == (l == 0 || l == 6 || l == 12 || l == 18));
        CHECK(layer_is_mxfp8(l) == (l >= 20));
        CHECK(layer_is_loop(l) == (l >= 6 && l < 18));
    }
    // Block stack: 1 block before the loop, 2 more in a pass, 1 more after the loop, plus the running block.
    int blocks = 0, max_blocks = 0;
    for (const Visit& v : kVisits) {
        if (v.layer == Model::kLoopStart && v.pass > 0) blocks = 1;
        blocks += layer_is_block_start(v.layer);
        max_blocks = blocks > max_blocks ? blocks : max_blocks;
    }
    CHECK(max_blocks + 1 == kMaxStack);
    CHECK(Model::kQDim == 3072 && Model::kKvDim == 1024);
    // Log scale of q and r in the global layers: 1 up to position 8191, then 1 + 0.1 * log((pos + 1) / 8192).
    CHECK(log_scale_tau(0) == 1.0f && log_scale_tau(8191) == 1.0f);
    CHECK(log_scale_tau(8192) > 1.0f && log_scale_tau(8192) < 1.0001f);
    CHECK(std::fabs(log_scale_tau(16383) - (1.0f + 0.1f * std::log(2.0f))) < 1e-6f);
    CHECK(log_scale_tau(1048575) > log_scale_tau(16383));
    return test_result("test_config");
}
