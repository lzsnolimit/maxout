// INK4060_TURN_FAST: the switch (src/core/turn_fast.hpp), the one-job writer thread, the counters text and the
// pinned stage buffer of the drafter checkpoint (src/engine/dspark_ckpt_io.hpp). The stage buffer is compared
// with the block-by-block copies that it replaces. About 1 MiB of VRAM.

#include "cache/cuda_backend.hpp"
#include "core/host_times.hpp"
#include "core/turn_fast.hpp"
#include "engine/dspark_ckpt_io.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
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

void fill(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ULL;
    for (auto& b : buf) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        b = static_cast<uint8_t>(x & 0xffu);
    }
}

int test_switch() {
    CHECK(kTurnFastDefault == 7 && (kTurnFastDefault & kTurnFastSsdAsync) == 0);
    CHECK(parse_turn_fast(nullptr) == kTurnFastDefault);
    CHECK(parse_turn_fast("") == kTurnFastDefault);
    CHECK(parse_turn_fast("0") == 0);
    CHECK(parse_turn_fast("1") == kTurnFastStageKeep);
    CHECK(parse_turn_fast("6") == (kTurnFastSaveStage | kTurnFastUploadStage));
    CHECK(parse_turn_fast("8") == kTurnFastSsdAsync);
    CHECK(parse_turn_fast("15") == kTurnFastAll);
    CHECK(parse_turn_fast("31") == kTurnFastDefault);   // above the mask: default (never bit 8 from a bad value)
    CHECK(parse_turn_fast("16") == kTurnFastDefault);
    CHECK(parse_turn_fast("23") == kTurnFastDefault);
    CHECK(parse_turn_fast("2147483648") == kTurnFastDefault);   // above the range of long on Windows
    CHECK(parse_turn_fast("99999999999999999999") == kTurnFastDefault);
    CHECK(parse_turn_fast("on") == kTurnFastDefault);   // not a number: default
    CHECK(parse_turn_fast("3x") == kTurnFastDefault);
    CHECK(parse_turn_fast("-1") == kTurnFastDefault);
    CHECK(turn_fast_in_force(nullptr, nullptr) == kTurnFastDefault);
    CHECK(turn_fast_in_force("5", nullptr) == 5);
    CHECK(turn_fast_in_force("5", "0") == 5);
    CHECK(turn_fast_in_force("5", "") == 5);
    CHECK(turn_fast_in_force("5", "1") == 0);       // master switch
    CHECK(turn_fast_in_force(nullptr, "1") == 0);
    CHECK(turn_fast_in_force(nullptr, "2") == 0);
    const int env = turn_fast_env();
    CHECK(env >= 0 && env <= kTurnFastAll && env == turn_fast_env());
    CHECK((kTurnFastStageKeep | kTurnFastSaveStage | kTurnFastUploadStage | kTurnFastSsdAsync) == kTurnFastAll);

    DSparkTurnStats t;
    t.save_stage = 1;
    t.save_plain = 2;
    t.upload_stage = 3;
    t.upload_plain = 4;
    t.ssd_async = 5;
    t.ssd_sync = 6;
    t.ssd_async_failed = 7;
    t.ssd_waits = 8;
    t.stage_allocs = 9;
    t.stage_bytes = 10;
    const std::string j = turn_stats_json(t);
    const std::string head = "{\"mask\":" + std::to_string(env) + ",";
    CHECK(j.rfind(head, 0) == 0 && j.back() == '}');
    const char* parts[] = {"\"dspark_save_stage\":1", "\"dspark_save_plain\":2", "\"dspark_upload_stage\":3",
                           "\"dspark_upload_plain\":4", "\"dspark_ssd_async\":5", "\"dspark_ssd_sync\":6",
                           "\"dspark_ssd_async_failed\":7", "\"dspark_ssd_waits\":8", "\"dspark_stage_allocs\":9",
                           "\"dspark_stage_bytes\":10}"};
    for (const char* p : parts) CHECK(j.find(p) != std::string::npos);

    // sched.host: the new fields; the drafter counters only when they are given.
    SchedHostTimes s;
    s.admit_dspark_ms = 4.5;
    s.admit_dspark_restores = 3;
    PrefixCacheHostStats c;
    c.persist_stage_keeps = 12;
    c.persist_pending = 2;
    const std::string h0 = host_times_json(s, RunnerHostTimes{}, c);
    CHECK(h0.find("\"admit_dspark_ms_sum\":4.5") != std::string::npos);
    CHECK(h0.find("\"admit_dspark_restores\":3") != std::string::npos);
    CHECK(h0.find("\"persist_stage_keeps\":12,\"persist_pending\":2}") != std::string::npos);
    CHECK(h0.find("turn_fast") == std::string::npos);
    const std::string h1 = host_times_json(s, RunnerHostTimes{}, c, &t);
    CHECK(h1.find("\"persist_pending\":2,\"turn_fast\":{\"mask\":") != std::string::npos);
    CHECK(h1.find("\"dspark_stage_bytes\":10}}") != std::string::npos);
    std::printf("[PASS] test_switch\n");
    return 0;
}

int test_writer() {
    SingleSlotWriter w;
    CHECK(!w.busy() && w.submitted() == 0 && w.waits() == 0);
    w.drain();  // nothing in work
    w.stop();   // no thread yet
    CHECK(w.waits() == 0);

    // Jobs run in the order of the calls; a submit waits for the job before it.
    std::vector<int> order;
    std::atomic<bool> gate{false};
    std::atomic<bool> started{false};
    CHECK(w.submit([&]() {
        started = true;
        while (!gate.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        order.push_back(1);
    }));
    while (!started.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(w.busy() && w.submitted() == 1);
    std::thread opener([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        gate = true;
    });
    CHECK(w.submit([&]() { order.push_back(2); }));   // waits for job 1
    opener.join();
    CHECK(w.waits() == 1);
    w.drain();
    CHECK(!w.busy() && order.size() == 2 && order[0] == 1 && order[1] == 2 && w.submitted() == 2);

    // drain() and stop() wait for a job in work; a submit after stop() starts a new thread.
    std::atomic<int> done{0};
    CHECK(w.submit([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        ++done;
    }));
    w.drain();
    CHECK(done.load() == 1);
    CHECK(w.submit([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        ++done;
    }));
    w.stop();
    CHECK(done.load() == 2 && !w.busy());
    CHECK(w.submit([&]() { ++done; }));
    w.drain();
    CHECK(done.load() == 3 && w.submitted() == 5);
    {
        // The destructor completes the job in work.
        SingleSlotWriter w2;
        CHECK(w2.submit([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            ++done;
        }));
    }
    CHECK(done.load() == 4);
    std::printf("[PASS] test_writer\n");
    return 0;
}

// A backend that has no pinned memory: the stage buffer reports it and the callers keep the copies of before.
class NoPinnedBackend final : public MemoryBackend {
public:
    void* alloc_vram(size_t) override { return nullptr; }
    void free_vram(void*) override {}
    void* alloc_pinned_ram(size_t) override { return nullptr; }
    void free_pinned_ram(void*) override {}
    void copy_d2h(void*, const void*, size_t) override {}
    void copy_h2d(void*, const void*, size_t) override {}
    void copy_d2d(void*, const void*, size_t) override {}
    void zero_vram(void*, size_t) override {}
    void sync() override {}
};

int test_stage() {
    auto be = std::make_shared<CudaMemoryBackend>();
    cudaStream_t st = be->stream();
    const size_t ring_bytes = 6000, blk = 1024;
    const int slab_blocks = 96;
    auto* d_slab = static_cast<uint8_t*>(be->alloc_vram(slab_blocks * blk));
    auto* d_ring = static_cast<uint8_t*>(be->alloc_vram(ring_bytes));
    CHECK(d_slab && d_ring);
    std::vector<uint8_t> h_slab(slab_blocks * blk), h_ring(ring_bytes);
    fill(h_slab, 11);
    fill(h_ring, 12);
    be->copy_h2d(d_slab, h_slab.data(), h_slab.size());
    be->copy_h2d(d_ring, h_ring.data(), h_ring.size());

    DSparkCkptStage stage;
    CHECK(stage.capacity() == 0 && stage.allocs() == 0);
    // Blocks in a scattered order (rising runs, falling runs, single blocks), as a free list gives them.
    std::vector<int32_t> ids;
    for (int i = 0; i < 20; ++i) ids.push_back(40 + i);
    for (int i = 0; i < 20; ++i) ids.push_back(39 - i);
    for (int i = 0; i < 10; ++i) ids.push_back(60 + 3 * i);
    const size_t n = ids.size();

    // Save: the stage buffer against the copies of before (one blocking copy for the ring and for each block).
    std::vector<uint8_t> ref_ring(ring_bytes), ref_blocks(n * blk);
    be->copy_d2h(ref_ring.data(), d_ring, ring_bytes);
    for (size_t i = 0; i < n; ++i) be->copy_d2h(ref_blocks.data() + i * blk, d_slab + static_cast<size_t>(ids[i]) * blk, blk);
    CHECK(stage.snapshot(*be, st, d_ring, ring_bytes, d_slab, blk, ids.data(), n));
    CHECK(stage.allocs() == 1 && stage.capacity() >= ring_bytes + n * blk && stage.capacity() % (4u << 20) == 0);
    CHECK(std::memcmp(stage.ring(), ref_ring.data(), ring_bytes) == 0);
    CHECK(std::memcmp(stage.blocks(ring_bytes), ref_blocks.data(), n * blk) == 0);
    CHECK(std::memcmp(ref_ring.data(), h_ring.data(), ring_bytes) == 0);
    for (size_t i = 0; i < n; ++i) {
        CHECK(std::memcmp(stage.blocks(ring_bytes) + i * blk, h_slab.data() + static_cast<size_t>(ids[i]) * blk, blk) == 0);
    }
    // No ring on the device (the caller has it in host memory): the blocks only, at the same place; no new buffer.
    std::memset(const_cast<uint8_t*>(stage.ring()), 0xEE, ring_bytes);
    CHECK(stage.snapshot(*be, st, nullptr, ring_bytes, d_slab, blk, ids.data(), 7));
    CHECK(stage.allocs() == 1);
    CHECK(stage.ring()[0] == 0xEE && stage.ring()[ring_bytes - 1] == 0xEE);
    CHECK(std::memcmp(stage.blocks(ring_bytes), ref_blocks.data(), 7 * blk) == 0);
    // No block.
    CHECK(stage.snapshot(*be, st, d_ring, ring_bytes, d_slab, blk, ids.data(), 0));
    CHECK(std::memcmp(stage.ring(), ref_ring.data(), ring_bytes) == 0);

    // Upload: other data to other blocks through the stage buffer, against the copies of before on a second slab.
    std::vector<uint8_t> up_ring(ring_bytes), up_blocks(n * blk);
    fill(up_ring, 21);
    fill(up_blocks, 22);
    std::vector<int32_t> dst;
    for (size_t i = 0; i < n; ++i) dst.push_back(static_cast<int32_t>((i * 37 + 5) % slab_blocks));   // 37 and 96: no repeat
    auto* d_slab2 = static_cast<uint8_t*>(be->alloc_vram(slab_blocks * blk));
    auto* d_ring2 = static_cast<uint8_t*>(be->alloc_vram(ring_bytes));
    CHECK(d_slab2 && d_ring2);
    be->copy_d2d(d_slab2, d_slab, slab_blocks * blk);
    for (size_t i = 0; i < n; ++i) be->copy_h2d(d_slab2 + static_cast<size_t>(dst[i]) * blk, up_blocks.data() + i * blk, blk);
    be->copy_h2d(d_ring2, up_ring.data(), ring_bytes);
    CHECK(stage.upload(*be, st, d_ring, up_ring.data(), ring_bytes, d_slab, blk, dst.data(), n, up_blocks.data()));
    CHECK(cudaStreamSynchronize(st) == cudaSuccess);
    std::vector<uint8_t> got(slab_blocks * blk), want(slab_blocks * blk), got_ring(ring_bytes), want_ring(ring_bytes);
    be->copy_d2h(got.data(), d_slab, got.size());
    be->copy_d2h(want.data(), d_slab2, want.size());
    be->copy_d2h(got_ring.data(), d_ring, ring_bytes);
    be->copy_d2h(want_ring.data(), d_ring2, ring_bytes);
    CHECK(got == want && got_ring == want_ring && got_ring == up_ring);
    for (size_t i = 0; i < n; ++i) {
        CHECK(std::memcmp(got.data() + static_cast<size_t>(dst[i]) * blk, up_blocks.data() + i * blk, blk) == 0);
    }
    // Save after the upload gives the uploaded bytes back (a checkpoint that is restored and saved again).
    CHECK(stage.snapshot(*be, st, d_ring, ring_bytes, d_slab, blk, dst.data(), n));
    CHECK(std::memcmp(stage.ring(), up_ring.data(), ring_bytes) == 0);
    CHECK(std::memcmp(stage.blocks(ring_bytes), up_blocks.data(), n * blk) == 0);
    // No ring bytes and no block: nothing to copy.
    CHECK(stage.upload(*be, st, d_ring, up_ring.data(), 0, d_slab, blk, dst.data(), 0, up_blocks.data()));
    CHECK(cudaStreamSynchronize(st) == cudaSuccess);

    // Growth: a larger request gives a new buffer of two times the size or more (few allocations for a context
    // that grows turn by turn); a smaller one keeps it; a request above the limit gives no buffer (the caller then
    // uses the copies of before) and keeps the buffer. release() gives the memory back.
    const size_t cap0 = stage.capacity();
    const size_t step = 4u << 20;
    uint8_t* p0 = stage.ensure(*be, cap0);
    CHECK(p0 && stage.allocs() == 1 && cap0 == step);
    uint8_t* p1 = stage.ensure(*be, cap0 + 1);
    CHECK(p1 && stage.allocs() == 2 && stage.capacity() == 2 * step);
    CHECK(stage.ensure(*be, 16) == p1 && stage.allocs() == 2);
    uint8_t* p2 = stage.ensure(*be, 5 * step - 3);            // above two times the size: the request in 4 MiB steps
    CHECK(p2 && stage.allocs() == 3 && stage.capacity() == 5 * step);
    CHECK(stage.ensure(*be, DSparkCkptStage::kMaxBytes + 1) == nullptr && stage.allocs() == 3 && stage.capacity() == 5 * step);
    CHECK(!stage.snapshot(*be, st, d_ring, DSparkCkptStage::kMaxBytes, d_slab, blk, dst.data(), 1));
    CHECK(!stage.upload(*be, st, d_ring, up_ring.data(), DSparkCkptStage::kMaxBytes, d_slab, blk, dst.data(), 1, up_blocks.data()));
    CHECK(cudaStreamSynchronize(st) == cudaSuccess);
    uint8_t* p3 = stage.ensure(*be, DSparkCkptStage::kMaxBytes - step - 1);   // two times 20 MiB is below the request
    CHECK(p3 && stage.allocs() == 4 && stage.capacity() == DSparkCkptStage::kMaxBytes - step);
    uint8_t* p4 = stage.ensure(*be, DSparkCkptStage::kMaxBytes - 1);          // two times the size is above the limit
    CHECK(p4 && stage.allocs() == 5 && stage.capacity() == DSparkCkptStage::kMaxBytes);
    stage.release(*be);
    CHECK(stage.capacity() == 0);
    stage.release(*be);  // empty: no effect
    CHECK(stage.snapshot(*be, st, d_ring, ring_bytes, d_slab, blk, dst.data(), 3) && stage.allocs() == 6);
    stage.release(*be);

    // No pinned memory: each call reports it and queues no copy.
    NoPinnedBackend none;
    DSparkCkptStage s2;
    CHECK(s2.ensure(none, 64) == nullptr && s2.allocs() == 0 && s2.capacity() == 0);
    CHECK(!s2.snapshot(none, st, d_ring, ring_bytes, d_slab, blk, dst.data(), 3));
    CHECK(!s2.upload(none, st, d_ring, up_ring.data(), ring_bytes, d_slab, blk, dst.data(), 3, up_blocks.data()));
    s2.release(none);
    none.free_vram(none.alloc_vram(1));
    none.copy_d2h(nullptr, nullptr, 0);
    none.copy_h2d(nullptr, nullptr, 0);
    none.copy_d2d(nullptr, nullptr, 0);
    none.zero_vram(nullptr, 0);
    none.sync();

    be->free_vram(d_slab);
    be->free_vram(d_ring);
    be->free_vram(d_slab2);
    be->free_vram(d_ring2);
    std::printf("[PASS] test_stage\n");
    return 0;
}

}  // namespace

int main() {
    if (test_switch() != 0) return 1;
    if (test_writer() != 0) return 1;
    if (test_stage() != 0) return 1;
    std::printf("\nALL TURN-FAST TESTS PASSED\n");
    return 0;
}
