// INK4060_TURN_FAST: the switch (src/core/turn_fast.hpp), the one-job writer thread, the counters text, the
// pinned stage buffer of the drafter checkpoint (src/engine/dspark_ckpt_io.hpp) and the checkpoint code that the
// drafter calls (src/engine/dspark_ckpt_glue.hpp: RAM entry list, layer-1 window of a restore, the copies of a save
// and of a restore with mask 0 against mask 6). The stage buffer is compared with the block-by-block copies that it
// replaces. About 10 MiB of VRAM, up to 72 MiB of pinned host memory.

#include "cache/cuda_backend.hpp"
#include "core/host_times.hpp"
#include "core/turn_fast.hpp"
#include "engine/dspark_ckpt_glue.hpp"
#include "engine/dspark_ckpt_io.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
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
    // test hook: a mask in place of the environment (the low 4 bits), a negative value = the environment again
    for (int m : {0, 6, 7, 8, 15}) {
        set_turn_fast_override(m);
        CHECK(turn_fast_env() == m);
    }
    set_turn_fast_override(16 + 5);
    CHECK(turn_fast_env() == 5);
    set_turn_fast_override(-1);
    CHECK(turn_fast_env() == env);
    set_turn_fast_override(-7);
    CHECK(turn_fast_env() == env);
    set_turn_fast_override(-1);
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
    // A job that ends with an exception is counted; the thread takes the next job.
    CHECK(w.failed() == 0);
    CHECK(w.submit([]() { throw std::runtime_error("write failed"); }));
    w.drain();
    CHECK(w.failed() == 1 && !w.busy());
    CHECK(w.submit([&]() { ++done; }));
    w.drain();
    CHECK(done.load() == 5 && w.failed() == 1 && w.submitted() == 7);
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

// The real CUDA backend without pinned memory: the stage buffer cannot be made, the copies are those of before.
class NoStageBackend final : public MemoryBackend {
public:
    explicit NoStageBackend(CudaMemoryBackend& be) : be_(be) {}
    void* alloc_vram(size_t n) override { return be_.alloc_vram(n); }
    void free_vram(void* p) override { be_.free_vram(p); }
    void* alloc_pinned_ram(size_t) override { return nullptr; }
    void free_pinned_ram(void*) override {}
    void copy_d2h(void* d, const void* s, size_t n) override { be_.copy_d2h(d, s, n); }
    void copy_h2d(void* d, const void* s, size_t n) override { be_.copy_h2d(d, s, n); }
    void copy_d2d(void* d, const void* s, size_t n) override { be_.copy_d2d(d, s, n); }
    void zero_vram(void* p, size_t n) override { be_.zero_vram(p, n); }
    void sync() override { be_.sync(); }

private:
    CudaMemoryBackend& be_;
};

// CUDA calls that fail on request (DSparkCkptOps). g_copy_fail_at: the number of the queued copy that fails (0 = the
// next one; it copies nothing); -1 = none. g_sync_fail: the synchronisation runs and reports an error.
int g_copy_calls = 0;
int g_copy_fail_at = -1;
bool g_sync_fail = false;
cudaError_t fault_copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    if (g_copy_calls++ == g_copy_fail_at) return cudaErrorInvalidValue;
    return cudaMemcpyAsync(dst, src, bytes, kind, stream);
}
cudaError_t fault_sync(cudaStream_t stream) {
    const cudaError_t e = cudaStreamSynchronize(stream);
    return g_sync_fail ? cudaErrorUnknown : e;
}
DSparkCkptOps fault_ops(int copy_fail_at, bool sync_fail) {
    g_copy_calls = 0;
    g_copy_fail_at = copy_fail_at;
    g_sync_fail = sync_fail;
    DSparkCkptOps o;
    o.copy = &fault_copy;
    o.sync = &fault_sync;
    return o;
}

DSparkPrefixCheckpoint make_entry(uint64_t hash, size_t bytes, uint8_t tag) {
    DSparkPrefixCheckpoint c;
    c.hash = hash;
    c.ctx_start = static_cast<int>(tag);
    c.ctx_len = 100 + static_cast<int>(tag);
    c.total_bytes = bytes;
    c.f_rnn_bf16.assign(4, static_cast<uint16_t>(tag));
    c.local_rings.assign(8, tag);
    c.global_blocks_data.assign(16, static_cast<uint8_t>(tag + 1));
    return c;
}

// RAM entry list: find, move to front, insert with eviction from the back (the list of DSparkDrafter).
int test_ram_list() {
    DSparkCkptRamList l;
    CHECK(l.entries() == 0 && l.bytes() == 0 && l.find(1) == nullptr && !l.touch(1));
    const DSparkPrefixCheckpoint* a = l.insert(make_entry(1, 100, 10), 1000);
    const DSparkPrefixCheckpoint* b = l.insert(make_entry(2, 200, 20), 1000);
    const DSparkPrefixCheckpoint* c = l.insert(make_entry(3, 300, 30), 1000);
    CHECK(l.entries() == 3 && l.bytes() == 600);
    CHECK(a && b && c && l.find(1) == a && l.find(2) == b && l.find(3) == c);   // an entry does not move
    CHECK(a->hash == 1 && a->ctx_start == 10 && a->ctx_len == 110 && a->total_bytes == 100);
    CHECK(a->f_rnn_bf16 == std::vector<uint16_t>(4, 10) && a->local_rings == std::vector<uint8_t>(8, 10));
    CHECK(a->global_blocks_data == std::vector<uint8_t>(16, 11));
    // Order now (newest first): 3, 2, 1. find() does not change it: the next insert that needs room removes entry 1.
    CHECK(l.find(1) == a);
    const DSparkPrefixCheckpoint* d = l.insert(make_entry(4, 500, 40), 1000);   // 600 + 500 > 1000: entry 1 goes; 1000 fits
    CHECK(l.entries() == 3 && l.bytes() == 1000 && l.find(1) == nullptr && l.find(2) == b && l.find(3) == c && l.find(4) == d);
    // touch() moves entry 2 to the front: order 2, 4, 3. An entry of 400 removes 3 and then 4.
    CHECK(l.touch(2) && !l.touch(99));
    CHECK(l.find(2) == b && b->local_rings == std::vector<uint8_t>(8, 20));
    const DSparkPrefixCheckpoint* e = l.insert(make_entry(5, 400, 50), 1000);
    CHECK(l.entries() == 2 && l.bytes() == 600 && l.find(3) == nullptr && l.find(4) == nullptr && l.find(2) == b && l.find(5) == e);
    // The budget is exact: 600 + 400 fits in 1000 with no removal.
    l.insert(make_entry(6, 400, 60), 1000);
    CHECK(l.entries() == 3 && l.bytes() == 1000);
    // An entry above the budget removes each other entry and is stored (the caller tests the size before).
    const DSparkPrefixCheckpoint* f = l.insert(make_entry(7, 5000, 70), 1000);
    CHECK(l.entries() == 1 && l.bytes() == 5000 && l.find(7) == f && l.find(2) == nullptr && l.find(6) == nullptr);
    // A touch of the only entry, and of the entry at the front.
    CHECK(l.touch(7) && l.find(7) == f);
    l.clear();
    CHECK(l.entries() == 0 && l.bytes() == 0 && l.find(7) == nullptr && !l.touch(7));
    const DSparkPrefixCheckpoint* g = l.insert(make_entry(8, 10, 80), 0);   // empty list: stored with any budget
    CHECK(g && l.entries() == 1 && l.bytes() == 10 && g->hash == 8);
    std::printf("[PASS] test_ram_list\n");
    return 0;
}

// The layer-1 window of a restore: which blocks of the checkpoint are uploaded, and the context of the sequence.
int test_window() {
    const size_t blk = 1000;
    // No window: all blocks.
    DSparkCkptWindow w = dspark_ckpt_window(10 * blk, blk, 16, 0, 0, 155);
    CHECK(w.skip == 0 && w.n_blocks == 10 && w.ctx_start == 0 && w.ctx_len == 155);
    // Window of 64 tokens: 4 blocks + 1 are kept, the 5 oldest blocks are not uploaded; the context starts 80 tokens later.
    w = dspark_ckpt_window(10 * blk, blk, 16, 64, 0, 155);
    CHECK(w.skip == 5 && w.n_blocks == 5 && w.ctx_start == 80 && w.ctx_len == 75);
    // A checkpoint that starts inside the text (its own window moved before the save).
    w = dspark_ckpt_window(10 * blk, blk, 16, 64, 320, 155);
    CHECK(w.skip == 5 && w.n_blocks == 5 && w.ctx_start == 400 && w.ctx_len == 75);
    // A window that is not a multiple of the block: rounded up (65 tokens -> 5 blocks + 1).
    w = dspark_ckpt_window(10 * blk, blk, 16, 65, 0, 155);
    CHECK(w.skip == 4 && w.n_blocks == 6 && w.ctx_start == 64 && w.ctx_len == 91);
    w = dspark_ckpt_window(10 * blk, blk, 16, 1, 0, 155);
    CHECK(w.skip == 8 && w.n_blocks == 2 && w.ctx_start == 128 && w.ctx_len == 27);
    // As many blocks as the window keeps, or fewer: all blocks.
    w = dspark_ckpt_window(5 * blk, blk, 16, 64, 7, 70);
    CHECK(w.skip == 0 && w.n_blocks == 5 && w.ctx_start == 7 && w.ctx_len == 70);
    w = dspark_ckpt_window(2 * blk, blk, 16, 16384, 0, 20);
    CHECK(w.skip == 0 && w.n_blocks == 2 && w.ctx_start == 0 && w.ctx_len == 20);
    w = dspark_ckpt_window(6 * blk, blk, 16, 64, 0, 90);
    CHECK(w.skip == 1 && w.n_blocks == 5 && w.ctx_start == 16 && w.ctx_len == 74);
    // No block; a negative window is no window; bytes that are not whole blocks do not count.
    w = dspark_ckpt_window(0, blk, 16, 64, 3, 0);
    CHECK(w.skip == 0 && w.n_blocks == 0 && w.ctx_start == 3 && w.ctx_len == 0);
    w = dspark_ckpt_window(10 * blk, blk, 16, -5, 0, 155);
    CHECK(w.skip == 0 && w.n_blocks == 10);
    w = dspark_ckpt_window(10 * blk + 999, blk, 16, 64, 0, 155);
    CHECK(w.skip == 5 && w.n_blocks == 5);
    // The production shape: 18 KiB blocks, window 16,384 tokens, a context of 60,000 tokens (3,750 blocks).
    w = dspark_ckpt_window(3750ULL * 18432ULL, 18432, 16, 16384, 0, 60000);
    CHECK(w.skip == 3750 - 1025 && w.n_blocks == 1025 && w.ctx_start == 2725 * 16 && w.ctx_len == 60000 - 2725 * 16);
    std::printf("[PASS] test_window\n");
    return 0;
}

// Failed CUDA calls in the stage buffer: each call reports it; the synchronisation of a save runs also after a
// failed copy.
int test_stage_faults() {
    auto be = std::make_shared<CudaMemoryBackend>();
    cudaStream_t st = be->stream();
    const size_t ring_bytes = 512, blk = 256;
    auto* d_slab = static_cast<uint8_t*>(be->alloc_vram(8 * blk));
    auto* d_ring = static_cast<uint8_t*>(be->alloc_vram(ring_bytes));
    CHECK(d_slab && d_ring);
    std::vector<uint8_t> h_slab(8 * blk), h_ring(ring_bytes), h_up(3 * blk);
    fill(h_slab, 31);
    fill(h_ring, 32);
    fill(h_up, 33);
    be->copy_h2d(d_slab, h_slab.data(), h_slab.size());
    be->copy_h2d(d_ring, h_ring.data(), h_ring.size());
    const int32_t ids[3] = {5, 1, 6};
    DSparkCkptStage stage;
    // The functions of the test with no fault: the result of the CUDA runtime.
    CHECK(stage.snapshot(*be, st, d_ring, ring_bytes, d_slab, blk, ids, 3, fault_ops(-1, false)));
    CHECK(g_copy_calls == 4 && std::memcmp(stage.ring(), h_ring.data(), ring_bytes) == 0);
    CHECK(std::memcmp(stage.blocks(ring_bytes) + 2 * blk, h_slab.data() + 6 * blk, blk) == 0);
    // Save: the ring copy fails (no block copy is queued), a block copy fails (the next is not queued), the
    // synchronisation fails.
    CHECK(!stage.snapshot(*be, st, d_ring, ring_bytes, d_slab, blk, ids, 3, fault_ops(0, false)));
    CHECK(g_copy_calls == 1);
    CHECK(!stage.snapshot(*be, st, d_ring, ring_bytes, d_slab, blk, ids, 3, fault_ops(2, false)));
    CHECK(g_copy_calls == 3);
    CHECK(!stage.snapshot(*be, st, nullptr, ring_bytes, d_slab, blk, ids, 3, fault_ops(0, false)));   // no ring: block 0 fails
    CHECK(g_copy_calls == 1);
    CHECK(!stage.snapshot(*be, st, d_ring, ring_bytes, d_slab, blk, ids, 3, fault_ops(-1, true)));
    CHECK(g_copy_calls == 4);
    // Restore: a block copy fails (the ring copy is not queued), the ring copy fails.
    CHECK(!stage.upload(*be, st, d_ring, h_ring.data(), ring_bytes, d_slab, blk, ids, 3, h_up.data(), fault_ops(1, false)));
    CHECK(g_copy_calls == 2);
    CHECK(cudaStreamSynchronize(st) == cudaSuccess);
    CHECK(!stage.upload(*be, st, d_ring, h_ring.data(), ring_bytes, d_slab, blk, ids, 3, h_up.data(), fault_ops(3, false)));
    CHECK(g_copy_calls == 4);
    CHECK(cudaStreamSynchronize(st) == cudaSuccess);
    CHECK(stage.upload(*be, st, d_ring, h_ring.data(), ring_bytes, d_slab, blk, ids, 3, h_up.data(), fault_ops(-1, false)));
    CHECK(g_copy_calls == 4 && cudaStreamSynchronize(st) == cudaSuccess);
    std::vector<uint8_t> got(8 * blk);
    be->copy_d2h(got.data(), d_slab, got.size());
    for (int i = 0; i < 3; ++i) CHECK(std::memcmp(got.data() + static_cast<size_t>(ids[i]) * blk, h_up.data() + i * blk, blk) == 0);
    CHECK(stage.allocs() == 1);
    stage.release(*be);
    be->free_vram(d_slab);
    be->free_vram(d_ring);
    std::printf("[PASS] test_stage_faults\n");
    return 0;
}

// Checkpoint save as DSparkDrafter::save_prefix_checkpoint calls it: mask 0 (the copies of before) against mask 6
// (stage buffer) give equal checkpoint bytes, for a ring on the device and for a ring in host memory; the plain path
// above the size limit and with no pinned memory; the error returns.
int test_copier_save() {
    auto be = std::make_shared<CudaMemoryBackend>();
    cudaStream_t st = be->stream();
    const size_t ring_bytes = 6000, blk = 1024;
    const int slab_blocks = 96;
    auto* d_slab = static_cast<uint8_t*>(be->alloc_vram(slab_blocks * blk));
    auto* d_ring = static_cast<uint8_t*>(be->alloc_vram(ring_bytes));
    CHECK(d_slab && d_ring);
    std::vector<uint8_t> h_slab(slab_blocks * blk), h_ring(ring_bytes), ram_ring(ring_bytes);
    fill(h_slab, 41);
    fill(h_ring, 42);
    fill(ram_ring, 43);
    be->copy_h2d(d_slab, h_slab.data(), h_slab.size());
    be->copy_h2d(d_ring, h_ring.data(), h_ring.size());
    std::vector<int32_t> ids;   // the blocks of one sequence in the order of its context (scattered in the slab)
    for (int i = 0; i < 20; ++i) ids.push_back(40 + i);
    for (int i = 0; i < 20; ++i) ids.push_back(39 - i);
    for (int i = 0; i < 10; ++i) ids.push_back(60 + 3 * i);
    const size_t n = ids.size();
    std::vector<uint8_t> want_blocks(n * blk);
    for (size_t i = 0; i < n; ++i) std::memcpy(want_blocks.data() + i * blk, h_slab.data() + static_cast<size_t>(ids[i]) * blk, blk);

    DSparkCkptCopier c0, c6;
    CHECK(c0.save_stage() == 0 && c0.save_plain() == 0 && c0.upload_stage() == 0 && c0.upload_plain() == 0);
    CHECK(c0.stage_allocs() == 0 && c0.stage_bytes() == 0);
    std::vector<uint8_t> r0, b0, r6, b6;
    // Ring on the device.
    CHECK(c0.save(*be, st, 0, true, d_ring, nullptr, ring_bytes, d_slab, blk, ids.data(), n, r0, b0));
    CHECK(c6.save(*be, st, 6, true, d_ring, nullptr, ring_bytes, d_slab, blk, ids.data(), n, r6, b6));
    CHECK(r0 == r6 && b0 == b6 && r0 == h_ring && b0 == want_blocks);
    CHECK(c0.save_plain() == 1 && c0.save_stage() == 0 && c0.stage_allocs() == 0 && c0.stage_bytes() == 0);
    CHECK(c6.save_stage() == 1 && c6.save_plain() == 0 && c6.stage_allocs() == 1 && c6.stage_bytes() == (4u << 20));
    // Ring in host memory (the sequence has no resident ring slot): the ring bytes are those of the host copy for
    // both masks, also when a device pointer is given; the vectors of the call before are replaced.
    CHECK(c0.save(*be, st, 0, false, nullptr, ram_ring.data(), ring_bytes, d_slab, blk, ids.data(), n, r0, b0));
    CHECK(c6.save(*be, st, 6, false, d_ring, ram_ring.data(), ring_bytes, d_slab, blk, ids.data(), n, r6, b6));
    CHECK(r0 == r6 && b0 == b6 && r0 == ram_ring && b0 == want_blocks);
    CHECK(c0.save_plain() == 2 && c6.save_stage() == 2 && c6.stage_allocs() == 1);
    // A ring on the device and a host copy: the device ring.
    CHECK(c6.save(*be, st, 6, true, d_ring, ram_ring.data(), ring_bytes, d_slab, blk, ids.data(), n, r6, b6));
    CHECK(r6 == h_ring && b6 == want_blocks && c6.save_stage() == 3);
    CHECK(c0.save(*be, st, 0, true, d_ring, ram_ring.data(), ring_bytes, d_slab, blk, ids.data(), n, r0, b0));
    CHECK(r0 == h_ring && b0 == want_blocks && c0.save_plain() == 3);
    // Fewer blocks (a shorter context), no block.
    CHECK(c0.save(*be, st, 0, true, d_ring, nullptr, ring_bytes, d_slab, blk, ids.data(), 7, r0, b0));
    CHECK(c6.save(*be, st, 6, true, d_ring, nullptr, ring_bytes, d_slab, blk, ids.data(), 7, r6, b6));
    CHECK(r0 == r6 && b0 == b6 && b0.size() == 7 * blk && std::memcmp(b0.data(), want_blocks.data(), 7 * blk) == 0);
    CHECK(c0.save(*be, st, 0, true, d_ring, nullptr, ring_bytes, d_slab, blk, ids.data(), 0, r0, b0));
    CHECK(c6.save(*be, st, 6, true, d_ring, nullptr, ring_bytes, d_slab, blk, ids.data(), 0, r6, b6));
    CHECK(r0 == r6 && r0 == h_ring && b0.empty() && b6.empty());
    // Each bit alone: bit 2 is the save bit, bit 4 is not.
    DSparkCkptCopier c2, c4;
    CHECK(c2.save(*be, st, kTurnFastSaveStage, true, d_ring, nullptr, ring_bytes, d_slab, blk, ids.data(), n, r6, b6));
    CHECK(c2.save_stage() == 1 && c2.save_plain() == 0 && r6 == h_ring && b6 == want_blocks);
    CHECK(c4.save(*be, st, kTurnFastUploadStage | kTurnFastStageKeep | kTurnFastSsdAsync, true, d_ring, nullptr, ring_bytes, d_slab,
                  blk, ids.data(), n, r6, b6));
    CHECK(c4.save_stage() == 0 && c4.save_plain() == 1 && c4.stage_allocs() == 0 && r6 == h_ring && b6 == want_blocks);
    // No ring source: false, nothing is done.
    const uint64_t s6 = c6.save_stage(), p0 = c0.save_plain();
    r6.assign(3, 0x5A);
    b6.assign(5, 0x6B);
    CHECK(!c6.save(*be, st, 6, false, d_ring, nullptr, ring_bytes, d_slab, blk, ids.data(), n, r6, b6));
    CHECK(!c0.save(*be, st, 0, false, nullptr, nullptr, ring_bytes, d_slab, blk, ids.data(), n, r6, b6));
    CHECK(c6.save_stage() == s6 && c6.save_plain() == 0 && c0.save_plain() == p0 && c0.save_stage() == 0);
    CHECK(r6 == std::vector<uint8_t>(3, 0x5A) && b6 == std::vector<uint8_t>(5, 0x6B));

    // No pinned memory: mask 6 uses the copies of before, the bytes are equal.
    {
        NoStageBackend none(*be);
        DSparkCkptCopier cn;
        CHECK(cn.save(none, st, 6, true, d_ring, nullptr, ring_bytes, d_slab, blk, ids.data(), n, r6, b6));
        CHECK(r6 == h_ring && b6 == want_blocks);
        CHECK(cn.save_plain() == 1 && cn.save_stage() == 0 && cn.stage_allocs() == 0 && cn.stage_bytes() == 0);
        CHECK(cn.save(none, st, 6, false, nullptr, ram_ring.data(), ring_bytes, d_slab, blk, ids.data(), n, r6, b6));
        CHECK(r6 == ram_ring && b6 == want_blocks && cn.save_plain() == 2);
        cn.release(none);
        void* v = none.alloc_vram(16);
        CHECK(v != nullptr);
        none.zero_vram(v, 16);
        uint8_t z[16];
        std::memset(z, 1, sizeof(z));
        none.copy_h2d(v, z, 16);
        void* v2 = none.alloc_vram(16);
        none.copy_d2d(v2, v, 16);
        none.sync();
        uint8_t z2[16] = {};
        none.copy_d2h(z2, v2, 16);
        CHECK(std::memcmp(z, z2, 16) == 0);
        none.free_vram(v);
        none.free_vram(v2);
        none.free_pinned_ram(none.alloc_pinned_ram(16));
    }

    // Size limit of the stage buffer (72 MiB): a checkpoint of 71 blocks of 1 MiB uses it, one of 73 blocks uses the
    // copies of before. (The blocks of this checkpoint repeat 4 blocks of the device.)
    {
        const size_t big = 1u << 20;
        auto* d_big = static_cast<uint8_t*>(be->alloc_vram(4 * big));
        CHECK(d_big);
        std::vector<uint8_t> h_big(4 * big);
        fill(h_big, 44);
        be->copy_h2d(d_big, h_big.data(), h_big.size());
        std::vector<int32_t> rep_ids;
        for (int i = 0; i < 73; ++i) rep_ids.push_back((i * 3 + 1) % 4);
        DSparkCkptCopier cb0, cb6;
        for (size_t nb : {static_cast<size_t>(71), static_cast<size_t>(73)}) {
            CHECK(cb0.save(*be, st, 0, true, d_ring, nullptr, ring_bytes, d_big, big, rep_ids.data(), nb, r0, b0));
            CHECK(cb6.save(*be, st, 6, true, d_ring, nullptr, ring_bytes, d_big, big, rep_ids.data(), nb, r6, b6));
            CHECK(r0 == r6 && r0 == h_ring && b0.size() == nb * big && b0 == b6);
            for (size_t i = 0; i < nb; ++i) {
                CHECK(std::memcmp(b6.data() + i * big, h_big.data() + static_cast<size_t>(rep_ids[i]) * big, big) == 0);
            }
        }
        CHECK(cb0.save_plain() == 2 && cb0.save_stage() == 0);
        CHECK(cb6.save_stage() == 1 && cb6.save_plain() == 1 && cb6.stage_allocs() == 1);
        CHECK(cb6.stage_bytes() == DSparkCkptStage::kMaxBytes);
        cb6.release(*be);
        cb0.release(*be);   // no buffer: no effect
        be->free_vram(d_big);
    }

    // Error returns. Stage path: a failed copy or a failed synchronisation gives false, and the save is not counted.
    {
        DSparkCkptCopier cf;
        r6.assign(3, 0x5A);
        b6.assign(5, 0x6B);
        cf.set_ops(fault_ops(2, false));
        CHECK(!cf.save(*be, st, 6, true, d_ring, nullptr, ring_bytes, d_slab, blk, ids.data(), n, r6, b6));
        CHECK(cf.save_stage() == 0 && cf.save_plain() == 0 && cf.stage_bytes() == (4u << 20));
        CHECK(r6 == std::vector<uint8_t>(3, 0x5A) && b6 == std::vector<uint8_t>(5, 0x6B));   // the entry vectors are not made
        cf.set_ops(fault_ops(-1, true));
        CHECK(!cf.save(*be, st, 6, true, d_ring, nullptr, ring_bytes, d_slab, blk, ids.data(), n, r6, b6));
        CHECK(cf.save_stage() == 0 && cf.save_plain() == 0);
        // Plain path: a failed synchronisation gives false. A failed copy call is not tested by the path of before
        // (the synchronisation reports the state of the stream): the call returns true.
        cf.set_ops(fault_ops(-1, true));
        CHECK(!cf.save(*be, st, 0, true, d_ring, nullptr, ring_bytes, d_slab, blk, ids.data(), n, r6, b6));
        CHECK(cf.save_plain() == 1 && g_copy_calls == static_cast<int>(n));
        cf.set_ops(fault_ops(1, false));
        CHECK(cf.save(*be, st, 0, false, nullptr, ram_ring.data(), ring_bytes, d_slab, blk, ids.data(), n, r6, b6));
        CHECK(cf.save_plain() == 2 && g_copy_calls == static_cast<int>(n) && r6 == ram_ring);
        CHECK(std::memcmp(b6.data(), want_blocks.data(), blk) == 0);
        CHECK(std::memcmp(b6.data() + 2 * blk, want_blocks.data() + 2 * blk, (n - 2) * blk) == 0);
        // With the functions of the CUDA runtime again, the same object saves through the stage buffer.
        cf.set_ops(DSparkCkptOps{});
        CHECK(cf.save(*be, st, 6, true, d_ring, nullptr, ring_bytes, d_slab, blk, ids.data(), n, r6, b6));
        CHECK(r6 == h_ring && b6 == want_blocks && cf.save_stage() == 1 && cf.stage_allocs() == 1);
        cf.release(*be);
    }
    c0.release(*be);
    c6.release(*be);
    c2.release(*be);
    c4.release(*be);
    be->free_vram(d_slab);
    be->free_vram(d_ring);
    std::printf("[PASS] test_copier_save\n");
    return 0;
}

// One device side of a restore: a slab, a ring, a recurrent-context buffer and the free list of the slab.
struct UploadRig {
    static constexpr size_t kRing = 6000, kBlk = 1024, kRnn = 96;
    static constexpr int kBlocks = 96;
    MemoryBackend* be = nullptr;
    uint8_t *d_slab = nullptr, *d_ring = nullptr, *d_rnn = nullptr;
    std::vector<int32_t> free_blocks, seq_blocks;
    int pin_calls = 0;
    size_t seq_at_pin = 0;

    bool init(MemoryBackend& b) {
        be = &b;
        d_slab = static_cast<uint8_t*>(b.alloc_vram(kBlocks * kBlk));
        d_ring = static_cast<uint8_t*>(b.alloc_vram(kRing));
        d_rnn = static_cast<uint8_t*>(b.alloc_vram(kRnn * 2));
        return d_slab && d_ring && d_rnn;
    }
    // The device bytes of before the restore (the same for each rig) and a free list in a scattered order.
    void reset() {
        std::vector<uint8_t> s(kBlocks * kBlk), r(kRing), f(kRnn * 2);
        fill(s, 51);
        fill(r, 52);
        fill(f, 53);
        be->copy_h2d(d_slab, s.data(), s.size());
        be->copy_h2d(d_ring, r.data(), r.size());
        be->copy_h2d(d_rnn, f.data(), f.size());
        free_blocks.clear();
        for (int i = 0; i < kBlocks; ++i) free_blocks.push_back((i * 37 + 5) % kBlocks);   // 37 and 96: each id one time
        seq_blocks.clear();
        pin_calls = 0;
        seq_at_pin = 0;
    }
    std::vector<uint8_t> slab() const {
        std::vector<uint8_t> v(kBlocks * kBlk);
        be->copy_d2h(v.data(), d_slab, v.size());
        return v;
    }
    std::vector<uint8_t> ring() const {
        std::vector<uint8_t> v(kRing);
        be->copy_d2h(v.data(), d_ring, v.size());
        return v;
    }
    std::vector<uint8_t> rnn() const {
        std::vector<uint8_t> v(kRnn * 2);
        be->copy_d2h(v.data(), d_rnn, v.size());
        return v;
    }
    void free_all() {
        be->free_vram(d_slab);
        be->free_vram(d_ring);
        be->free_vram(d_rnn);
    }
};

// One restore on a rig. The ring of the sequence is the ring of the rig; the call that gives it must come after the
// blocks were taken (the order of DSparkDrafter: blocks, pin_local_ring, ring copy).
bool rig_upload(DSparkCkptCopier& c, UploadRig& g, MemoryBackend& be, cudaStream_t st, int mask, const std::vector<uint8_t>& rings,
                const std::vector<uint8_t>& blocks, size_t skip, size_t n_blocks, const std::vector<uint16_t>& rnn) {
    return c.upload(be, st, mask, rings, UploadRig::kRing, blocks.data(), skip, n_blocks, UploadRig::kBlk, g.d_slab, g.free_blocks,
                    g.seq_blocks,
                    [&g]() -> void* {
                        ++g.pin_calls;
                        g.seq_at_pin = g.seq_blocks.size();
                        return g.d_ring;
                    },
                    g.d_rnn, rnn.data(), rnn.size());
}

// Checkpoint restore as DSparkDrafter::upload_prefix_checkpoint calls it: mask 0 against mask 6 give equal device
// ring and slab bytes; a layer-1 window (skip > 0) uploads the newest blocks of the checkpoint (a wrong offset into
// the block data fails here); the plain path with a ring of another size, above the size limit and with no pinned
// memory; the error returns.
int test_copier_upload() {
    auto be = std::make_shared<CudaMemoryBackend>();
    cudaStream_t st = be->stream();
    const size_t ring_bytes = UploadRig::kRing, blk = UploadRig::kBlk;
    UploadRig g0, g6;
    CHECK(g0.init(*be) && g6.init(*be));
    // A checkpoint of 60 blocks (960 context tokens from position 32): each block has its own bytes.
    const size_t ck_blocks = 60;
    std::vector<uint8_t> ck_rings(ring_bytes), ck_data(ck_blocks * blk);
    std::vector<uint16_t> ck_rnn(UploadRig::kRnn);
    fill(ck_rings, 61);
    fill(ck_data, 62);
    for (size_t i = 0; i < ck_rnn.size(); ++i) ck_rnn[i] = static_cast<uint16_t>(0x3c00u + i * 7u);
    for (size_t i = 1; i < ck_blocks; ++i) CHECK(std::memcmp(ck_data.data(), ck_data.data() + i * blk, blk) != 0);
    std::vector<uint8_t> rnn_bytes(ck_rnn.size() * 2);
    std::memcpy(rnn_bytes.data(), ck_rnn.data(), rnn_bytes.size());
    g0.reset();
    const std::vector<uint8_t> slab_before = g0.slab(), ring_before = g0.ring(), rnn_before = g0.rnn();
    const std::vector<int32_t> free_before = g0.free_blocks;

    DSparkCkptCopier c0, c6;
    // The expected device state: block i of the uploaded part (block skip + i of the checkpoint) is in the slab block
    // that the free list gives at its turn (from the back); each other block is not changed.
    auto expect = [&](const UploadRig& g, size_t skip, size_t nb, bool with_rnn) -> int {
        CHECK(g.pin_calls == 1 && g.seq_at_pin == nb);
        CHECK(g.seq_blocks.size() == nb && g.free_blocks.size() == free_before.size() - nb);
        std::vector<uint8_t> want = slab_before;
        for (size_t i = 0; i < nb; ++i) {
            const int32_t b = free_before[free_before.size() - 1 - i];
            CHECK(g.seq_blocks[i] == b);
            std::memcpy(want.data() + static_cast<size_t>(b) * blk, ck_data.data() + (skip + i) * blk, blk);
        }
        CHECK(std::equal(g.free_blocks.begin(), g.free_blocks.end(), free_before.begin()));
        CHECK(g.slab() == want);
        CHECK(g.ring() == ck_rings);
        CHECK(g.rnn() == (with_rnn ? rnn_bytes : rnn_before));
        return 0;
    };
    // (window tokens, expected skip): no window; windows that keep 5, 17 and 33 blocks of the 60; a window that
    // keeps all blocks.
    const int windows[][2] = {{0, 0}, {64, 55}, {256, 43}, {512, 27}, {16384, 0}};
    uint64_t n_up = 0;
    for (const auto& wc : windows) {
        const DSparkCkptWindow w = dspark_ckpt_window(ck_data.size(), blk, 16, wc[0], 32, 960);
        CHECK(w.skip == static_cast<size_t>(wc[1]) && w.n_blocks == ck_blocks - w.skip);
        CHECK(w.ctx_start == 32 + 16 * wc[1] && w.ctx_len == 960 - 16 * wc[1]);
        g0.reset();
        g6.reset();
        CHECK(rig_upload(c0, g0, *be, st, 0, ck_rings, ck_data, w.skip, w.n_blocks, ck_rnn));
        CHECK(rig_upload(c6, g6, *be, st, 6, ck_rings, ck_data, w.skip, w.n_blocks, ck_rnn));
        ++n_up;
        if (expect(g0, w.skip, w.n_blocks, true) != 0) return 1;
        if (expect(g6, w.skip, w.n_blocks, true) != 0) return 1;
        CHECK(g0.slab() == g6.slab() && g0.ring() == g6.ring() && g0.rnn() == g6.rnn() && g0.seq_blocks == g6.seq_blocks);
        CHECK(c0.upload_plain() == n_up && c0.upload_stage() == 0 && c0.stage_allocs() == 0 && c0.stage_bytes() == 0);
        CHECK(c6.upload_stage() == n_up && c6.upload_plain() == 0 && c6.stage_allocs() == 1 && c6.stage_bytes() == (4u << 20));
    }
    // The scenario of the review (B1): the stage path with a block-data offset that forgets the window (skip 0 where
    // the window gives 55) puts other bytes on the device than the copies of before. The comparison above sees it.
    {
        g0.reset();
        g6.reset();
        DSparkCkptCopier cw;
        CHECK(rig_upload(c0, g0, *be, st, 0, ck_rings, ck_data, 55, 5, ck_rnn));
        CHECK(rig_upload(cw, g6, *be, st, 6, ck_rings, ck_data, 0, 5, ck_rnn));
        ++n_up;
        CHECK(g0.slab() != g6.slab() && g0.seq_blocks == g6.seq_blocks && g0.ring() == g6.ring());
        cw.release(*be);
    }
    // A sequence that had blocks before the call keeps them at the front of its list (the drafter releases first;
    // the copier only appends).
    {
        g6.reset();
        g6.seq_blocks.push_back(-7);
        CHECK(rig_upload(c6, g6, *be, st, 6, ck_rings, ck_data, 58, 2, ck_rnn));
        CHECK(g6.seq_blocks.size() == 3 && g6.seq_blocks[0] == -7 && g6.seq_blocks[1] == free_before.back() && g6.seq_at_pin == 3);
        CHECK(c6.upload_stage() == 6);
        std::vector<uint8_t> want = slab_before;
        for (size_t i = 0; i < 2; ++i) {
            std::memcpy(want.data() + static_cast<size_t>(g6.seq_blocks[1 + i]) * blk, ck_data.data() + (58 + i) * blk, blk);
        }
        CHECK(g6.slab() == want);
    }
    // No recurrent context: its device buffer is not changed. No block: the ring only.
    g0.reset();
    g6.reset();
    CHECK(rig_upload(c0, g0, *be, st, 0, ck_rings, ck_data, 50, 10, std::vector<uint16_t>{}));
    CHECK(rig_upload(c6, g6, *be, st, 6, ck_rings, ck_data, 50, 10, std::vector<uint16_t>{}));
    if (expect(g0, 50, 10, false) != 0 || expect(g6, 50, 10, false) != 0) return 1;
    g0.reset();
    g6.reset();
    CHECK(rig_upload(c0, g0, *be, st, 0, ck_rings, ck_data, 60, 0, ck_rnn));
    CHECK(rig_upload(c6, g6, *be, st, 6, ck_rings, ck_data, 60, 0, ck_rnn));
    if (expect(g0, 60, 0, true) != 0 || expect(g6, 60, 0, true) != 0) return 1;
    // Each bit alone: bit 4 is the restore bit, bit 2 is not.
    {
        DSparkCkptCopier c2, c4;
        g0.reset();
        g6.reset();
        CHECK(rig_upload(c2, g0, *be, st, kTurnFastSaveStage | kTurnFastStageKeep | kTurnFastSsdAsync, ck_rings, ck_data, 43, 17, ck_rnn));
        CHECK(rig_upload(c4, g6, *be, st, kTurnFastUploadStage, ck_rings, ck_data, 43, 17, ck_rnn));
        if (expect(g0, 43, 17, true) != 0 || expect(g6, 43, 17, true) != 0) return 1;
        CHECK(c2.upload_plain() == 1 && c2.upload_stage() == 0 && c2.stage_allocs() == 0);
        CHECK(c4.upload_stage() == 1 && c4.upload_plain() == 0 && c4.stage_allocs() == 1);
        c2.release(*be);
        c4.release(*be);
    }
    // A ring of another size in the checkpoint (an entry of another build): the copies of before for mask 6.
    {
        std::vector<uint8_t> long_rings = ck_rings;
        long_rings.resize(ring_bytes + 64, 0x77);
        DSparkCkptCopier cr;
        g0.reset();
        g6.reset();
        CHECK(rig_upload(c0, g0, *be, st, 0, long_rings, ck_data, 43, 17, ck_rnn));
        CHECK(rig_upload(cr, g6, *be, st, 6, long_rings, ck_data, 43, 17, ck_rnn));
        if (expect(g0, 43, 17, true) != 0 || expect(g6, 43, 17, true) != 0) return 1;
        CHECK(cr.upload_plain() == 1 && cr.upload_stage() == 0 && cr.stage_allocs() == 0);
    }
    // No pinned memory: the copies of before for mask 6, equal device bytes.
    {
        NoStageBackend none(*be);
        DSparkCkptCopier cn;
        g0.reset();
        g6.reset();
        CHECK(rig_upload(c0, g0, *be, st, 0, ck_rings, ck_data, 27, 33, ck_rnn));
        CHECK(rig_upload(cn, g6, none, st, 6, ck_rings, ck_data, 27, 33, ck_rnn));
        if (expect(g0, 27, 33, true) != 0 || expect(g6, 27, 33, true) != 0) return 1;
        CHECK(g0.slab() == g6.slab());
        CHECK(cn.upload_plain() == 1 && cn.upload_stage() == 0 && cn.stage_allocs() == 0 && cn.stage_bytes() == 0);
    }
    // Size limit of the stage buffer (72 MiB), blocks of 1 MiB: 71 blocks use it, 73 blocks use the copies of
    // before. The free list repeats 4 block ids, so a block of the device holds the last checkpoint block that
    // went to it; mask 0 and mask 6 must agree.
    {
        const size_t big = 1u << 20;
        auto* d_a = static_cast<uint8_t*>(be->alloc_vram(4 * big));
        auto* d_b = static_cast<uint8_t*>(be->alloc_vram(4 * big));
        CHECK(d_a && d_b);
        std::vector<uint8_t> big_data(73 * big), got_a(4 * big), got_b(4 * big), want(4 * big);
        fill(big_data, 63);
        DSparkCkptCopier cb0, cb6;
        for (size_t nb : {static_cast<size_t>(71), static_cast<size_t>(73)}) {
            std::vector<int32_t> free_a, seq_a, seq_b;
            for (size_t i = 0; i < nb; ++i) free_a.push_back(static_cast<int32_t>((i * 3 + 1) % 4));
            std::vector<int32_t> free_b = free_a;
            be->zero_vram(d_a, 4 * big);
            be->zero_vram(d_b, 4 * big);
            std::fill(want.begin(), want.end(), static_cast<uint8_t>(0));
            for (size_t i = 0; i < nb; ++i) {
                const int32_t b = free_a[nb - 1 - i];
                std::memcpy(want.data() + static_cast<size_t>(b) * big, big_data.data() + i * big, big);
            }
            CHECK(cb0.upload(*be, st, 0, ck_rings, ring_bytes, big_data.data(), 0, nb, big, d_a, free_a, seq_a,
                             [&]() -> void* { return g0.d_ring; }, g0.d_rnn, ck_rnn.data(), ck_rnn.size()));
            CHECK(cb6.upload(*be, st, 6, ck_rings, ring_bytes, big_data.data(), 0, nb, big, d_b, free_b, seq_b,
                             [&]() -> void* { return g6.d_ring; }, g6.d_rnn, ck_rnn.data(), ck_rnn.size()));
            be->copy_d2h(got_a.data(), d_a, got_a.size());
            be->copy_d2h(got_b.data(), d_b, got_b.size());
            CHECK(got_a == got_b && got_a == want && seq_a == seq_b && seq_a.size() == nb && free_a.empty() && free_b.empty());
            CHECK(g0.ring() == ck_rings && g6.ring() == ck_rings);
        }
        CHECK(cb0.upload_plain() == 2 && cb0.upload_stage() == 0);
        CHECK(cb6.upload_stage() == 1 && cb6.upload_plain() == 1 && cb6.stage_allocs() == 1);
        CHECK(cb6.stage_bytes() == DSparkCkptStage::kMaxBytes);
        cb6.release(*be);
        be->free_vram(d_a);
        be->free_vram(d_b);
    }
    // Error returns: false after a failed copy of the stage path and after a failed synchronisation of each path.
    // The blocks are taken from the free list (the drafter then releases the sequence).
    {
        DSparkCkptCopier cf;
        g6.reset();
        cf.set_ops(fault_ops(3, false));   // stage path: block copy 3 fails; the recurrent-context copy is still queued
        CHECK(!rig_upload(cf, g6, *be, st, 6, ck_rings, ck_data, 43, 17, ck_rnn));
        CHECK(g_copy_calls == 5 && cf.upload_stage() == 1 && cf.upload_plain() == 0);
        CHECK(g6.seq_blocks.size() == 17 && g6.free_blocks.size() == free_before.size() - 17 && g6.pin_calls == 1);
        g6.reset();
        cf.set_ops(fault_ops(-1, true));
        CHECK(!rig_upload(cf, g6, *be, st, 6, ck_rings, ck_data, 43, 17, ck_rnn));
        CHECK(g_copy_calls == 19 && cf.upload_stage() == 2);
        if (expect(g6, 43, 17, true) != 0) return 1;   // the copies ran; only the reported state is the error
        g6.reset();
        cf.set_ops(fault_ops(-1, true));
        CHECK(!rig_upload(cf, g6, *be, st, 0, ck_rings, ck_data, 43, 17, ck_rnn));
        CHECK(g_copy_calls == 19 && cf.upload_plain() == 1 && g6.seq_blocks.size() == 17);
        // Plain path: a failed copy call is not tested by the path of before; the call returns true.
        g6.reset();
        cf.set_ops(fault_ops(0, false));
        CHECK(rig_upload(cf, g6, *be, st, 0, ck_rings, ck_data, 43, 17, ck_rnn));
        CHECK(g_copy_calls == 19 && cf.upload_plain() == 2);
        cf.set_ops(DSparkCkptOps{});
        g6.reset();
        CHECK(rig_upload(cf, g6, *be, st, 6, ck_rings, ck_data, 43, 17, ck_rnn));
        if (expect(g6, 43, 17, true) != 0) return 1;
        cf.release(*be);
    }
    c0.release(*be);
    c6.release(*be);
    g0.free_all();
    g6.free_all();
    std::printf("[PASS] test_copier_upload\n");
    return 0;
}

// Save, then restore into another sequence, then save again: the bytes of the second checkpoint are those of the
// first (mask 0 and mask 6, with a window that drops the oldest blocks).
int test_copier_round_trip() {
    auto be = std::make_shared<CudaMemoryBackend>();
    cudaStream_t st = be->stream();
    const size_t ring_bytes = UploadRig::kRing, blk = UploadRig::kBlk;
    for (int mask : {0, 6, 2, 4}) {
        UploadRig g;
        CHECK(g.init(*be));
        g.reset();
        // The sequence holds 40 blocks: the last 40 of the free list.
        std::vector<int32_t> ids;
        for (int i = 0; i < 40; ++i) {
            ids.push_back(g.free_blocks.back());
            g.free_blocks.pop_back();
        }
        DSparkCkptCopier c;
        std::vector<uint8_t> rings1, blocks1, rings2, blocks2;
        CHECK(c.save(*be, st, mask, true, g.d_ring, nullptr, ring_bytes, g.d_slab, blk, ids.data(), ids.size(), rings1, blocks1));
        // Release, damage the device copy, restore with a window of 256 tokens (17 of the 40 blocks).
        for (auto it = ids.rbegin(); it != ids.rend(); ++it) g.free_blocks.push_back(*it);
        be->zero_vram(g.d_slab, UploadRig::kBlocks * blk);
        be->zero_vram(g.d_ring, ring_bytes);
        const DSparkCkptWindow w = dspark_ckpt_window(blocks1.size(), blk, 16, 256, 0, 640);
        CHECK(w.skip == 23 && w.n_blocks == 17);
        const std::vector<uint16_t> rnn(UploadRig::kRnn, 0x3c00);
        CHECK(rig_upload(c, g, *be, st, mask, rings1, blocks1, w.skip, w.n_blocks, rnn));
        CHECK(c.save(*be, st, mask, true, g.d_ring, nullptr, ring_bytes, g.d_slab, blk, g.seq_blocks.data(), g.seq_blocks.size(),
                     rings2, blocks2));
        CHECK(rings2 == rings1 && blocks2.size() == 17 * blk);
        CHECK(std::memcmp(blocks2.data(), blocks1.data() + 23 * blk, 17 * blk) == 0);
        CHECK(c.save_stage() + c.save_plain() == 2 && c.upload_stage() + c.upload_plain() == 1);
        CHECK(c.save_stage() == ((mask & kTurnFastSaveStage) ? 2u : 0u) && c.upload_stage() == ((mask & kTurnFastUploadStage) ? 1u : 0u));
        c.release(*be);
        g.free_all();
    }
    std::printf("[PASS] test_copier_round_trip\n");
    return 0;
}

}  // namespace

int main() {
    if (test_switch() != 0) return 1;
    if (test_writer() != 0) return 1;
    if (test_stage() != 0) return 1;
    if (test_ram_list() != 0) return 1;
    if (test_window() != 0) return 1;
    if (test_stage_faults() != 0) return 1;
    if (test_copier_save() != 0) return 1;
    if (test_copier_upload() != 0) return 1;
    if (test_copier_round_trip() != 0) return 1;
    std::printf("\nALL TURN-FAST TESTS PASSED\n");
    return 0;
}
