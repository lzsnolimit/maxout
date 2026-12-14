// CPU-only unit test of src/format/ple_nvme_reader.cpp (no GPU, no model files).
// The test writes a small synthetic ngram_embedding.safetensors into the temp directory, with known row contents,
// and checks gather_unique_rows and the split gather (begin_gather / finish_gather / cancel_gather) against the
// expected bytes and against each other: cold and warm hot cache, duplicates, many reads, several open gathers,
// ticket limits, cancel, empty batches, no hot cache, statistics, close with open gathers, a second thread, and
// read errors past the end of a truncated file.
#include "format/ple_nvme_reader.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using qwen4::PleNvmeReader;
namespace fs = std::filesystem;

static std::atomic<int> g_fail{0};
#define CHECK(c) do { if (!(c)) { std::printf("[FAIL] %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

namespace {

constexpr int kShards = 4;
constexpr int64_t kShardRows = 2048;
constexpr int64_t kTotalRows = kShards * kShardRows;
constexpr int kWords = PleNvmeReader::kPackedWordsPerRow;
constexpr int kRowBytes = PleNvmeReader::kPackedRowBytes;

// Expected word `w` of global row `g`.
uint16_t row_word(int64_t g, int w) {
    uint64_t x = static_cast<uint64_t>(g) * 65ULL + static_cast<uint64_t>(w) + 0x9E37ULL;
    x ^= x >> 13;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 29;
    return static_cast<uint16_t>(x & 0xFFFFu);
}

uint8_t head_of(int64_t g) { return static_cast<uint8_t>(g % 16); }

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

struct Layout {
    uint64_t data_base = 0;     // file offset of the data section
    uint64_t shard0_off = 0;    // data offset of shard 0
};

// Writes the synthetic file. With `keep_bytes` > 0 the file is cut after that many bytes. With `bad_shard`, the
// header declares one more shard (index kShards) at a negative data offset (-2^62): its file offsets are at or
// above 2^63, which are negative 64-bit read offsets, so the operating system refuses the read at once.
Layout write_file(const fs::path& path, uint64_t keep_bytes, bool bad_shard) {
    const uint64_t bias_bytes = 16ULL * 128ULL * 2ULL;
    const uint64_t offs_bytes = 16ULL * 8ULL;
    const uint64_t mult_bytes = 3ULL * 8ULL;
    const uint64_t shard_bytes = static_cast<uint64_t>(kShardRows) * kRowBytes;
    uint64_t pos = 0;
    std::string hdr = "{\"__metadata__\":{\"format\":\"pt\"},";
    auto add = [&](const std::string& name, const char* dtype, const std::string& shape, uint64_t bytes) {
        hdr += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + shape + ",\"data_offsets\":[" +
               std::to_string(pos) + "," + std::to_string(pos + bytes) + "]},";
        pos += bytes;
    };
    add("x.head_bias", "F16", "[16,128]", bias_bytes);
    add("x.head_offsets", "I64", "[16]", offs_bytes);
    add("x.head_vocab_sizes", "I64", "[16]", offs_bytes);
    add("x.layer_multipliers", "I64", "[3]", mult_bytes);
    Layout lay;
    lay.shard0_off = pos;
    if (bad_shard) {
        const int64_t neg = -(int64_t{1} << 62);
        hdr += "\"x.shard_" + std::to_string(kShards) + ".trellis\":{\"dtype\":\"U16\",\"shape\":[" +
               std::to_string(kShardRows) + ",65],\"data_offsets\":[" + std::to_string(neg) + "," +
               std::to_string(neg + static_cast<int64_t>(shard_bytes)) + "]},";
    }
    // Shards in reverse order in the JSON: the reader must sort them by index.
    std::vector<uint64_t> shard_pos(kShards);
    for (int s = 0; s < kShards; ++s) shard_pos[s] = lay.shard0_off + static_cast<uint64_t>(s) * shard_bytes;
    for (int s = kShards - 1; s >= 0; --s) {
        hdr += "\"x.shard_" + std::to_string(s) + ".trellis\":{\"dtype\":\"U16\",\"shape\":[" +
               std::to_string(kShardRows) + ",65],\"data_offsets\":[" + std::to_string(shard_pos[s]) + "," +
               std::to_string(shard_pos[s] + shard_bytes) + "]}";
        hdr += (s > 0) ? "," : "}";
    }
    pos = lay.shard0_off + kShards * shard_bytes;
    lay.data_base = 8 + hdr.size();

    std::vector<char> data(static_cast<size_t>(pos));
    char* p = data.data();
    for (int i = 0; i < 16 * 128; ++i) {
        const uint16_t v = static_cast<uint16_t>(0x3C00 + i);
        std::memcpy(p + i * 2, &v, 2);
    }
    p += bias_bytes;
    for (int h = 0; h < 16; ++h) { const int64_t v = h * 512; std::memcpy(p + h * 8, &v, 8); }
    p += offs_bytes;
    for (int h = 0; h < 16; ++h) { const int64_t v = 512; std::memcpy(p + h * 8, &v, 8); }
    p += offs_bytes;
    const int64_t mult[3] = {3, 5, 7};
    std::memcpy(p, mult, sizeof(mult));
    for (int64_t g = 0; g < kTotalRows; ++g) {
        for (int w = 0; w < kWords; ++w) {
            const uint16_t v = row_word(g, w);
            std::memcpy(data.data() + lay.shard0_off + static_cast<uint64_t>(g) * kRowBytes + w * 2, &v, 2);
        }
    }
    const uint64_t hl = hdr.size();
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(&hl), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    uint64_t n = data.size();
    if (keep_bytes > 0) n = std::min<uint64_t>(n, keep_bytes - lay.data_base);
    ofs.write(data.data(), static_cast<std::streamsize>(n));
    return lay;
}

struct Out {
    std::vector<uint16_t> packed;
    std::vector<uint8_t> heads;
    std::vector<int32_t> inverse;
};

std::vector<uint8_t> heads_of(const std::vector<int64_t>& rows) {
    std::vector<uint8_t> h(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) h[i] = head_of(rows[i]);
    return h;
}

// Checks the outputs against the expected bytes. Returns true when all agree.
bool matches_expected(const std::vector<int64_t>& rows, const Out& o) {
    if (o.inverse.size() != rows.size()) return false;
    const size_t U = o.heads.size();
    if (o.packed.size() != U * kWords) return false;
    for (size_t i = 0; i < rows.size(); ++i) {
        const int32_t u = o.inverse[i];
        if (u < 0 || static_cast<size_t>(u) >= U) return false;
        if (o.heads[u] != head_of(rows[i])) return false;
        for (int w = 0; w < kWords; ++w) {
            if (o.packed[static_cast<size_t>(u) * kWords + w] != row_word(rows[i], w)) return false;
        }
    }
    return true;
}

size_t count_unique(const std::vector<int64_t>& rows) {
    std::vector<int64_t> s = rows;
    std::sort(s.begin(), s.end());
    return static_cast<size_t>(std::unique(s.begin(), s.end()) - s.begin());
}

bool old_gather(PleNvmeReader& r, const std::vector<int64_t>& rows, Out& o, std::string* err = nullptr) {
    return r.gather_unique_rows(rows, heads_of(rows), o.packed, o.heads, o.inverse, 64, err);
}

bool split_gather(PleNvmeReader& r, const std::vector<int64_t>& rows, Out& o, std::string* err = nullptr) {
    const int t = r.begin_gather(rows, heads_of(rows), err);
    if (t < 0) return false;
    return r.finish_gather(t, o.packed, o.heads, o.inverse, err);
}

// The split gather and gather_unique_rows (of the reference reader) give the same outputs, and both the expected
// bytes. gather_unique_rows does not remove duplicates for a batch of exactly 16 rows (decode fast path), so the
// outputs are compared only for other sizes.
void check_split_vs_ref(PleNvmeReader& dut, PleNvmeReader& ref, const std::vector<int64_t>& rows) {
    Out a, b;
    std::string e1, e2;
    CHECK(split_gather(dut, rows, a, &e1));
    CHECK(old_gather(ref, rows, b, &e2));
    CHECK(matches_expected(rows, a));
    CHECK(matches_expected(rows, b));
    CHECK(a.heads.size() == count_unique(rows));
    if (rows.size() != PleNvmeReader::kNumHeads) {
        CHECK(a.packed == b.packed);
        CHECK(a.heads == b.heads);
        CHECK(a.inverse == b.inverse);
    }
}

std::vector<int64_t> stride_rows(int64_t first, int64_t step, int64_t count) {
    std::vector<int64_t> v;
    for (int64_t i = 0; i < count; ++i) v.push_back((first + i * step) % kTotalRows);
    return v;
}

// Row ids whose 130 bytes cross a 4096-byte sector boundary of the file.
std::vector<int64_t> crossing_rows(const Layout& lay, int max_count) {
    std::vector<int64_t> v;
    for (int64_t g = 0; g < kTotalRows && static_cast<int>(v.size()) < max_count; ++g) {
        const uint64_t off = lay.data_base + lay.shard0_off + static_cast<uint64_t>(g) * kRowBytes;
        if (off / 4096 != (off + kRowBytes - 1) / 4096) v.push_back(g);
    }
    return v;
}

}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() /
        ("qwen4_ple_reader_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const fs::path main_path = dir / "ngram_embedding.safetensors";
    const fs::path cut_path = dir / "cut.safetensors";
    const Layout lay = write_file(main_path, 0, false);
    const uint64_t shard_bytes = static_cast<uint64_t>(kShardRows) * kRowBytes;
    // The cut file holds shards 0..2 and the first 100 rows of shard 3, and declares the bad shard 4.
    const Layout cut_lay = write_file(cut_path, 0, true);
    const uint64_t cut_size = cut_lay.data_base + cut_lay.shard0_off + 3 * shard_bytes + 100 * kRowBytes;
    (void)write_file(cut_path, cut_size, true);
    const std::string mp = main_path.string();

    {
        // A reader that is not open: all calls fail cleanly.
        PleNvmeReader r;
        Out o;
        std::string err;
        CHECK(!r.is_open());
        CHECK(!old_gather(r, {1, 2}, o, &err) && err == "PleNvmeReader is not open");
        err.clear();
        CHECK(r.begin_gather({1, 2}, {1, 2}, &err) == -1 && err == "PleNvmeReader is not open");
        err.clear();
        CHECK(!r.finish_gather(0, o.packed, o.heads, o.inverse, &err) && !err.empty());
        r.cancel_gather(0);
        CHECK(r.stats().total_batches == 0);
        CHECK(!r.open((dir / "missing.safetensors").string(), 1, &err) && !err.empty());
    }

    // dut: hot cache of 16 MiB (65,536 slots: no two rows of the file share a slot). ref: no hot cache.
    set_env("QWEN4_PLE_RAM_MIB", "16");
    PleNvmeReader dut;
    std::string err;
    CHECK(dut.open(mp, 1, &err));
    set_env("QWEN4_PLE_RAM_MIB", "0");
    PleNvmeReader ref;
    CHECK(ref.open(mp, 1, &err));
    CHECK(dut.is_open() && ref.is_open());
    CHECK(dut.total_rows() == kTotalRows && dut.shard_rows() == kShardRows);
    CHECK(dut.head_bias_f16().size() == 16 * 128 && dut.head_bias_f16()[5] == 0x3C05);
    CHECK(dut.head_offsets().size() == 16 && dut.head_offsets()[3] == 3 * 512);
    CHECK(dut.layer_multipliers().size() == 3 && dut.layer_multipliers()[2] == 7);
    CHECK(dut.ram_cache_bytes() > 0);
    CHECK(ref.ram_cache_bytes() == 0);

    {
        // Cold cache: first rows, last rows, rows across a sector boundary, duplicates in one batch.
        std::vector<int64_t> rows = {0, 1, 2, kTotalRows - 1, kTotalRows - 2, kShardRows - 1, kShardRows, 0, 1,
                                     kTotalRows - 1};
        for (int64_t g : crossing_rows(lay, 8)) { rows.push_back(g); rows.push_back(g); }
        dut.reset_stats();
        check_split_vs_ref(dut, ref, rows);
        const size_t U = count_unique(rows);
        auto st = dut.stats();
        CHECK(st.total_batches == 1 && st.total_unique_rows == U && st.total_nvme_reads == U);
        CHECK(st.total_cache_hits == 0 && st.total_io_ms >= 0.0);

        // Warm cache: all hits, no read (begin_gather completes at once).
        check_split_vs_ref(dut, ref, rows);
        st = dut.stats();
        CHECK(st.total_batches == 2 && st.total_unique_rows == 2 * U && st.total_nvme_reads == U);
        CHECK(st.total_cache_hits == U);

        // The split gather filled the cache that gather_unique_rows uses.
        Out o;
        CHECK(old_gather(dut, rows, o) && matches_expected(rows, o));
        st = dut.stats();
        CHECK(st.total_batches == 3 && st.total_nvme_reads == U && st.total_cache_hits == 2 * U);

        // gather_unique_rows fills the cache that the split gather uses.
        const std::vector<int64_t> rows2 = stride_rows(5000, 3, 40);
        CHECK(old_gather(dut, rows2, o) && matches_expected(rows2, o));
        dut.reset_stats();
        check_split_vs_ref(dut, ref, rows2);
        st = dut.stats();
        CHECK(st.total_batches == 1 && st.total_nvme_reads == 0 && st.total_cache_hits == rows2.size());

        // Mixed: half of the rows are in the cache.
        std::vector<int64_t> mixed = rows2;
        for (int64_t g : stride_rows(6001, 5, 40)) mixed.push_back(g);
        dut.reset_stats();
        check_split_vs_ref(dut, ref, mixed);
        st = dut.stats();
        CHECK(st.total_cache_hits == 40 && st.total_nvme_reads == 40 && st.total_unique_rows == 80);

        // A batch of exactly 16 rows with duplicates.
        std::vector<int64_t> r16 = stride_rows(777, 11, 8);
        for (int i = 0; i < 8; ++i) r16.push_back(r16[i]);
        check_split_vs_ref(dut, ref, r16);

        // reset_stats clears all counters.
        dut.reset_stats();
        st = dut.stats();
        CHECK(st.total_batches == 0 && st.total_unique_rows == 0 && st.total_nvme_reads == 0);
        CHECK(st.total_cache_hits == 0 && st.total_io_ms == 0.0);
    }

    {
        // More reads than the 64 read slots of one gather: one row in each of about 2,000 sectors, so that the
        // gather issues new reads when earlier reads complete.
        dut.clear_ram_cache();
        const std::vector<int64_t> many = stride_rows(3, 33, 2000);
        dut.reset_stats();
        check_split_vs_ref(dut, ref, many);
        CHECK(dut.stats().total_nvme_reads == count_unique(many));
        // All rows of the file in one batch (contiguous rows: sector reads of 1 and 2 sectors, merged rows).
        dut.clear_ram_cache();
        check_split_vs_ref(dut, ref, stride_rows(0, 1, kTotalRows));
        check_split_vs_ref(dut, ref, stride_rows(0, 1, kTotalRows));   // warm
    }

    {
        // Several open gathers at the same time, finished in another order than started.
        dut.clear_ram_cache();
        std::vector<std::vector<int64_t>> batches;
        for (int b = 0; b < 6; ++b) batches.push_back(stride_rows(100 + b * 977, 7 + b, 300));
        batches.push_back({});   // empty batch
        std::vector<int> tickets;
        for (const auto& rows : batches) {
            const int t = dut.begin_gather(rows, heads_of(rows), &err);
            CHECK(t >= 0);
            for (int t2 : tickets) CHECK(t2 != t);
            tickets.push_back(t);
        }
        for (size_t k = batches.size(); k-- > 0;) {
            Out o;
            CHECK(dut.finish_gather(tickets[k], o.packed, o.heads, o.inverse, &err));
            CHECK(matches_expected(batches[k], o));
        }
        // Empty batch on gather_unique_rows too.
        Out o;
        CHECK(old_gather(dut, {}, o) && o.packed.empty() && o.heads.empty() && o.inverse.empty());
    }

    {
        // kNumAsyncGathers open tickets; one more begin_gather fails.
        dut.clear_ram_cache();
        constexpr int N = PleNvmeReader::kNumAsyncGathers;
        std::vector<std::vector<int64_t>> batches;
        std::vector<int> tickets;
        for (int b = 0; b < N; ++b) {
            batches.push_back(stride_rows(b * 311, 13, 50));
            tickets.push_back(dut.begin_gather(batches.back(), heads_of(batches.back()), &err));
            CHECK(tickets.back() == b);
        }
        err.clear();
        CHECK(dut.begin_gather({1}, {1}, &err) == -1 && err == "PleNvmeReader: no free async gather");
        // Cancel two gathers (one cold with reads in flight or done); their tickets are free again.
        dut.cancel_gather(tickets[3]);
        dut.cancel_gather(tickets[9]);
        Out o;
        err.clear();
        CHECK(!dut.finish_gather(tickets[3], o.packed, o.heads, o.inverse, &err) && !err.empty());
        const std::vector<int64_t> again = stride_rows(4242, 3, 30);
        const int t = dut.begin_gather(again, heads_of(again), &err);
        CHECK(t == 3);
        CHECK(dut.finish_gather(t, o.packed, o.heads, o.inverse, &err) && matches_expected(again, o));
        for (int b = 0; b < N; ++b) {
            if (b == 3 || b == 9) continue;
            CHECK(dut.finish_gather(tickets[b], o.packed, o.heads, o.inverse, &err));
            CHECK(matches_expected(batches[b], o));
        }
        // Bad tickets.
        err.clear();
        CHECK(!dut.finish_gather(-1, o.packed, o.heads, o.inverse, &err) && !err.empty());
        CHECK(!dut.finish_gather(N, o.packed, o.heads, o.inverse, nullptr));
        CHECK(!dut.finish_gather(0, o.packed, o.heads, o.inverse, nullptr));   // already finished
        dut.cancel_gather(-1);
        dut.cancel_gather(N);
        dut.cancel_gather(0);
        // Cancel of a gather that completed at once (all cache hits).
        const int tw = dut.begin_gather(again, heads_of(again), &err);
        CHECK(tw >= 0);
        dut.cancel_gather(tw);
        CHECK(!dut.finish_gather(tw, o.packed, o.heads, o.inverse, nullptr));
    }

    {
        // No hot cache: every gather reads; no cache hits.
        ref.reset_stats();
        const std::vector<int64_t> rows = stride_rows(17, 19, 120);
        Out o;
        CHECK(split_gather(ref, rows, o) && matches_expected(rows, o));
        CHECK(split_gather(ref, rows, o) && matches_expected(rows, o));
        const auto st = ref.stats();
        CHECK(st.total_batches == 2 && st.total_cache_hits == 0 && st.total_nvme_reads == 2 * rows.size());
    }

    {
        // A split gather on one thread and gather_unique_rows on another thread, on the same reader.
        dut.clear_ram_cache();
        dut.reset_stats();
        constexpr int kIters = 200;
        std::thread th([&]() {
            for (int i = 0; i < kIters; ++i) {
                const std::vector<int64_t> rows = stride_rows(i * 37, 29, 64);
                Out o;
                std::string e;
                CHECK(old_gather(dut, rows, o, &e) && matches_expected(rows, o));
            }
        });
        for (int i = 0; i < kIters; ++i) {
            const std::vector<int64_t> rows = stride_rows(i * 41 + 7, 31, 64);
            Out o;
            std::string e;
            CHECK(split_gather(dut, rows, o, &e) && matches_expected(rows, o));
        }
        th.join();
        const auto st = dut.stats();
        CHECK(st.total_batches == 2 * kIters);
        CHECK(st.total_unique_rows == 2ULL * kIters * 64);
        CHECK(st.total_nvme_reads + st.total_cache_hits == st.total_unique_rows);
    }

    {
        // close() with open gathers (reads in flight, reads done, cache hits only), then open again.
        set_env("QWEN4_PLE_RAM_MIB", "16");
        PleNvmeReader r;
        CHECK(r.open(mp, 1, &err));
        const std::vector<int64_t> warm = stride_rows(9, 1, 20);
        Out o;
        CHECK(split_gather(r, warm, o));
        const std::vector<int64_t> big = stride_rows(1, 37, 3000);
        const int t1 = r.begin_gather(big, heads_of(big), &err);
        const int t2 = r.begin_gather(warm, heads_of(warm), &err);
        const int t3 = r.begin_gather(big, heads_of(big), &err);
        CHECK(t1 >= 0 && t2 >= 0 && t3 >= 0);
        r.close();
        CHECK(!r.is_open());
        CHECK(r.ram_cache_bytes() == 0);
        err.clear();
        CHECK(!r.finish_gather(t1, o.packed, o.heads, o.inverse, &err) && !err.empty());
        r.cancel_gather(t3);
        CHECK(r.begin_gather(warm, heads_of(warm), &err) == -1);
        CHECK(r.open(mp, 1, &err));
        CHECK(split_gather(r, big, o) && matches_expected(big, o));
        // The destructor closes a reader with an open gather.
        CHECK(r.begin_gather(big, heads_of(big), &err) >= 0);
    }

    {
        // Read errors. Shard 4 of the cut file has negative read offsets: every platform refuses such a read.
        set_env("QWEN4_PLE_RAM_MIB", "16");
        PleNvmeReader r;
        CHECK(r.open(cut_path.string(), 1, &err));
        CHECK(r.total_rows() == (kShards + 1) * kShardRows);
        const int64_t bad = kShards * kShardRows + 5;
        Out o;
        err.clear();
        CHECK(!old_gather(r, {bad}, o, &err) && !err.empty());
        std::printf("gather_unique_rows, negative offset: %s\n", err.c_str());
        err.clear();
        CHECK(r.begin_gather({bad}, {0}, &err) == -1 && !err.empty());
        std::printf("begin_gather, negative offset: %s\n", err.c_str());
        // The ticket of the failed gather is free again; good rows of the cut file still read correctly.
        const std::vector<int64_t> good = {0, 3 * kShardRows + 10, 3 * kShardRows + 20};
        const int t = r.begin_gather(good, heads_of(good), &err);
        CHECK(t == 0);
        CHECK(r.finish_gather(t, o.packed, o.heads, o.inverse, &err) && matches_expected(good, o));
        // Many good reads before one bad read (the bad read is the last one in file order): the error can come in
        // begin_gather or in finish_gather. Only one bad read, so that no read is in flight after the error.
        int fails_in_finish = 0;
        for (int k = 0; k < 4; ++k) {
            r.clear_ram_cache();
            std::vector<int64_t> rows = stride_rows(k, 31, 3 * kShardRows / 31);
            rows.push_back(bad + k);
            err.clear();
            const int tk = r.begin_gather(rows, heads_of(rows), &err);
            if (tk < 0) {
                CHECK(!err.empty());
                continue;
            }
            CHECK(!r.finish_gather(tk, o.packed, o.heads, o.inverse, &err) && !err.empty());
            ++fails_in_finish;
            CHECK(!r.finish_gather(tk, o.packed, o.heads, o.inverse, nullptr));   // the ticket is closed
        }
        std::printf("read errors seen in finish_gather: %d of 4\n", fails_in_finish);
        const auto st = r.stats();
        CHECK(st.total_batches == 1 && st.total_unique_rows == good.size());

        // Rows past the end of the cut file. POSIX pread() gives a short read, which is an error. On Windows an
        // unbuffered overlapped read past the end is not refused at once; the reader does not check the status of
        // the completion, so it does not report the error (no check of the data here: it is not defined).
        const int64_t past = 3 * kShardRows + 2000;
        err.clear();
        const bool ok_old = old_gather(r, {past}, o, &err);
        err.clear();
        const int tp = r.begin_gather({past}, {0}, &err);
        const bool ok_split = tp >= 0 && r.finish_gather(tp, o.packed, o.heads, o.inverse, &err);
        std::printf("read past the end reported as error: gather_unique_rows %s, split gather %s\n",
                    ok_old ? "no" : "yes", ok_split ? "no" : "yes");
#ifndef _WIN32
        CHECK(!ok_old && !ok_split);
#endif
    }

    {
        // The file cannot change under an open reader on Windows (no shared write or delete). On POSIX a deleted
        // file stays readable through the open descriptor. Either way the rows stay correct.
        const std::vector<int64_t> rows = stride_rows(123, 45, 100);
        ref.clear_ram_cache();
        std::error_code ec;
        const bool removed = fs::remove(main_path, ec);
#ifdef _WIN32
        CHECK(!removed);
#else
        CHECK(removed);
#endif
        Out o;
        CHECK(split_gather(ref, rows, o) && matches_expected(rows, o));
        CHECK(old_gather(ref, rows, o) && matches_expected(rows, o));
    }

    dut.close();
    ref.close();
    std::error_code ec;
    fs::remove_all(dir, ec);
    if (g_fail.load() == 0) std::printf("ALL OK\n");
    return g_fail.load() == 0 ? 0 : 1;
}
