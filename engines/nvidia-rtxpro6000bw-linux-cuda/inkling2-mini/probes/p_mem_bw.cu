// p_mem_bw.cu - device-memory bandwidth.
//   read_w{4,8,16,32}_b<blocks>_t<threads> : read-only stream, W bytes per thread per iteration
//   write_w16 / copy_w16                     : stream write, stream copy
//   l2_<MiB>mib                              : the same buffer read again and again, size sweep
//   gather_*                                 : scattered expert-like reads (16-byte code pieces
//                                              + 2-byte scale pieces from a second array)
// Byte counts (README "mem_bw"):
//   read   : bytes = n_elems * W                      n_elems = floor(buffer_bytes / W)
//   write  : bytes = n16 * 16                         n16 = floor(buffer_bytes / 16)
//   copy   : payload bytes = n16 * 16 ; bus bytes = 2 * payload (one read + one write)
//   l2     : bytes = passes * n16 * 16
//   gather : bytes = n_streams * (row_code_bytes + with_scales * row_code_bytes / 8)
//            n_streams = experts_per_launch * rows ; row_code_bytes = K / 2
//   GB/s = bytes / seconds / 1e9   (GB = 1e9 bytes)
#define PROBE_NAME "mem_bw"
#include "probe_common.h"

template <int W>
__device__ __forceinline__ unsigned ld_w(const unsigned char* p) {
    if (W == 4) return __ldg(reinterpret_cast<const unsigned*>(p));
    if (W == 8) {
        const unsigned long long v = __ldg(reinterpret_cast<const unsigned long long*>(p));
        return static_cast<unsigned>(v) ^ static_cast<unsigned>(v >> 32);
    }
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
    unsigned r = v.x ^ v.y ^ v.z ^ v.w;
    if (W == 32) {  // no 32-byte load instruction exists: two 16-byte loads side by side
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(p + 16));
        r ^= u.x ^ u.y ^ u.z ^ u.w;
    }
    return r;
}

// Element i (W bytes) is read by thread (i mod total_threads): a warp reads 32 * W bytes in a row.
template <int W>
__global__ void read_kernel(const unsigned char* __restrict__ buf, unsigned* __restrict__ sink,
                            size_t n, int passes) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned acc = 0;
    for (int p = 0; p < passes; ++p) {
        for (size_t i = gid; i < n; i += stride) acc += ld_w<W>(buf + i * W) + static_cast<unsigned>(p);
    }
    if (threadIdx.x == 0) sink[blockIdx.x] = acc;
}

__global__ void write_kernel(uint4* __restrict__ dst, size_t n, unsigned seed) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < n; i += stride) {
        dst[i] = make_uint4(seed, static_cast<unsigned>(i), static_cast<unsigned>(gid), ~seed);
    }
}

__global__ void copy_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, size_t n) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < n; i += stride) dst[i] = __ldg(src + i);
}

// Scattered reads. A "stream" is one row of one selected expert. The 32 lanes of a warp form
// (32 >> lpp_shift) groups; each group reads a different stream, so one load instruction of the
// warp touches that many separate pieces. Each lane loads 16 bytes of codes (32 packed 4-bit
// values) and, when with_scales != 0, the 2 scale bytes of these 32 values (1 byte per 16 values).
__global__ void gather_kernel(const unsigned char* __restrict__ codes,
                              const unsigned char* __restrict__ scales,
                              const unsigned* __restrict__ sel, unsigned* __restrict__ sink,
                              size_t n_streams, int rows, int row_code_bytes, int lpp_shift,
                              int with_scales) {
    const unsigned lane = threadIdx.x & 31u;
    const int lpp = 1 << lpp_shift;
    const unsigned groups = 32u >> lpp_shift;
    const unsigned g = lane >> lpp_shift;
    const int l = static_cast<int>(lane & static_cast<unsigned>(lpp - 1));
    const size_t warp_gid = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const size_t total_warps = static_cast<size_t>(gridDim.x) * (blockDim.x >> 5);
    const int pieces = row_code_bytes >> 4;
    const size_t expert_code_bytes = static_cast<size_t>(rows) * row_code_bytes;
    unsigned acc = 0;
    for (size_t s = warp_gid * groups + g; s < n_streams; s += total_warps * groups) {
        const size_t e = s / static_cast<size_t>(rows);
        const size_t r = s - e * static_cast<size_t>(rows);
        const size_t ex = __ldg(sel + e);
        const unsigned char* cp = codes + ex * expert_code_bytes + r * row_code_bytes;
        const unsigned char* sp = scales + ex * (expert_code_bytes >> 3) + r * (row_code_bytes >> 3);
        for (int j = l; j < pieces; j += lpp) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(cp + static_cast<size_t>(j) * 16));
            acc += v.x ^ v.y ^ v.z ^ v.w;
            if (with_scales) {
                acc += __ldg(reinterpret_cast<const unsigned short*>(sp + static_cast<size_t>(j) * 2));
            }
        }
    }
    if (threadIdx.x == 0) sink[blockIdx.x] = acc;
}

template <int W>
static void run_read(Ctx& c, const unsigned char* d_buf, unsigned* d_sink, size_t bytes, int blocks,
                     int threads, int reps) {
    const size_t n = bytes / W;
    Meas m = measure(c, reps, [&] { read_kernel<W><<<blocks, threads, 0, c.stream>>>(d_buf, d_sink, n, 1); });
    char name[96];
    std::snprintf(name, sizeof name, "read_w%d_b%d_t%d", W, blocks, threads);
    J j(name);
    j.i("width_bytes", W).i("bytes_per_rep", static_cast<long long>(n * W))
        .i("buffer_bytes", static_cast<long long>(bytes)).i("blocks_per_sm", blocks / c.sms);
    add_grid(j, blocks, threads);
    j.stat(rate_stat(m, static_cast<double>(n) * W, 1e-9), "GB/s");
    add_meas(j, m);
    j.emit();
}

int main() {
    Ctx c = ctx_init();
    const int reps = static_cast<int>(env_i("PROBE_REPS", 20));
    const size_t GiB = 1ULL << 30, MiB = 1ULL << 20;
    const size_t bytes = static_cast<size_t>(env_d("PROBE_BUF_GIB", 4.0) * GiB) & ~static_cast<size_t>(4095);
    const int max_blocks = c.sms * 32;
    unsigned char* d_buf = nullptr;
    unsigned char* d_dst = nullptr;
    unsigned* d_sink = nullptr;
    dmalloc(&d_buf, bytes);
    dmalloc(&d_dst, bytes);
    dmalloc(&d_sink, sizeof(unsigned) * max_blocks);
    CK(cudaMemset(d_buf, 0x5A, bytes));
    CK(cudaMemset(d_dst, 0x00, bytes));

    // (1) read-only: 4 load widths x 3 block counts x 3 block sizes
    const int bps_list[] = {2, 8, 32};
    const int thr_list[] = {64, 256, 1024};
    for (int bps : bps_list) {
        for (int thr : thr_list) {
            const int blocks = c.sms * bps;
            run_read<4>(c, d_buf, d_sink, bytes, blocks, thr, reps);
            run_read<8>(c, d_buf, d_sink, bytes, blocks, thr, reps);
            run_read<16>(c, d_buf, d_sink, bytes, blocks, thr, reps);
            run_read<32>(c, d_buf, d_sink, bytes, blocks, thr, reps);
        }
    }

    // (2) write and copy, 16 bytes per thread per iteration
    {
        const int blocks = c.sms * 8, threads = 256;
        const size_t n16 = bytes / 16;
        Meas mw = measure(c, reps, [&] {
            write_kernel<<<blocks, threads, 0, c.stream>>>(reinterpret_cast<uint4*>(d_dst), n16, 0x9E3779B9u);
        });
        J jw("write_w16");
        jw.i("bytes_per_rep", static_cast<long long>(n16 * 16));
        add_grid(jw, blocks, threads);
        jw.stat(rate_stat(mw, static_cast<double>(n16) * 16, 1e-9), "GB/s");
        add_meas(jw, mw);
        jw.emit();

        Meas mc = measure(c, reps, [&] {
            copy_kernel<<<blocks, threads, 0, c.stream>>>(reinterpret_cast<uint4*>(d_dst),
                                                          reinterpret_cast<const uint4*>(d_buf), n16);
        });
        const Stat pay = rate_stat(mc, static_cast<double>(n16) * 16, 1e-9);
        J jc("copy_w16");
        jc.i("payload_bytes_per_rep", static_cast<long long>(n16 * 16))
            .i("bus_bytes_per_rep", static_cast<long long>(n16 * 32));
        add_grid(jc, blocks, threads);
        jc.stat(pay, "GB/s payload").n("bus_gbps_median", 2.0 * pay.med);
        add_meas(jc, mc);
        jc.emit();
    }

    // (3) L2 size sweep: one launch reads the same buffer "passes" times.
    {
        const double target = env_d("PROBE_L2_TARGET_GIB", 8.0) * GiB;  // bytes of one launch
        std::vector<double> sizes_mib, rates;
        for (size_t mib = 1; mib <= 1024; mib *= 2) {
            const size_t sz = mib * MiB;
            if (sz > bytes) break;
            const size_t n16 = sz / 16;
            const int threads = 256;
            const int blocks = static_cast<int>(std::min<size_t>(c.sms * 8, n16 / threads));
            const int passes = static_cast<int>(std::max(4.0, target / static_cast<double>(sz)));
            Meas m = measure(c, 5, [&] {
                read_kernel<16><<<blocks, threads, 0, c.stream>>>(d_buf, d_sink, n16, passes);
            });
            const Stat r = rate_stat(m, static_cast<double>(passes) * n16 * 16, 1e-9);
            char name[64];
            std::snprintf(name, sizeof name, "l2_%zumib", mib);
            J j(name);
            j.i("buffer_bytes", static_cast<long long>(sz)).i("passes", passes)
                .i("bytes_per_rep", static_cast<long long>(passes) * static_cast<long long>(n16 * 16));
            add_grid(j, blocks, threads);
            j.stat(r, "GB/s");
            add_meas(j, m);
            j.emit();
            sizes_mib.push_back(static_cast<double>(mib));
            rates.push_back(r.med);
        }
        // knee: the largest size whose rate is at least 80 % of the best small-buffer rate
        double best = 0, knee = 0;
        for (double r : rates) best = std::max(best, r);
        for (size_t i = 0; i < rates.size(); ++i) {
            if (rates[i] >= 0.8 * best) knee = sizes_mib[i];
        }
        J("l2_summary").raw("sizes_mib", arr_json(sizes_mib)).raw("gbps_median", arr_json(rates))
            .n("l2_rate_gbps_best", best).n("largest_size_mib_at_80pct_of_best", knee)
            .i("l2_cache_bytes_from_device_properties", c.prop.l2CacheSize).t("unit", "GB/s").emit();
    }
    CK(cudaFree(d_dst));
    CK(cudaFree(d_buf));

    // (4) scattered expert-like reads
    {
        const int rows = static_cast<int>(env_i("PROBE_GATHER_ROWS", 2304));
        const int K = static_cast<int>(env_i("PROBE_GATHER_K", 2048));  // must be a multiple of 1024
        const int row_code_bytes = K / 2;
        const size_t expert_code_bytes = static_cast<size_t>(rows) * row_code_bytes;
        const size_t code_bytes = static_cast<size_t>(env_d("PROBE_GATHER_GIB", 8.0) * GiB);
        const size_t n_experts = code_bytes / expert_code_bytes;
        const size_t per_launch = std::min<size_t>(static_cast<size_t>(env_i("PROBE_GATHER_EXPERTS", 512)), n_experts);
        unsigned char* d_codes = nullptr;
        unsigned char* d_scales = nullptr;
        unsigned* d_sel = nullptr;
        dmalloc(&d_codes, n_experts * expert_code_bytes);
        dmalloc(&d_scales, n_experts * (expert_code_bytes >> 3));
        dmalloc(&d_sel, per_launch * sizeof(unsigned));
        CK(cudaMemset(d_codes, 0x2A, n_experts * expert_code_bytes));
        CK(cudaMemset(d_scales, 0x38, n_experts * (expert_code_bytes >> 3)));
        // a fixed pseudo-random choice of experts without repeat (Fisher-Yates, LCG)
        std::vector<unsigned> perm(n_experts);
        for (size_t i = 0; i < n_experts; ++i) perm[i] = static_cast<unsigned>(i);
        unsigned long long x = 0x243F6A8885A308D3ULL;
        for (size_t i = n_experts; i > 1; --i) {
            x = x * 6364136223846793005ULL + 1442695040888963407ULL;
            std::swap(perm[i - 1], perm[static_cast<size_t>((x >> 33) % i)]);
        }
        CK(cudaMemcpy(d_sel, perm.data(), per_launch * sizeof(unsigned), cudaMemcpyHostToDevice));
        const size_t n_streams = per_launch * static_cast<size_t>(rows);
        const int blocks = c.sms * 8, threads = 128;
        struct Cfg { int lpp_shift; int with_scales; const char* name; };
        const Cfg cfgs[] = {{5, 1, "gather_1piece"},  {3, 1, "gather_4pieces"}, {2, 1, "gather_8pieces"},
                            {5, 0, "gather_codes_only_1piece"}, {2, 0, "gather_codes_only_8pieces"}};
        for (const Cfg& g : cfgs) {
            Meas m = measure(c, reps, [&] {
                gather_kernel<<<blocks, threads, 0, c.stream>>>(d_codes, d_scales, d_sel, d_sink, n_streams, rows,
                                                                row_code_bytes, g.lpp_shift, g.with_scales);
            });
            const double b = static_cast<double>(n_streams) *
                             (row_code_bytes + (g.with_scales ? row_code_bytes / 8 : 0));
            J j(g.name);
            j.i("pieces_per_warp_load", 32 >> g.lpp_shift).i("with_scales", g.with_scales)
                .i("rows", rows).i("k", K).i("row_code_bytes", row_code_bytes)
                .i("experts_in_buffer", static_cast<long long>(n_experts))
                .i("experts_per_launch", static_cast<long long>(per_launch))
                .n("bytes_per_rep", b);
            add_grid(j, blocks, threads);
            j.stat(rate_stat(m, b, 1e-9), "GB/s");
            add_meas(j, m);
            j.emit();
        }
        CK(cudaFree(d_sel));
        CK(cudaFree(d_scales));
        CK(cudaFree(d_codes));
    }
    CK(cudaFree(d_sink));
    return 0;
}
