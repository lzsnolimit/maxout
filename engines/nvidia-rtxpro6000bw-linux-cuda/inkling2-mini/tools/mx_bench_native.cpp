// mx_bench_native: the native path of the expert GEMMs (node X1) against the BF16 kernels of the product path,
// isolated, on synthetic inputs (no checkpoint). One JSON object for each line.
//
// Usage: mx_bench_native [--probe] [--check] [--cases dec16,spec16,chunk2048] [--variants 0,1,..|all] [--rounds N]
//                        [--cold] [--mx] [--dump-quant DIR]
//   --dump-quant DIR  writes the input and the output of the quantisation kernels for 256 rows of 2,304 and of
//              1,152 values as raw files (x_K.bin BF16 rows, q_K.bin, qs_K.bin, amax_K.bin, mx_K.bin = MXFP8 as
//              BF16), so that another implementation of the rule can be compared bit by bit (tools/card_native.sh,
//              step parity).
//   --probe    the instruction alone: its operand map against the host model (random registers), and which lane
//              and byte of the scale registers each row, column and block of 16 values uses.
//   --check    small shapes: the quantisation kernels against the host functions (bit compare) and the GEMM
//              kernel against a host sum of the quantised operands.
//   --cases    layer applications to time. dec16: 16 token rows, 55 experts with rows (plain round of 16 streams);
//              spec16: 128 rows, 95 experts (verify round of 16 streams); chunkN: N token rows with the synthetic
//              routing of mx_bench_kernels (prefill chunk). The routing, the weights with the scale code
//              frequencies of the checkpoint (--nv-codes real) and the cold read before each timed round (--cold)
//              are those of tools/mx_bench_kernels (copied here: that file belongs to another node).
//   --variants variants of kNvn (src/engine/native_path.hpp) to time; default: the rule and all.
//   --mx       also time the MXFP8 activation quantisation (the GEMM of these layers is the BF16 kernel).
// Each timing: least and median of --rounds rounds (default 20), one launch set for each round, a
// synchronisation before and after. The BF16 kernels run before and after the native variants (same batch).
// The native output differs from the BF16 output by design; the tool prints the distance, it does not judge it.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"
#include "engine/fast_plan.hpp"
#include "kernels/ref_kernels.cuh"
#include "engine/fast_path.cuh"
#include "engine/native_path.cuh"

namespace {

using Clock = std::chrono::steady_clock;
using mx::Model;

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    Dev() = default;
    explicit Dev(size_t count) { alloc(count); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() {
        if (p) cudaFree(p);
    }
    void alloc(size_t count) {
        if (p) cudaFree(p);
        p = nullptr;
        n = count;
        void* v = nullptr;
        cu(cudaMalloc(&v, std::max<size_t>(count, 1) * sizeof(T)), "cudaMalloc");
        p = static_cast<T*>(v);
    }
    void upload(const std::vector<T>& h) {
        if (h.size() != n) throw std::runtime_error("upload: size");
        cu(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    std::vector<T> download(size_t count = 0) const {
        std::vector<T> h(count ? count : n);
        cu(cudaMemcpy(h.data(), p, h.size() * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return h;
    }
    void fill(int byte) { cu(cudaMemset(p, byte, n * sizeof(T)), "cudaMemset"); }
};

uint64_t g_seed = 0x9E3779B97F4A7C15ull;
inline uint64_t rnd64() {
    g_seed ^= g_seed << 13;
    g_seed ^= g_seed >> 7;
    g_seed ^= g_seed << 17;
    return g_seed;
}
// Rows with a bell shape and a different size for each row and block (closer to real activations than the
// uniform values: the quantisation error depends on the shape).
std::vector<uint16_t> bell_bf16(size_t rows, size_t k) {
    std::vector<uint16_t> v(rows * k);
    for (size_t r = 0; r < rows; ++r) {
        const float rg = 0.05f + static_cast<float>(rnd64() % 1000) / 250.0f;
        for (size_t i = 0; i < k; ++i) {
            float s = 0.0f;
            for (int j = 0; j < 6; ++j) s += static_cast<float>(rnd64() & 0xffffu) / 65536.0f - 0.5f;
            const float bg = (i / 16) % 7 == 0 ? 4.0f : 1.0f;
            v[r * k + i] = mx::f32_to_bf16(s * rg * bg);
        }
    }
    return v;
}
std::vector<uint8_t> random_bytes(size_t n) {
    std::vector<uint8_t> v(n);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint64_t r = rnd64();
        std::memcpy(&v[i], &r, 8);
    }
    for (; i < n; ++i) v[i] = static_cast<uint8_t>(rnd64());
    return v;
}

// Routing generators of tools/mx_bench_kernels.cpp (same statements).
std::vector<int32_t> synthetic_ids(int tokens, int topk, int experts) {
    std::vector<int32_t> ids(static_cast<size_t>(tokens) * topk);
    std::vector<char> used(static_cast<size_t>(experts));
    for (int t = 0; t < tokens; ++t) {
        std::fill(used.begin(), used.end(), 0);
        for (int k = 0; k < topk; ++k) {
            int e;
            do {
                const double u = static_cast<double>(rnd64() >> 11) / 9007199254740992.0;
                e = static_cast<int>(u * u * experts);
                if (e >= experts) e = experts - 1;
            } while (used[static_cast<size_t>(e)]);
            used[static_cast<size_t>(e)] = 1;
            ids[static_cast<size_t>(t) * topk + k] = e;
        }
    }
    return ids;
}
std::vector<int32_t> routed_ids(int tokens, int topk, int experts, int distinct) {
    if (distinct < topk || distinct > experts || distinct > tokens * topk) throw std::runtime_error("routed_ids: distinct");
    std::vector<int32_t> pool(static_cast<size_t>(experts));
    for (int e = 0; e < experts; ++e) pool[static_cast<size_t>(e)] = e;
    for (int i = experts - 1; i > 0; --i) std::swap(pool[static_cast<size_t>(i)], pool[rnd64() % static_cast<uint64_t>(i + 1)]);
    pool.resize(static_cast<size_t>(distinct));
    std::vector<std::vector<int32_t>> tok(static_cast<size_t>(tokens));
    for (int i = 0; i < distinct; ++i) tok[static_cast<size_t>(i % tokens)].push_back(pool[static_cast<size_t>(i)]);
    std::vector<int32_t> ids;
    for (int t = 0; t < tokens; ++t) {
        std::vector<int32_t>& v = tok[static_cast<size_t>(t)];
        while (static_cast<int>(v.size()) < topk) {
            const double u = static_cast<double>(rnd64() >> 11) / 9007199254740992.0;
            const int32_t e = pool[std::min<size_t>(static_cast<size_t>(u * u * distinct), static_cast<size_t>(distinct) - 1)];
            if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e);
        }
        ids.insert(ids.end(), v.begin(), v.end());
    }
    return ids;
}

// NVFP4 expert weights of one matrix set, with the scale code statistics of the checkpoint (--nv-codes real of
// mx_bench_kernels): each expert has a bell of codes with centre 100..114 in the range 79..126.
struct ExpertWeights {
    int E = 0, N = 0, K = 0;
    Dev<uint8_t> w, sc;
    std::vector<uint8_t> hw, hs;
    std::vector<float> outer;
    void make(int experts, int n, int k) {
        E = experts;
        N = n;
        K = k;
        const size_t rows = static_cast<size_t>(E) * N;
        w.alloc(rows * (K / 2));
        sc.alloc(rows * (K / 16));
        hw = random_bytes(w.n);
        w.upload(hw);
        hs.resize(sc.n);
        const size_t per = static_cast<size_t>(N) * static_cast<size_t>(K / 16);
        for (int e = 0; e < E; ++e) {
            const double centre = 100.0 + static_cast<double>(rnd64() % 1401) / 100.0;
            double wgt[48], total = 0.0;
            for (int i = 0; i < 48; ++i) {
                const double z = (79.0 + i - centre) / 3.0;
                total += wgt[i] = std::exp(-0.5 * z * z);
            }
            uint32_t cum[48];
            double run = 0.0;
            for (int i = 0; i < 48; ++i) {
                run += wgt[i];
                cum[i] = static_cast<uint32_t>(run / total * 4294967295.0);
            }
            cum[47] = 0xffffffffu;
            uint8_t* b = hs.data() + static_cast<size_t>(e) * per;
            for (size_t i = 0; i < per; ++i) {
                const uint32_t r = static_cast<uint32_t>(rnd64() >> 32);
                b[i] = static_cast<uint8_t>(79 + (std::lower_bound(cum, cum + 48, r) - cum));
            }
        }
        sc.upload(hs);
        outer.resize(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) outer[static_cast<size_t>(e)] = 1.0e-4f * static_cast<float>(1 + (rnd64() % 1000));
    }
};

struct Options {
    std::string dump_quant;
    bool probe = false, check = false, cold = false, mx = false;
    int rounds = 20;
    std::vector<std::string> cases;
    std::vector<int> variants;
};

uint32_t* g_flush = nullptr;
uint32_t* g_flush_out = nullptr;
constexpr int64_t kFlushWords = 192ll * 1024 * 1024 / 4;
int g_rounds = 20;
double g_med_ms = 0;

// Reads one word of each 32 bytes of the flush buffer (--cold; as mx_bench_kernels).
__global__ void k_flush(const uint32_t* p, int64_t words, uint32_t* out) {
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (i < words && p[i] == 0xdeadbeefu) out[0] = 1u;
}

// Least time of g_rounds rounds in ms (median in g_med_ms); one call of run() between two synchronisations.
template <class F>
double time_ms(F&& run) {
    std::vector<double> ms;
    for (int r = 0; r < g_rounds; ++r) {
        if (g_flush) k_flush<<<static_cast<unsigned>((kFlushWords / 8 + 255) / 256), 256>>>(g_flush, kFlushWords, g_flush_out);
        cu(cudaDeviceSynchronize(), "sync");
        const auto t0 = Clock::now();
        run();
        cu(cudaDeviceSynchronize(), "sync");
        ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    g_med_ms = ms[ms.size() / 2];
    return ms.front();
}

// ---------------------------------------------------------------------------------------------------------------
// --probe
int probe() {
    const int n_rand = 4, n = n_rand + 256;
    std::vector<uint32_t> a(static_cast<size_t>(n) * 32 * 4), b(static_cast<size_t>(n) * 32 * 2), sfa(static_cast<size_t>(n) * 32),
        sfb(static_cast<size_t>(n) * 32);
    auto code = [] { return static_cast<uint32_t>(0x28 + rnd64() % 0x28); };   // E4M3 codes 2^-2 .. 2^2
    for (int i = 0; i < n_rand; ++i) {
        for (int l = 0; l < 32; ++l) {
            for (int x = 0; x < 4; ++x) a[(static_cast<size_t>(i) * 32 + l) * 4 + x] = static_cast<uint32_t>(rnd64());
            for (int x = 0; x < 2; ++x) b[(static_cast<size_t>(i) * 32 + l) * 2 + x] = static_cast<uint32_t>(rnd64());
            sfa[static_cast<size_t>(i) * 32 + l] = code() | (code() << 8) | (code() << 16) | (code() << 24);
            sfb[static_cast<size_t>(i) * 32 + l] = code() | (code() << 8) | (code() << 16) | (code() << 24);
        }
    }
    // Scale map. One operand has the value 1 in each place and the scale 1 (code 0x38) but for one byte of one
    // lane, which has the scale 2 (0x40). The other operand has the values 0.5, 1, 1.5, 2 in the blocks 0..3 of k
    // (value map of the header) and the scale 1. An output value is 80 with no effect and 80 + 16 v with the
    // doubled scale on block v.
    const uint32_t ones = 0x22222222u;
    const uint32_t blk[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
    for (int side = 0; side < 2; ++side) {
        for (int x = 0; x < 128; ++x) {
            const size_t i = static_cast<size_t>(n_rand + side * 128 + x);
            for (int l = 0; l < 32; ++l) {
                const int tid = l & 3;
                uint32_t* pa = &a[(i * 32 + l) * 4];
                uint32_t* pb = &b[(i * 32 + l) * 2];
                if (side == 0) {
                    pa[0] = pa[1] = pa[2] = pa[3] = ones;
                    pb[0] = blk[tid / 2];
                    pb[1] = blk[2 + tid / 2];
                } else {
                    pa[0] = pa[1] = blk[tid / 2];
                    pa[2] = pa[3] = blk[2 + tid / 2];
                    pb[0] = pb[1] = ones;
                }
                sfa[i * 32 + l] = 0x38383838u;
                sfb[i * 32 + l] = 0x38383838u;
            }
            const int L = x / 4, B = x % 4;
            uint32_t& s = (side == 0 ? sfa : sfb)[i * 32 + L];
            s = (s & ~(0xffu << (8 * B))) | (0x40u << (8 * B));
        }
    }
    Dev<uint32_t> da(a.size()), db(b.size()), dsa(sfa.size()), dsb(sfb.size());
    Dev<float> dout(static_cast<size_t>(n) * 32 * 4);
    da.upload(a);
    db.upload(b);
    dsa.upload(sfa);
    dsb.upload(sfb);
    mxn::k_nv_probe<<<1, 32>>>(da.p, db.p, dsa.p, dsb.p, dout.p, n);
    cu(cudaDeviceSynchronize(), "probe");
    const std::vector<float> out = dout.download();
    // Random registers against the host model.
    double worst = 0.0;
    int64_t exact = 0, total = 0;
    for (int i = 0; i < n_rand; ++i) {
        float c[32][4] = {};
        mxn::nvf4_mma_model(reinterpret_cast<const uint32_t(*)[4]>(&a[static_cast<size_t>(i) * 128]),
                            reinterpret_cast<const uint32_t(*)[2]>(&b[static_cast<size_t>(i) * 64]), &sfa[static_cast<size_t>(i) * 32],
                            &sfb[static_cast<size_t>(i) * 32], c, MXN_SFA_TID0, MXN_SFA_TID1, 0);
        for (int l = 0; l < 32; ++l)
            for (int x = 0; x < 4; ++x) {
                const double got = out[(static_cast<size_t>(i) * 32 + l) * 4 + x], want = c[l][x];
                worst = std::max(worst, std::fabs(got - want) / std::max(1.0, std::fabs(want)));
                exact += got == want ? 1 : 0;
                ++total;
            }
    }
    std::printf("{\"bench\": \"mx_bench_native\", \"probe\": \"random\", \"instructions\": %d, \"values\": %lld, \"equal_to_model\": %lld, "
                "\"worst_rel_diff\": %.3e, \"map_ok\": %s}\n",
                n_rand, static_cast<long long>(total), static_cast<long long>(exact), worst, worst < 1e-5 ? "true" : "false");
    // Scale map: for each lane and byte, the rows (side 0) or columns (side 1) and the block that it scales.
    for (int side = 0; side < 2; ++side) {
        int used = 0, as_header = 0;
        for (int x = 0; x < 128; ++x) {
            const size_t i = static_cast<size_t>(n_rand + side * 128 + x);
            const int L = x / 4, B = x % 4;
            uint32_t mask = 0;   // rows (16 bits) or columns (8 bits)
            float delta = 0.0f;
            bool mixed = false;
            for (int l = 0; l < 32; ++l)
                for (int s = 0; s < 4; ++s) {
                    const float d = out[(i * 32 + l) * 4 + s] - 80.0f;
                    if (d == 0.0f) continue;
                    const int row = l / 4 + (s >= 2 ? 8 : 0), col = (l & 3) * 2 + (s & 1);
                    mask |= 1u << (side == 0 ? row : col);
                    if (delta != 0.0f && d != delta) mixed = true;
                    delta = d;
                }
            if (mask == 0) continue;
            ++used;
            const int block = delta == 8.0f ? 0 : (delta == 16.0f ? 1 : (delta == 24.0f ? 2 : (delta == 32.0f ? 3 : -1)));
            const int g = L / 4, tid = L & 3;
            bool ok;
            if (side == 0) ok = !mixed && block == B && ((tid == MXN_SFA_TID0 && mask == (1u << g)) || (tid == MXN_SFA_TID1 && mask == (1u << (g + 8))));
            else ok = !mixed && block == B && tid == 0 && mask == (1u << g);
            as_header += ok ? 1 : 0;
            if (!ok)
                std::printf("{\"bench\": \"mx_bench_native\", \"probe\": \"scale_%s\", \"lane\": %d, \"byte\": %d, \"mask\": \"0x%x\", \"delta\": %.1f, "
                            "\"block\": %d, \"mixed\": %s}\n",
                            side == 0 ? "a" : "b", L, B, mask, delta, block, mixed ? "true" : "false");
        }
        std::printf("{\"bench\": \"mx_bench_native\", \"probe\": \"scale_map_%s\", \"lane_bytes_used\": %d, \"as_header\": %d, \"expected_used\": %d}\n",
                    side == 0 ? "a" : "b", used, as_header, side == 0 ? 64 : 32);
    }
    return worst < 1e-5 ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------
// Distance of two BF16 outputs.
struct Dist {
    double rel_l2 = 0, changed = 0, max_abs = 0, max_rel_big = 0;
};
Dist distance(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got) {
    double num = 0, den = 0, mabs = 0, rms = 0;
    int64_t ch = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = mx::bf16_to_f32(ref[i]), g = mx::bf16_to_f32(got[i]);
        num += (g - r) * (g - r);
        den += r * r;
        mabs = std::max(mabs, std::fabs(g - r));
        ch += ref[i] != got[i] ? 1 : 0;
    }
    rms = std::sqrt(den / static_cast<double>(std::max<size_t>(ref.size(), 1)));
    Dist d;
    d.rel_l2 = den > 0 ? std::sqrt(num / den) : 0;
    d.changed = static_cast<double>(ch) / static_cast<double>(std::max<size_t>(ref.size(), 1));
    d.max_abs = mabs;
    d.max_rel_big = rms > 0 ? mabs / rms : 0;   // largest change in units of the RMS of the reference
    return d;
}

// Host: quantised rows of BF16 activations (the definition of src/engine/native_path.hpp).
void host_quant(const std::vector<uint16_t>& x, size_t rows, int K, std::vector<uint8_t>& q, std::vector<uint8_t>& qs, std::vector<float>& amax) {
    q.assign(rows * (K / 2), 0);
    qs.assign(rows * (K / 16), 0);
    amax.assign(rows, 0.0f);
    for (size_t r = 0; r < rows; ++r) {
        float m = 0.0f;
        for (int k = 0; k < K; ++k) m = mxn::maxf(m, mxn::absf(mx::bf16_to_f32(x[r * K + k])));
        amax[r] = m;
        const mxn::NvRow row = mxn::nv_row(m);
        for (int b = 0; b < K / 16; ++b) {
            float v[16];
            for (int j = 0; j < 16; ++j) v[j] = mx::bf16_to_f32(x[r * K + b * 16 + j]);
            qs[r * (K / 16) + b] = static_cast<uint8_t>(mxn::nv_quant_block(v, row, &q[r * (K / 2) + b * 8]));
        }
    }
}

// --check: small shapes.
int check() {
    int fail = 0;
    const int E = 6, N = 72, K = 384, tokens = 37, topk = 4;   // K % 256 == 128: each kernel form runs
    ExpertWeights ew;
    ew.make(E, N, K);
    const std::vector<uint16_t> hx = bell_bf16(tokens, K);
    Dev<uint16_t> X(hx.size());
    X.upload(hx);
    mxn::NativePath np;
    const int R = tokens * topk;
    np.init(R, K);
    np.quantise(X.p, K, tokens, K);
    cu(cudaDeviceSynchronize(), "quantise");
    std::vector<uint8_t> q, qs;
    std::vector<float> amax;
    host_quant(hx, tokens, K, q, qs, amax);
    {
        std::vector<uint8_t> dq(q.size()), dqs(qs.size());
        std::vector<float> da(amax.size());
        cu(cudaMemcpy(dq.data(), np.q, dq.size(), cudaMemcpyDeviceToHost), "q");
        cu(cudaMemcpy(dqs.data(), np.qs, dqs.size(), cudaMemcpyDeviceToHost), "qs");
        cu(cudaMemcpy(da.data(), np.amax, da.size() * 4, cudaMemcpyDeviceToHost), "amax");
        const bool ok = dq == q && dqs == qs && std::memcmp(da.data(), amax.data(), da.size() * 4) == 0;
        fail += ok ? 0 : 1;
        std::printf("{\"bench\": \"mx_bench_native\", \"check\": \"k_nvq\", \"rows\": %d, \"K\": %d, \"bit_equal_to_host\": %s}\n", tokens, K, ok ? "true" : "false");
    }
    {
        // MXFP8 quantisation written back as BF16.
        Dev<uint16_t> Y(hx.size());
        const int64_t blocks = static_cast<int64_t>(tokens) * (K / 32);
        mxn::k_mxq<<<static_cast<unsigned>((blocks + 255) / 256), 256>>>(X.p, K, Y.p, K, tokens, K);
        cu(cudaDeviceSynchronize(), "k_mxq");
        const std::vector<uint16_t> dy = Y.download();
        int64_t diff = 0, inexact = 0;
        for (int64_t b = 0; b < blocks; ++b) {
            float v[32], o[32];
            for (int j = 0; j < 32; ++j) v[j] = mx::bf16_to_f32(hx[static_cast<size_t>(b) * 32 + j]);
            mxn::mx_quant_block(v, o);
            for (int j = 0; j < 32; ++j) {
                diff += mx::f32_to_bf16(o[j]) != dy[static_cast<size_t>(b) * 32 + j] ? 1 : 0;
                inexact += mx::bf16_to_f32(mx::f32_to_bf16(o[j])) != o[j] ? 1 : 0;
            }
        }
        fail += diff == 0 ? 0 : 1;
        std::printf("{\"bench\": \"mx_bench_native\", \"check\": \"k_mxq\", \"values\": %lld, \"diff_to_host\": %lld, \"not_exact_in_bf16\": %lld}\n",
                    static_cast<long long>(blocks * 32), static_cast<long long>(diff), static_cast<long long>(inexact));
    }
    // GEMM against the host sum of the quantised operands, each variant.
    const std::vector<int32_t> ids = synthetic_ids(tokens, topk, E);
    mx::ExpertRows rows;
    mx::sort_rows_by_expert(ids.data(), tokens, topk, E, rows);
    Dev<int32_t> d_rowtok(static_cast<size_t>(R));
    d_rowtok.upload(rows.rowtok);
    std::vector<uint16_t> want(static_cast<size_t>(R) * N);
    for (int e = 0; e < E; ++e)
        for (int r = rows.offs[static_cast<size_t>(e)]; r < rows.offs[static_cast<size_t>(e) + 1]; ++r) {
            const size_t ar = static_cast<size_t>(rows.rowtok[static_cast<size_t>(r)]);
            for (int nn = 0; nn < N; ++nn) {
                double acc = 0.0;
                const size_t wrow = static_cast<size_t>(e) * N + nn;
                for (int k = 0; k < K; ++k)
                    acc += static_cast<double>(mxn::nv_block_value(&q[ar * (K / 2) + (k / 16) * 8], qs[ar * (K / 16) + k / 16], k % 16)) *
                           static_cast<double>(mx::nvfp4_inner(ew.hw[wrow * (K / 2) + k / 2], static_cast<uint32_t>(k & 1), ew.hs[wrow * (K / 16) + k / 16]));
                const float rs = (amax[ar] * ew.outer[static_cast<size_t>(e)]) * mxn::kNvInvEncoder;
                want[static_cast<size_t>(r) * N + nn] = mx::f32_to_bf16(static_cast<float>(acc) * rs);
            }
        }
    Dev<uint16_t> C(static_cast<size_t>(R) * N);
    for (int v = 0; v < mxn::kNvnCount; ++v) {
        C.fill(0x5A);
        if (!np.gemm_only(v, d_rowtok.p, ew.w.p, ew.sc.p, rows.offs, ew.outer.data(), N, K, C.p, N)) continue;
        cu(cudaDeviceSynchronize(), "k_nvn");
        const Dist d = distance(want, C.download());
        const bool ok = d.rel_l2 < 2e-3 && d.changed < 0.05;
        fail += ok ? 0 : 1;
        std::printf("{\"bench\": \"mx_bench_native\", \"check\": \"k_nvn\", \"variant\": \"%s\", \"rows\": %d, \"N\": %d, \"K\": %d, "
                    "\"rel_l2_to_host_sum\": %.3e, \"share_of_values_not_equal\": %.5f, \"max_abs\": %.3e, \"ok\": %s}\n",
                    mxn::kNvn[v].name, R, N, K, d.rel_l2, d.changed, d.max_abs, ok ? "true" : "false");
    }
    return fail;
}

// ---------------------------------------------------------------------------------------------------------------
// One GEMM of a layer application: BF16 kernels (exact and hf weights) and the native variants.
void bench_gemm(const char* cname, const char* part, ExpertWeights& ew, int tokens, const mx::ExpertRows& rows, bool gate_up, const Options& opt,
                mx::FastPath& fp, mxn::NativePath& np) {
    const int R = tokens * Model::kTopK, N = ew.N, K = ew.K;
    const int64_t arows = gate_up ? tokens : R;
    Dev<uint16_t> A(static_cast<size_t>(arows) * K);
    A.upload(bell_bf16(static_cast<size_t>(arows), static_cast<size_t>(K)));
    Dev<int32_t> d_rowtok(static_cast<size_t>(R));
    d_rowtok.upload(rows.rowtok);
    const int32_t* rowidx = gate_up ? d_rowtok.p : nullptr;
    Dev<uint16_t> c_bf(static_cast<size_t>(R) * N), c_nv(static_cast<size_t>(R) * N);
    int used = 0;
    for (int e = 0; e < ew.E; ++e) used += rows.offs[static_cast<size_t>(e) + 1] > rows.offs[static_cast<size_t>(e)] ? 1 : 0;
    const double wbytes = static_cast<double>(used) * static_cast<double>(mx::weight_bytes_nvfp4(N, K));
    const double flops = mx::gemm_flops(R, N, K);
    const double bytes_us = wbytes / mxn::kPeakRead * 1e6;
    const double floor_bf = std::max(bytes_us, flops / mxn::kPeakBf16 * 1e6), floor_nv = std::max(bytes_us, flops / mxn::kPeakFp4 * 1e6);
    fp.init(R, ew.E);
    np.init(R, Model::kHidden);
    auto bf16 = [&](bool hf, const char* tag) {
        c_bf.fill(0xA5);
        const int l = fp.expert(false, A.p, K, rowidx, ew.w.p, ew.sc.p, rows.offs, ew.outer.data(), N, K, c_bf.p, N, hf);
        cu(cudaDeviceSynchronize(), "bf16 expert");
        cu(cudaGetLastError(), "bf16 expert kernels");
        const double ms = l > 0 ? time_ms([&] { fp.expert(false, A.p, K, rowidx, ew.w.p, ew.sc.p, rows.offs, ew.outer.data(), N, K, c_bf.p, N, hf); }) : -1.0;
        std::printf("{\"bench\": \"mx_bench_native\", \"case\": \"%s\", \"part\": \"%s\", \"path\": \"bf16\", \"weights\": \"%s\", \"tag\": \"%s\", "
                    "\"shape\": \"%s\", \"launches\": %d, \"tokens\": %d, \"rows\": %d, \"experts_used\": %d, \"us\": %.2f, \"us_median\": %.2f, "
                    "\"floor_us\": %.2f, \"pct_of_floor\": %.1f}\n",
                    cname, part, hf ? "hf" : "exact", tag, fp.last_shape ? fp.last_shape : "", l, tokens, R, used, ms * 1e3, g_med_ms * 1e3, floor_bf,
                    ms > 0 ? 100.0 * ms * 1e3 / floor_bf : 0.0);
        std::fflush(stdout);
        return ms * 1e3;
    };
    const double bf_exact = bf16(false, "first");
    const std::vector<uint16_t> h_bf = c_bf.download();
    const double bf_hf = bf16(true, "first");
    // Quantisation alone.
    np.quantise(A.p, K, arows, K);
    cu(cudaDeviceSynchronize(), "quantise");
    const double q_us = time_ms([&] { np.quantise(A.p, K, arows, K); }) * 1e3;
    const double q_med = g_med_ms * 1e3;
    std::printf("{\"bench\": \"mx_bench_native\", \"case\": \"%s\", \"part\": \"%s\", \"path\": \"native\", \"step\": \"quantise\", \"act_rows\": %lld, "
                "\"K\": %d, \"us\": %.2f, \"us_median\": %.2f}\n",
                cname, part, static_cast<long long>(arows), K, q_us, q_med);
    std::vector<int> vs = opt.variants;
    if (vs.empty())
        for (int v = 0; v < mxn::kNvnCount; ++v) vs.push_back(v);
    const int rule = mxn::nvn_rule(R, used, K);
    double best = 1e30;
    for (int v : vs) {
        if (v < 0 || v >= mxn::kNvnCount) continue;
        if (!mxn::nvn_shape_ok(v, N, K)) continue;
        np.quantise(A.p, K, arows, K);
        c_nv.fill(0x5A);
        np.gemm_only(v, rowidx, ew.w.p, ew.sc.p, rows.offs, ew.outer.data(), N, K, c_nv.p, N);
        cu(cudaDeviceSynchronize(), "native gemm");
        cu(cudaGetLastError(), "native kernels");
        const Dist d = distance(h_bf, c_nv.download());
        const double g_us = time_ms([&] { np.gemm_only(v, rowidx, ew.w.p, ew.sc.p, rows.offs, ew.outer.data(), N, K, c_nv.p, N); }) * 1e3;
        const double g_med = g_med_ms * 1e3;
        np.force = v;
        const double t_us = time_ms([&] { np.expert_nvfp4(A.p, K, arows, rowidx, ew.w.p, ew.sc.p, rows.offs, ew.outer.data(), N, K, c_nv.p, N); }) * 1e3;
        const double t_med = g_med_ms * 1e3;
        np.force = -1;
        best = std::min(best, t_us);
        std::printf("{\"bench\": \"mx_bench_native\", \"case\": \"%s\", \"part\": \"%s\", \"path\": \"native\", \"variant\": \"%s\", \"rule\": %s, "
                    "\"tiles\": %zu, \"tokens\": %d, \"rows\": %d, \"experts_used\": %d, \"gemm_us\": %.2f, \"gemm_us_median\": %.2f, \"total_us\": %.2f, "
                    "\"total_us_median\": %.2f, \"floor_us\": %.2f, \"pct_of_floor\": %.1f, \"bf16_hf_over_native\": %.3f, "
                    "\"rel_l2_to_bf16_exact\": %.4e, \"share_changed\": %.4f, \"max_abs\": %.4e, \"max_change_in_rms\": %.4f}\n",
                    cname, part, mxn::kNvn[v].name, v == rule ? "true" : "false", np.h_tiles.size(), tokens, R, used, g_us, g_med, t_us, t_med, floor_nv,
                    100.0 * t_us / floor_nv, bf_hf / t_us, d.rel_l2, d.changed, d.max_abs, d.max_rel_big);
        std::fflush(stdout);
    }
    const double bf_hf2 = bf16(true, "last");
    std::printf("{\"bench\": \"mx_bench_native\", \"case\": \"%s\", \"part\": \"%s\", \"summary\": true, \"bf16_exact_us\": %.2f, \"bf16_hf_us_first\": %.2f, "
                "\"bf16_hf_us_last\": %.2f, \"native_best_total_us\": %.2f, \"native_floor_us\": %.2f, \"bf16_floor_us\": %.2f}\n",
                cname, part, bf_exact, bf_hf, bf_hf2, best, floor_nv, floor_bf);
    if (opt.mx) {
        const int64_t blocks = arows * (K / 32);
        const double us = time_ms([&] { mxn::k_mxq<<<static_cast<unsigned>((blocks + 255) / 256), 256>>>(A.p, K, np.mxs, K, arows, K); }) * 1e3;
        std::printf("{\"bench\": \"mx_bench_native\", \"case\": \"%s\", \"part\": \"%s\", \"path\": \"native\", \"step\": \"quantise_mxfp8\", "
                    "\"act_rows\": %lld, \"K\": %d, \"us\": %.2f, \"us_median\": %.2f}\n",
                    cname, part, static_cast<long long>(arows), K, us, g_med_ms * 1e3);
    }
    std::fflush(stdout);
}

void write_file(const std::string& path, const void* data, size_t bytes) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(data, 1, bytes, f) != bytes) throw std::runtime_error("cannot write " + path);
    std::fclose(f);
}

// --dump-quant: rows with different sizes, some zero rows and zero blocks, some large values.
int dump_quant(const std::string& dir) {
    const size_t rows = 256;
    mxn::NativePath np;
    np.init(static_cast<int64_t>(rows), Model::kHidden);
    for (int K : {Model::kHidden, Model::kInter}) {
        std::vector<uint16_t> hx = bell_bf16(rows, static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) hx[3 * static_cast<size_t>(K) + k] = 0;                       // a zero row
        for (int k = 0; k < 64; ++k) hx[5 * static_cast<size_t>(K) + 128 + k] = 0;                // zero blocks
        for (int k = 0; k < K; k += 97) hx[7 * static_cast<size_t>(K) + k] = mx::f32_to_bf16(3000.0f);   // outliers
        for (int k = 0; k < K; ++k) hx[9 * static_cast<size_t>(K) + k] = mx::f32_to_bf16(1.0e-20f * static_cast<float>(1 + k % 7));   // tiny values
        Dev<uint16_t> X(hx.size()), Y(hx.size());
        X.upload(hx);
        np.quantise(X.p, K, static_cast<int64_t>(rows), K);
        const int64_t blocks = static_cast<int64_t>(rows) * (K / 32);
        mxn::k_mxq<<<static_cast<unsigned>((blocks + 255) / 256), 256>>>(X.p, K, Y.p, K, static_cast<int64_t>(rows), K);
        cu(cudaDeviceSynchronize(), "dump-quant");
        std::vector<uint8_t> q(rows * (K / 2)), qs(rows * (K / 16));
        std::vector<float> amax(rows);
        cu(cudaMemcpy(q.data(), np.q, q.size(), cudaMemcpyDeviceToHost), "q");
        cu(cudaMemcpy(qs.data(), np.qs, qs.size(), cudaMemcpyDeviceToHost), "qs");
        cu(cudaMemcpy(amax.data(), np.amax, amax.size() * 4, cudaMemcpyDeviceToHost), "amax");
        const std::vector<uint16_t> y = Y.download();
        const std::string k = std::to_string(K);
        write_file(dir + "/x_" + k + ".bin", hx.data(), hx.size() * 2);
        write_file(dir + "/q_" + k + ".bin", q.data(), q.size());
        write_file(dir + "/qs_" + k + ".bin", qs.data(), qs.size());
        write_file(dir + "/amax_" + k + ".bin", amax.data(), amax.size() * 4);
        write_file(dir + "/mx_" + k + ".bin", y.data(), y.size() * 2);
        std::printf("{\"bench\": \"mx_bench_native\", \"dump_quant\": \"%s\", \"rows\": %zu, \"K\": %d}\n", dir.c_str(), rows, K);
    }
    return 0;
}

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    size_t b = 0;
    while (b <= s.size()) {
        const size_t e = s.find(',', b);
        out.push_back(s.substr(b, e == std::string::npos ? std::string::npos : e - b));
        if (e == std::string::npos) break;
        b = e + 1;
    }
    return out;
}

int run(const Options& opt) {
    cudaDeviceProp prop;
    cu(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::printf("{\"bench\": \"mx_bench_native\", \"device\": \"%s\", \"sms\": %d, \"cold\": %d, \"rounds\": %d}\n", prop.name, prop.multiProcessorCount,
                opt.cold ? 1 : 0, opt.rounds);
    int rc = 0;
    if (opt.probe) rc |= probe();
    if (opt.check) rc |= check() ? 2 : 0;
    if (!opt.dump_quant.empty()) rc |= dump_quant(opt.dump_quant);
    if (opt.cases.empty()) return rc;
    Dev<uint32_t> flush_buf, flush_out;
    if (opt.cold) {
        flush_buf.alloc(static_cast<size_t>(kFlushWords));
        flush_buf.fill(0);
        flush_out.alloc(1);
        g_flush = flush_buf.p;
        g_flush_out = flush_out.p;
    }
    g_rounds = opt.rounds;
    mx::FastSwitches sw;
    mx::parse_nvr_map(mx::kNvrMapDefault, sw);
    mx::FastPath fp(sw);
    mxn::NativePath np;
    const int D = Model::kHidden, J = Model::kInter;
    ExpertWeights w13, w2;
    w13.make(Model::kExperts, 2 * J, D);
    w2.make(Model::kExperts, D, J);
    for (const std::string& c : opt.cases) {
        int tokens = 0, distinct = 0;
        if (c == "dec16") tokens = 16, distinct = 55;
        else if (c == "spec16") tokens = 128, distinct = 95;
        else if (c == "dec8") tokens = 8, distinct = 37;
        else if (c.rfind("chunk", 0) == 0) tokens = std::atoi(c.c_str() + 5);
        if (tokens <= 0) throw std::runtime_error("unknown case " + c);
        const std::vector<int32_t> ids = distinct > 0 ? routed_ids(tokens, Model::kTopK, Model::kExperts, distinct) : synthetic_ids(tokens, Model::kTopK, Model::kExperts);
        mx::ExpertRows rows;
        mx::sort_rows_by_expert(ids.data(), tokens, Model::kTopK, Model::kExperts, rows);
        bench_gemm(c.c_str(), "gate_up", w13, tokens, rows, true, opt, fp, np);
        bench_gemm(c.c_str(), "down", w2, tokens, rows, false, opt, fp, np);
    }
    return rc;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
            return argv[++i];
        };
        if (k == "--probe") o.probe = true;
        else if (k == "--check") o.check = true;
        else if (k == "--cold") o.cold = true;
        else if (k == "--mx") o.mx = true;
        else if (k == "--dump-quant") o.dump_quant = val();
        else if (k == "--rounds") o.rounds = std::atoi(val().c_str());
        else if (k == "--cases") o.cases = split(val());
        else if (k == "--variants") {
            const std::string v = val();
            if (v != "all")
                for (const std::string& s : split(v)) o.variants.push_back(std::atoi(s.c_str()));
        } else throw std::runtime_error("unknown option " + k);
    }
    if (o.rounds < 1) throw std::runtime_error("--rounds");
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mx_bench_native: %s\n", e.what());
        return 3;
    }
}
