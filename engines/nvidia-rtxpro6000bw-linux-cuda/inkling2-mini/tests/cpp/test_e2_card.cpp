// Card test and isolated benchmark of node E2 (kernels/fast_gemm_rowsp.cuh, src/engine/e2_path.cuh) on synthetic
// inputs (no checkpoint): the two expert GEMMs of one layer application of a prefill chunk with the sizes of the
// model (128 experts, 8 experts for each token; gate/up: N = 2,304, K = 2,304, rows through the token map; down:
// N = 2,304, K = 1,152), NVFP4 weights with the outer scale inside the weight (definition `hf`), block scale codes
// 79..126 (the range of the checkpoint). Compiled as CUDA (cmake/e2.cmake).
// Usage: test_e2_card [--rows LIST] [--reps K] [--seed S] [--no-check] [--no-bench] [--no-ref] [--nan] [--ab]
//   Each call goes through mx::FastPath::expert (the launch code of the engine): "old" = the call of a round
//   (E2Path::chunk false: the present kernel k_nvr), "new" = the call of a prefill chunk (node E2).
//   check  for each chunk row count of LIST (default 2048,512,300) and for the routes `skew` (expert weights that
//          fall with the expert number: experts with no row, part tiles, experts with many row tiles) and
//          `uniform`: new and old against the reference kernels (k_dequant_nvfp4_scaled, k_gemm_group) and new
//          against old, bit for bit. Each of the three outputs is in its own buffer with its own fill value, so a
//          value that a kernel does not write is a difference. Lines
//          "check MATRIX rows R route NAME new_ref D old_ref D new_old D of N kernel NAME". Then the counters:
//          "counters e2_calls A nvr_calls B fallbacks C skips_not_round D tables T tables_bad U expect ..." and
//          the line CARD_TEST_PASS or CARD_TEST_FAIL. Exit code 1 when a value is different or a counter is not
//          the expected one.
//   bench  for each row count of LIST: K timed calls (default 12) after 2 warm-up calls, one synchronisation for
//          each call, in the order old, new, old; before each timed call a kernel reads 192 MiB of other memory
//          (not timed), so that the weights come from device memory as in a prefill chunk. The time of a call has
//          the tile list on the host and its copy (the same in old and new). Run it under the exclusive card lock.
//          Lines "bench MATRIX rows R route NAME old1 US new US old2 US (minimum) ratio X median OLD NEW".
//   --no-ref  no reference kernels (new against old only).
//   --nan     one more check: a matrix set with the block scale code 0x7f (NaN) in use. When its table does not pass
//             the sign check (counter tables_bad; line "refused 1"), the present kernel runs its calls. In each
//             case the output must have the bits of the present kernel.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

//   --ab      node H1b (MX_E2_Q, kernels/fast_gemm_rowsq.cuh): one more launch object `base` that is made with
//             MX_FAST_NVR not set and MX_E2_Q=0 (node E2 with the default map, without node H1b). check: one more
//             line for each case "check_ab MATRIX rows R route NAME new_base D of N kernel_base NAME kernel_new NAME"
//             (the chunk call of the environment against the chunk call of `base`, bit for bit). bench: the two
//             `old` passes are chunk calls of `base` (order base, new, base), so the ratio is the kernel of the
//             environment against the kernel of node E2.
//   Node H1b in each check: the field "q_form F" is the form that the rule gives the call (0: none), and the kernel
//   of the chunk call must be the kernel of that form (F = 0: no kernel of k_nvq). The line "counters" has q_calls
//   (launches of k_nvq) and its expected value.
#include "core/numeric.hpp"
#include "kernels/ref_kernels.cuh"
#include "engine/fast_path.cuh"

namespace {

using namespace mx;
constexpr int kE = 128, kTopK = 8, kD = 2304, kJ = 1152;

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
template <class T>
T* dev(size_t n) {
    void* p = nullptr;
    cu(cudaMalloc(&p, (n ? n : 1) * sizeof(T)), "cudaMalloc");
    return static_cast<T*>(p);
}
uint64_t mix64(uint64_t x) {
    x *= 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 32;
    return x;
}
// mode 0: pseudo-random BF16 values in (-scale, scale) with some zeros and negative zeros (2 bytes for each
// element). mode 1: pseudo-random bytes. mode 2: bytes lo .. lo + span - 1.
__global__ void k_fill(uint8_t* p, int64_t n, uint64_t seed, int mode, float scale, int lo, int span) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t x = (static_cast<uint64_t>(i) + seed) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 32;
    const uint32_t r = static_cast<uint32_t>(x), h = static_cast<uint32_t>(x >> 32);
    if (mode == 0) {
        const float f = (static_cast<float>(r >> 8) / 8388608.0f - 1.0f) * scale;
        reinterpret_cast<uint16_t*>(p)[i] = h % 37 == 0 ? 0x0000u : (h % 41 == 0 ? 0x8000u : f32_to_bf16(f));
    } else if (mode == 1) {
        p[i] = static_cast<uint8_t>(r);
    } else {
        p[i] = static_cast<uint8_t>(lo + static_cast<int>(h % static_cast<uint32_t>(span)));
    }
}
void fill(void* p, size_t n, uint64_t seed, int mode, float scale = 1.0f, int lo = 0, int span = 1) {
    k_fill<<<static_cast<unsigned>((n + 255) / 256), 256>>>(static_cast<uint8_t*>(p), static_cast<int64_t>(n), seed, mode, scale, lo, span);
    cu(cudaGetLastError(), "k_fill");
}
// Reads n words (not timed): the caches of the card then hold other memory than the weights.
__global__ void k_flush(const uint32_t* p, int64_t n, uint32_t* out) {
    uint32_t s = 0;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) s ^= p[i];
    if (s == 0x9e3779b9u) out[0] = s;
}
void sync(const char* what) {
    cu(cudaDeviceSynchronize(), what);
    cu(cudaGetLastError(), what);
}
std::vector<uint16_t> host(const uint16_t* d, size_t n) {
    std::vector<uint16_t> h(n);
    cu(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost), "copy out");
    return h;
}
size_t diffs(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    size_t c = a.size() == b.size() ? 0 : 1;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) c += a[i] != b[i];
    return c;
}

// The expert of each (token, slot): 8 different experts for each token. skew: the weight of expert e falls with
// e (some experts get many rows, some get few or none); else each expert has the same weight.
std::vector<int32_t> route(int tokens, bool skew, uint64_t seed) {
    std::vector<double> cum(kE);
    double sum = 0;
    for (int e = 0; e < kE; ++e) {
        sum += skew ? 1.0 / (1.0 + 0.02 * e * e) : 1.0;
        cum[static_cast<size_t>(e)] = sum;
    }
    std::vector<int32_t> ids(static_cast<size_t>(tokens) * kTopK);
    uint64_t s = seed;
    for (int t = 0; t < tokens; ++t) {
        int got = 0;
        while (got < kTopK) {
            s = mix64(s + 0x632BE59BD9B4E019ull);
            const double u = static_cast<double>(s >> 11) / 9007199254740992.0 * sum;
            const int e = static_cast<int>(std::lower_bound(cum.begin(), cum.end(), u) - cum.begin());
            bool dup = e >= kE;
            for (int i = 0; i < got; ++i) dup = dup || ids[static_cast<size_t>(t) * kTopK + i] == e;
            if (!dup) ids[static_cast<size_t>(t) * kTopK + got++] = e;
        }
    }
    return ids;
}

struct Matrix {
    const char* name;
    int N, K;
    bool gate_up;       // rows through the token map
    uint8_t* w;         // [E, N, K / 2]
    uint8_t* sc;        // [E, N, K / 16]
    std::vector<float> outer;
};
Matrix make_matrix(const char* name, int N, int K, bool gate_up, uint64_t seed) {
    Matrix m{name, N, K, gate_up, nullptr, nullptr, {}};
    const size_t wb = static_cast<size_t>(kE) * N * (K / 2), sb = static_cast<size_t>(kE) * N * (K / 16);
    m.w = dev<uint8_t>(wb);
    m.sc = dev<uint8_t>(sb);
    fill(m.w, wb, seed, 1);
    fill(m.sc, sb, seed + 77, 2, 1.0f, 79, 48);
    m.outer.resize(kE);
    for (int e = 0; e < kE; ++e) m.outer[static_cast<size_t>(e)] = 0.0007f * static_cast<float>(1 + (e * 37) % 101);
    return m;
}

struct Plan {
    ExpertRows rows;
    int32_t* d_rowtok = nullptr;
    int R = 0, tokens = 0;
};

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> rows_list = {2048, 512, 300};
    int reps = 12;
    uint64_t seed = 1;
    bool check = true, bench = true, ref = true, nan_case = false, ab = false;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string k = argv[i];
            auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value of " + k);
                return argv[++i];
            };
            if (k == "--rows") {
                rows_list.clear();
                const std::string v = val();
                for (size_t p = 0; p < v.size();) {
                    const size_t e = v.find(',', p) == std::string::npos ? v.size() : v.find(',', p);
                    rows_list.push_back(std::atoi(v.substr(p, e - p).c_str()));
                    p = e + 1;
                }
            } else if (k == "--reps") reps = std::atoi(val().c_str());
            else if (k == "--seed") seed = std::strtoull(val().c_str(), nullptr, 10);
            else if (k == "--no-check") check = false;
            else if (k == "--no-bench") bench = false;
            else if (k == "--no-ref") ref = false;
            else if (k == "--nan") nan_case = true;
            else if (k == "--ab") ab = true;
            else throw std::runtime_error("unknown option " + k);
        }
        if (rows_list.empty() || reps < 1) throw std::runtime_error("bad number");
        int max_tokens = 0;
        for (int r : rows_list) {
            if (r < 1 || r > 8192) throw std::runtime_error("rows must be 1..8192");
            max_tokens = std::max(max_tokens, r);
        }
        const size_t max_R = static_cast<size_t>(max_tokens) * kTopK;

        int sms = 0;
        cu(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "attribute");
        std::printf("device: %d SMs; table of node E2: %d bytes for each expert\n", sms, mxf::kMag8ExpertBytes);

        Matrix mats[2] = {make_matrix("gate_up", 2 * kJ, kD, true, seed * 1000 + 1), make_matrix("down", kD, kJ, false, seed * 1000 + 2)};
        uint16_t* a_gu = dev<uint16_t>(static_cast<size_t>(max_tokens) * kD);    // token rows
        uint16_t* a_dn = dev<uint16_t>(max_R * kJ);                              // sorted rows
        fill(a_gu, static_cast<size_t>(max_tokens) * kD, seed * 1000 + 11, 0, 1.0f);
        fill(a_dn, max_R * kJ, seed * 1000 + 12, 0, 1.0f);
        const size_t out_n = max_R * kD;   // both matrices have 2,304 outputs
        uint16_t* c_new = dev<uint16_t>(out_n);
        uint16_t* c_old = dev<uint16_t>(out_n);
        uint16_t* c_ref = dev<uint16_t>(out_n);
        const size_t flush_words = static_cast<size_t>(192) * 1024 * 1024 / 4;
        uint32_t* d_flush = dev<uint32_t>(flush_words);
        uint32_t* d_flush_out = dev<uint32_t>(1);
        fill(d_flush, flush_words * 4, seed + 5, 1);
        // Reference scratch: the dequantised weights of all experts with rows (gate/up: 128 x 10.6 MB).
        uint16_t* scratch = ref && check ? dev<uint16_t>(static_cast<size_t>(kE) * kD * kD) : nullptr;
        int32_t* d_slot_expert = dev<int32_t>(kE);
        float* d_slot_scale = dev<float>(kE);
        GemmTile* d_ref_tiles = dev<GemmTile>(max_R);
        sync("setup");

        // --ab: the launch object of node E2 with the default map and without node H1b (MX_E2_Q=0).
        std::unique_ptr<FastPath> base;
        uint16_t* c_base = nullptr;
        if (ab) {
            const char* names[2] = {"MX_FAST_NVR", "MX_E2_Q"};
            std::string saved[2];
            bool had[2] = {false, false};
            for (int i = 0; i < 2; ++i) {
                const char* v = std::getenv(names[i]);
                had[i] = v != nullptr;
                if (v) saved[i] = v;
                unsetenv(names[i]);
            }
            setenv("MX_E2_Q", "0", 1);
            base = std::make_unique<FastPath>();
            base->init(static_cast<int64_t>(max_R), kE);
            unsetenv("MX_E2_Q");
            for (int i = 0; i < 2; ++i)
                if (had[i]) setenv(names[i], saved[i].c_str(), 1);
            c_base = dev<uint16_t>(out_n);
        }
        FastPath fast;   // the switches of the environment (default: the rule of the engine, MX_E2 on)
        fast.init(static_cast<int64_t>(max_R), kE);
        std::printf("switches: MX_E2 %d q_form gate_up %d down %d (built in: %d %d) min_mean %d ab %d\n", fast.e2.sw.on ? 1 : 0, fast.e2.sw.q[kE2MatGateUp],
                    fast.e2.sw.q[kE2MatDown], kE2QFormGateUp, kE2QFormDown, kE2QMinMean, ab ? 1 : 0);
        int bad = 0;
        uint64_t want_new = 0, want_old = 0, want_tables = 0, want_q = 0;
        auto q_launches = [&]() { return fast.e2.cnt.launches[kE2Q8] + fast.e2.cnt.launches[kE2Q8W4] + fast.e2.cnt.launches[kE2Q4M3]; };
        auto is_q_name = [](const char* n) {
            return std::strcmp(n, e2_kernel_name(kE2Q8)) == 0 || std::strcmp(n, e2_kernel_name(kE2Q8W4)) == 0 || std::strcmp(n, e2_kernel_name(kE2Q4M3)) == 0;
        };

        auto make_plan = [&](int tokens, bool skew) {
            Plan p;
            p.tokens = tokens;
            p.R = tokens * kTopK;
            const std::vector<int32_t> ids = route(tokens, skew, seed * 31 + static_cast<uint64_t>(tokens) + (skew ? 7 : 0));
            sort_rows_by_expert(ids.data(), tokens, kTopK, kE, p.rows);
            p.d_rowtok = dev<int32_t>(static_cast<size_t>(p.R));
            cu(cudaMemcpy(p.d_rowtok, p.rows.rowtok.data(), static_cast<size_t>(p.R) * 4, cudaMemcpyHostToDevice), "copy rowtok");
            return p;
        };
        // One call through the launch code of the engine. as_chunk: the call of a prefill chunk (node E2).
        auto call_on = [&](FastPath& f, const Matrix& m, const Plan& p, uint16_t* C, bool as_chunk) {
            f.e2.chunk = as_chunk;
            const int launches = f.expert(false, m.gate_up ? a_gu : a_dn, m.gate_up ? kD : kJ, m.gate_up ? p.d_rowtok : nullptr, m.w, m.sc, p.rows.offs,
                                             m.outer.data(), m.N, m.K, C, m.N, true);
            if (launches != 1) throw std::runtime_error("FastPath::expert did not make one launch");
        };
        auto call = [&](const Matrix& m, const Plan& p, uint16_t* C, bool as_chunk) { call_on(fast, m, p, C, as_chunk); };
        auto reference = [&](const Matrix& m, const Plan& p) {
            std::vector<GemmTile> tiles;
            std::vector<int32_t> slot_expert;
            const int slots = make_tiles(p.rows.offs, m.outer.data(), tiles, slot_expert);
            std::vector<float> slot_scale(static_cast<size_t>(slots));
            for (int s = 0; s < slots; ++s) slot_scale[static_cast<size_t>(s)] = m.outer[static_cast<size_t>(slot_expert[static_cast<size_t>(s)])];
            cu(cudaMemcpy(d_slot_expert, slot_expert.data(), static_cast<size_t>(slots) * 4, cudaMemcpyHostToDevice), "copy slots");
            cu(cudaMemcpy(d_slot_scale, slot_scale.data(), static_cast<size_t>(slots) * 4, cudaMemcpyHostToDevice), "copy scales");
            cu(cudaMemcpy(d_ref_tiles, tiles.data(), tiles.size() * sizeof(GemmTile), cudaMemcpyHostToDevice), "copy tiles");
            const int64_t per = static_cast<int64_t>(m.N) * (m.K / 2);
            mxk::k_dequant_nvfp4_scaled<<<dim3(static_cast<unsigned>((per + 255) / 256), static_cast<unsigned>(slots)), 256>>>(
                m.w, m.sc, d_slot_expert, d_slot_scale, scratch, m.N, m.K);
            const mxk::GemmArgs g{m.gate_up ? a_gu : a_dn, m.gate_up ? kD : kJ, m.gate_up ? p.d_rowtok : nullptr, scratch, 0, m.N, m.K, c_ref, m.N, 1, 0, 1.0f};
            const int warps = 4, cols = MXK_GEMM_COLS * warps;
            mxk::k_gemm_group<<<dim3(static_cast<unsigned>((m.N + cols - 1) / cols), static_cast<unsigned>(tiles.size())), 32 * warps>>>(g, d_ref_tiles);
            sync("reference kernels");
        };

        if (check) {
            for (int tokens : rows_list) {
                for (int skew = 1; skew >= 0; --skew) {
                    const Plan p = make_plan(tokens, skew != 0);
                    int used = 0;
                    for (int e = 0; e < kE; ++e) used += p.rows.offs[static_cast<size_t>(e) + 1] > p.rows.offs[static_cast<size_t>(e)] ? 1 : 0;
                    for (const Matrix& m : mats) {
                        const size_t n = static_cast<size_t>(p.R) * m.N;
                        // Each output has its own fill value: a value that is not written is a difference.
                        cu(cudaMemset(c_new, 0x5a, n * 2), "fill");
                        cu(cudaMemset(c_old, 0x3c, n * 2), "fill");
                        cu(cudaMemset(c_ref, 0x77, n * 2), "fill");
                        const uint64_t e2_before = fast.e2.cnt.calls;
                        call(m, p, c_new, true);
                        const char* kernel = fast.last_shape;
                        const bool ran_new = fast.e2.cnt.calls == e2_before + 1;
                        const uint64_t nvr_before = fast.cnt.nvr_calls;
                        call(m, p, c_old, false);
                        const bool ran_old = fast.cnt.nvr_calls == nvr_before + 1;   // the engine rule gave the call to k_nvr
                        sync("expert calls");
                        // A call that the engine rule gives to a 16-row kernel has no form in node E2 (not counted).
                        want_new += ran_old ? 1 : 0;
                        want_old += ran_old ? 1 : 0;
                        const std::vector<uint16_t> h_new = host(c_new, n), h_old = host(c_old, n);
                        size_t d_nr = 0, d_or = 0;
                        if (scratch) {
                            reference(m, p);
                            const std::vector<uint16_t> h_ref = host(c_ref, n);
                            d_nr = diffs(h_new, h_ref);
                            d_or = diffs(h_old, h_ref);
                        }
                        const size_t d_no = diffs(h_new, h_old);
                        // Node H1b: the form that the rule gives this call, and the kernel that ran it.
                        const int qf = ran_old ? std::max(0, e2_q_form(fast.e2.sw, true, nvr_rule_id(fast.sw, p.R, used, m.K), true, m.N, m.K, p.R, used)) : 0;
                        const bool q_ok = qf > 0 ? std::strcmp(kernel, e2_kernel_name(e2_form_kernel(qf))) == 0 : !is_q_name(kernel);
                        want_q += qf > 0 ? 1 : 0;
                        std::printf("check %s rows %d route %s experts %d new_ref %zu old_ref %zu new_old %zu of %zu kernel %s q_form %d q_ok %d e2 %d\n", m.name, tokens,
                                    skew ? "skew" : "uniform", used, d_nr, d_or, d_no, n, kernel, qf, q_ok ? 1 : 0, ran_new ? 1 : 0);
                        if (d_nr || d_or || d_no || !q_ok || ran_new != (ran_old && fast.e2.sw.on)) bad = 1;
                        if (ab) {
                            cu(cudaMemset(c_base, 0x69, n * 2), "fill");
                            call_on(*base, m, p, c_base, true);
                            const char* kernel_base = base->last_shape;
                            sync("base call");
                            const size_t d_nb = diffs(h_new, host(c_base, n));
                            std::printf("check_ab %s rows %d route %s new_base %zu of %zu kernel_base %s kernel_new %s\n", m.name, tokens, skew ? "skew" : "uniform", d_nb, n,
                                        kernel_base, kernel);
                            if (d_nb) bad = 1;
                        }
                    }
                    cudaFree(p.d_rowtok);
                }
            }
            want_tables = fast.e2.sw.on && want_new > 0 ? 2 : 0;
        }

        uint64_t nan_new = 0, nan_nvr = 0, nan_bad = 0;
        if (nan_case) {
            // A matrix set with the NaN code in use. When its table does not pass the sign check, the present kernel
            // runs the call; in each case the output must have the bits of the present kernel.
            Matrix m = make_matrix("down_nan", kD, kJ, false, seed * 1000 + 3);
            const uint8_t nan_code = 0x7f;
            cu(cudaMemcpy(m.sc + static_cast<size_t>(5) * kD * (kJ / 16) + 1234, &nan_code, 1, cudaMemcpyHostToDevice), "set the code");
            const Plan p = make_plan(2048, true);
            const size_t n = static_cast<size_t>(p.R) * m.N;
            cu(cudaMemset(c_new, 0x5a, n * 2), "fill");
            cu(cudaMemset(c_old, 0x3c, n * 2), "fill");
            const uint64_t bad_before = fast.e2.cnt.tables_bad, skip_before = fast.e2.cnt.skip[kE2SkipTable], e2_before = fast.e2.cnt.calls;
            const uint64_t q_before = q_launches();
            call(m, p, c_new, true);
            // Node H1b: a call that node E2 ran (the table passed its check) has the form of the rule.
            if (fast.e2.cnt.calls == e2_before + 1 && q_launches() == q_before + 1) want_q += 1;
            if (fast.e2.cnt.calls == e2_before + 1 && (q_launches() == q_before + 1) != (fast.e2.sw.q[kE2MatDown] > 0)) bad = 1;
            if (fast.e2.cnt.calls == e2_before && q_launches() != q_before) bad = 1;
            call(m, p, c_old, false);
            sync("nan case");
            const size_t d = diffs(host(c_new, n), host(c_old, n));
            nan_new = fast.e2.cnt.calls - e2_before;
            nan_bad = fast.e2.cnt.tables_bad - bad_before;
            nan_nvr = 2 - nan_new;
            const bool consistent = nan_new + (fast.e2.cnt.skip[kE2SkipTable] - skip_before) == (fast.e2.sw.on ? 1u : 0u) && nan_bad == (fast.e2.sw.on ? 1 - nan_new : 0);
            std::printf("check nan_table rows 2048 refused %d new_old %zu of %zu counters_consistent %d\n", nan_bad ? 1 : 0, d, n, consistent ? 1 : 0);
            if (!consistent || d) bad = 1;
            if (fast.e2.sw.on) want_tables += 1;
            cudaFree(p.d_rowtok);
        }

        if (check || nan_case) {
            const E2Counters& c = fast.e2.cnt;
            const uint64_t e2_want = (fast.e2.sw.on ? want_new : 0) + nan_new;
            const uint64_t nvr_want = want_old + (fast.e2.sw.on ? 0 : want_new) + nan_nvr;
            std::printf("counters q_calls %llu expect_q_calls %llu q_skip_switch %llu q_skip_mean %llu\n", static_cast<unsigned long long>(q_launches()),
                        static_cast<unsigned long long>(want_q), static_cast<unsigned long long>(c.q_skip[kE2QSkipSwitch]),
                        static_cast<unsigned long long>(c.q_skip[kE2QSkipMean]));
            if (q_launches() != want_q) bad = 1;
            std::printf("counters e2_calls %llu nvr_calls %llu fallbacks %llu v2_to_v1 %llu skips_not_round %llu tables %llu tables_bad %llu table_bytes %llu "
                        "expect e2_calls %llu nvr_calls %llu tables %llu tables_bad %llu\n",
                        static_cast<unsigned long long>(c.calls), static_cast<unsigned long long>(fast.cnt.nvr_calls),
                        static_cast<unsigned long long>(fast.cnt.fallbacks()), static_cast<unsigned long long>(fast.cnt.v2_to_v1[kFastExpertNvfp4]),
                        static_cast<unsigned long long>(c.skips() - c.skip[kE2SkipRound]), static_cast<unsigned long long>(c.tables),
                        static_cast<unsigned long long>(c.tables_bad), static_cast<unsigned long long>(c.table_bytes), static_cast<unsigned long long>(e2_want),
                        static_cast<unsigned long long>(nvr_want), static_cast<unsigned long long>(want_tables), static_cast<unsigned long long>(nan_bad));
            if (c.calls != e2_want || fast.cnt.nvr_calls != nvr_want || fast.cnt.fallbacks() != 0 || fast.cnt.v2_to_v1[kFastExpertNvfp4] != 0 ||
                c.tables != want_tables || c.tables_bad != nan_bad)
                bad = 1;
            if (check && want_new == 0) {
                std::printf("counters: no call of the list went to k_nvr (give a chunk row count of 256 or more)\n");
                bad = 1;
            }
        }

        if (bench) {
            for (int tokens : rows_list) {
                for (int skew = 1; skew >= 0; --skew) {
                    const Plan p = make_plan(tokens, skew != 0);
                    for (const Matrix& m : mats) {
                        // Order: old, new, old (--ab: base, new, base). Each pass: 2 warm-up calls, then `reps` timed calls.
                        const char* kernel_old = "";
                        std::vector<double> t[3];
                        for (int pass = 0; pass < 3; ++pass) {
                            const bool as_chunk = pass == 1;
                            for (int r = -2; r < reps; ++r) {
                                k_flush<<<1024, 256>>>(d_flush, static_cast<int64_t>(flush_words), d_flush_out);
                                sync("flush");
                                const auto t0 = std::chrono::steady_clock::now();
                                if (as_chunk || !ab) {
                                    call(m, p, as_chunk ? c_new : c_old, as_chunk);
                                    if (!as_chunk) kernel_old = fast.last_shape;
                                } else {
                                    call_on(*base, m, p, c_old, true);
                                    kernel_old = base->last_shape;
                                }
                                sync("timed call");
                                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                                if (r >= 0) t[pass].push_back(us);
                            }
                            std::sort(t[pass].begin(), t[pass].end());
                        }
                        const double old_min = std::min(t[0].front(), t[2].front());
                        std::printf("bench %s rows %d route %s old1 %.1f new %.1f old2 %.1f (minimum, us) ratio %.4f median %.1f %.1f %.1f kernel_new %s kernel_old %s\n", m.name, tokens,
                                    skew ? "skew" : "uniform", t[0].front(), t[1].front(), t[2].front(), t[1].front() / old_min, t[0][t[0].size() / 2],
                                    t[1][t[1].size() / 2], t[2][t[2].size() / 2], fast.e2.last_name, kernel_old);
                    }
                    cudaFree(p.d_rowtok);
                }
            }
        }
        std::printf(bad ? "CARD_TEST_FAIL\n" : "CARD_TEST_PASS\n");
        return bad;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_e2_card: %s\n", e.what());
        std::printf("CARD_TEST_FAIL\n");
        return 2;
    }
}
