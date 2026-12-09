// Element formulas of the draft model (mtp.safetensors) that host code and device code share, and the host-side
// preparation of its derived weights. The device kernels (kernels/draft_ref_kernels.cuh) call the MX_HD functions
// of this file, so the host tests of these functions test the arithmetic of the kernels.
// Rules and sources: docs/DRAFT_MODEL.md, sections 2 and 3.
#pragma once
#include <math.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "core/hd.hpp"
#include "core/numeric.hpp"

namespace mx::spec {

// Fixed dimensions of the draft model (config.json, mtp_config; header of mtp.safetensors).
struct Draft {
    static constexpr int kHidden = 2304;
    static constexpr int kLayers = 3;
    static constexpr int kHeads = 24;
    static constexpr int kKvHeads = 8;
    static constexpr int kHeadDim = 128;
    static constexpr int kQDim = kHeads * kHeadDim;        // 3072
    static constexpr int kKvDim = kKvHeads * kHeadDim;     // 1024
    static constexpr int kInter = 9216;
    static constexpr int kWindow = 1024;                   // context positions before the block that a local layer reads
    static constexpr int kBlock = 8;                       // 1 anchor + 7 masks
    static constexpr int kSteps = kBlock - 1;              // draft tokens of one block forward
    static constexpr int kRank = 256;                      // markov_rank
    static constexpr int kTaps = 4;                        // target_layer_ids 5, 23, 41, 48
    static constexpr int kFuseRows = kLayers + 1;          // fuse_weight rows: one per layer, the last for the recurrent head
    static constexpr int kRnnIn = 2 * kRank + 2 * kHidden; // 5120 = [state, previous token, hidden, f_rnn]
    static constexpr int kRnnOut = 3 * kRank;              // 768 = [gate, candidate, output]
    static constexpr float kRmsEps = 1e-6f;
    static constexpr double kRopeTheta = 1000000.0;
    static constexpr float kLogitCap = 30.0f;
    // Entry of the hidden dump of the reference engine (RefEngine::set_hidden_dump) for each tap:
    // dump entry 0 is the embedding, entry 1 + v the running block after layer application v, entry 49 the final
    // normalised hidden state. Tap t < 48 is the running block at the entry of application t = dump entry t.
    static constexpr int kTapDumpEntry[kTaps] = {5, 23, 41, 49};
};
constexpr bool draft_layer_is_local(int layer) { return layer == 0 || layer == 2; }   // local_layer_ids [0, 2]

// FP32 -> BF16 -> FP32 (round to nearest, ties to even).
MX_HD inline float round_bf16(float x) { return bf16_to_f32(f32_to_bf16(x)); }

// Dense MLP activation: silu(gate) * up in FP32, one rounding. silu(g) = g / (1 + exp(-g)).
MX_HD inline uint16_t silu_mul(uint16_t gate, uint16_t up) {
    const float g = bf16_to_f32(gate);
    const float silu = g / (1.0f + expf(-g));
    return f32_to_bf16(silu * bf16_to_f32(up));
}

// Recurrent head, one element. raw_*: FP32 outputs of rnn_proj for the gate, candidate and output parts;
// state: BF16 state of the step before. Each operation rounds to BF16, as the BF16 tensor operations of the
// reference do.
struct MarkovElem {
    uint16_t state;    // new state
    uint16_t latent;   // tanh(output), the input of the folded head
};
MX_HD inline MarkovElem markov_gate_elem(float raw_gate, float raw_cand, float raw_out, uint16_t state_bf16) {
    float gate = round_bf16(raw_gate);
    float cand = round_bf16(raw_cand);
    const float out = round_bf16(raw_out);
    const float state = bf16_to_f32(state_bf16);
    gate = round_bf16(1.0f / (1.0f + expf(-gate)));
    cand = round_bf16(tanhf(cand));
    const float keep = round_bf16(gate * state);
    const float update = round_bf16(round_bf16(1.0f - gate) * cand);
    MarkovElem r;
    r.state = f32_to_bf16(keep + update);
    r.latent = f32_to_bf16(tanhf(out));
    return r;
}

// Draft logit of one token: bf16(cap * tanh(bf16(base + bias) / cap)); bias = bf16(bias_sum + fold_bias).
MX_HD inline uint16_t draft_logit(uint16_t base, float bias_sum, uint16_t fold_bias, float cap) {
    const float bias = round_bf16(bias_sum + bf16_to_f32(fold_bias));
    float x = round_bf16(bf16_to_f32(base) + bias);
    x = x / cap;
    x = tanhf(x);
    x = x * cap;
    return f32_to_bf16(x);
}

// Rotation of one value pair (first half value x1, second half value x2 of a head) by the angle of its frequency.
struct RopePair {
    float o1, o2;
};
MX_HD inline RopePair rope_rotate(float x1, float x2, float cosv, float sinv) {
    RopePair r;
    r.o1 = x1 * cosv - x2 * sinv;
    r.o2 = x2 * cosv + x1 * sinv;
    return r;
}

// ---------------------------------------------------------------------------------------------------------------
// Host functions (no device attribute; device code does not call them).

// Row of the rotary table for one position: 64 cosines then 64 sines, FP32.
// inv_freq[i] = 1 / theta^(2 i / 128) in FP32; angle = position * inv_freq[i] in FP32.
inline void rope_row(int64_t position, float* cos_sin /* [kHeadDim] */) {
    const int half = Draft::kHeadDim / 2;
    for (int i = 0; i < half; ++i) {
        const float expo = static_cast<float>(2 * i) / static_cast<float>(Draft::kHeadDim);
        const float inv_freq = 1.0f / powf(static_cast<float>(Draft::kRopeTheta), expo);
        const float angle = static_cast<float>(position) * inv_freq;
        cos_sin[i] = cosf(angle);
        cos_sin[half + i] = sinf(angle);
    }
}

// fuse_alpha = softmax of each row of fuse_weight (BF16 [rows, taps]) in FP32.
inline std::vector<float> fuse_alpha(const uint16_t* fuse_weight, int rows, int taps) {
    std::vector<float> a(static_cast<size_t>(rows) * static_cast<size_t>(taps));
    for (int r = 0; r < rows; ++r) {
        float m = -INFINITY;
        for (int t = 0; t < taps; ++t) m = fmaxf(m, bf16_to_f32(fuse_weight[r * taps + t]));
        float sum = 0.0f;
        for (int t = 0; t < taps; ++t) {
            const float e = expf(bf16_to_f32(fuse_weight[r * taps + t]) - m);
            a[static_cast<size_t>(r * taps + t)] = e;
            sum += e;
        }
        for (int t = 0; t < taps; ++t) a[static_cast<size_t>(r * taps + t)] /= sum;
    }
    return a;
}

// Double to BF16, one rounding to nearest, ties to even (no step through FP32).
inline uint16_t f64_to_bf16(double v) {
    if (v != v) return 0x7fc0u;
    const float f = static_cast<float>(v);            // nearest FP32
    uint16_t h = f32_to_bf16(f);                       // candidate (can be wrong by one step: double rounding)
    // Compare the two neighbours of the candidate with the exact value.
    const double c = bf16_to_f32(h);
    if (c == v || c - c != 0.0) return h;              // exact, or infinity
    const uint16_t other = static_cast<uint16_t>((c < v) == ((h & 0x8000u) == 0u) ? h + 1 : h - 1);
    const double o = bf16_to_f32(other);
    if (o - o != 0.0) return h;                        // the neighbour is infinity: keep the finite candidate
    const double dc = c > v ? c - v : v - c;
    const double d_other = o > v ? o - v : v - o;
    if (d_other < dc) return other;
    if (d_other == dc) return (h & 1u) ? other : h;    // tie: the even one
    return h;
}

// Split of rnn_proj.weight [768, 5120] (BF16, row-major) by columns:
//   step part    [768, 512]:  columns 0..511    (state, embedding of the previous token)
//   context part [768, 4608]: columns 512..5119 (hidden state of the mask position, f_rnn)
inline void split_rnn_proj(const uint16_t* w, std::vector<uint16_t>& step, std::vector<uint16_t>& context) {
    const int ns = 2 * Draft::kRank, nc = 2 * Draft::kHidden;
    step.resize(static_cast<size_t>(Draft::kRnnOut) * static_cast<size_t>(ns));
    context.resize(static_cast<size_t>(Draft::kRnnOut) * static_cast<size_t>(nc));
    for (int r = 0; r < Draft::kRnnOut; ++r) {
        const uint16_t* row = w + static_cast<int64_t>(r) * Draft::kRnnIn;
        for (int c = 0; c < ns; ++c) step[static_cast<size_t>(r) * static_cast<size_t>(ns) + static_cast<size_t>(c)] = row[c];
        for (int c = 0; c < nc; ++c) context[static_cast<size_t>(r) * static_cast<size_t>(nc) + static_cast<size_t>(c)] = row[ns + c];
    }
}

// Folded head of the recurrent correction, rows [row_begin, row_end) of the unembedding:
//   fold_weight[v, r] = bf16(sum_h unembed[v, h] * hidden_out_weight[h, r])   (FP64 sum, ascending h)
//   fold_bias[v]      = bf16(sum_h unembed[v, h] * hidden_out_bias[h])
// unembed: BF16 [rows, hidden]; hidden_out_weight: BF16 [hidden, rank]; hidden_out_bias: BF16 [hidden].
inline void fold_head_rows(const uint16_t* unembed, const uint16_t* hidden_out_weight, const uint16_t* hidden_out_bias, int hidden,
                           int rank, int64_t row_begin, int64_t row_end, uint16_t* fold_weight, uint16_t* fold_bias) {
    if (hidden < 1 || rank < 1 || row_begin < 0 || row_end < row_begin) throw std::invalid_argument("fold_head_rows: bad arguments");
    std::vector<double> proj(static_cast<size_t>(hidden) * static_cast<size_t>(rank)), bias(static_cast<size_t>(hidden));
    for (size_t i = 0; i < proj.size(); ++i) proj[i] = bf16_to_f32(hidden_out_weight[i]);
    for (int h = 0; h < hidden; ++h) bias[static_cast<size_t>(h)] = bf16_to_f32(hidden_out_bias[h]);
    std::vector<double> acc(static_cast<size_t>(rank));
    for (int64_t v = row_begin; v < row_end; ++v) {
        const uint16_t* u = unembed + v * hidden;
        for (double& a : acc) a = 0.0;
        double b = 0.0;
        for (int h = 0; h < hidden; ++h) {
            const double x = bf16_to_f32(u[h]);
            const double* p = proj.data() + static_cast<size_t>(h) * static_cast<size_t>(rank);
            for (int r = 0; r < rank; ++r) acc[static_cast<size_t>(r)] += x * p[r];
            b += x * bias[static_cast<size_t>(h)];
        }
        for (int r = 0; r < rank; ++r) fold_weight[v * rank + r] = f64_to_bf16(acc[static_cast<size_t>(r)]);
        fold_bias[v] = f64_to_bf16(b);
    }
}

// Key positions of the committed context that one draft block reads from the cache of a layer.
// The block starts at position `len` (= number of committed context positions). A local layer reads the last
// kWindow context positions, a global layer all of them. The block also reads its own kBlock keys (all of them,
// in both directions) from the block buffer.
struct DraftKeyRange {
    int64_t lo, hi;   // context positions lo..hi - 1
};
constexpr DraftKeyRange draft_context_keys(int64_t len, bool local) {
    return {local && len > Draft::kWindow ? len - Draft::kWindow : 0, len};
}

// Bytes of the per-stream state of the draft model (BF16 K and V of 8 heads x 128 values = 4,096 B per layer and
// position): the global layer grows with the context; the two local layers hold a ring of kWindow positions.
struct DraftStateBytes {
    static constexpr int64_t kPerLayerPosition = 2 * static_cast<int64_t>(Draft::kKvDim) * 2;   // 4,096
    static constexpr int64_t kGlobalPerToken = kPerLayerPosition;                                // 4,096 (layer 1)
    static constexpr int64_t kLocalRings = 2 * static_cast<int64_t>(Draft::kWindow) * kPerLayerPosition;   // 8,388,608
    static constexpr int64_t kFRnn = Draft::kHidden * 2;                                         // 4,608
};

}  // namespace mx::spec
