#include "qwen4_common.h"

// =============================================================================
// Qwen Sparse Attention (QSA) + Indexer + Partial MRoPE (10/40 layers + MTP)
// =============================================================================

struct QsaPrepArgs {
    int T;             // sequence length (1 for decode, chunk for prefill)
    int pos_offset;    // starting position in KV / indexer cache
    int n_q_heads;     // 16
    int n_kv_heads;    // 2
    int head_dim;      // 256
    int rotary_dim;    // 64
    int idx_q_heads;   // 4
    int idx_head_dim;  // 128
    float rope_theta;  // 1e7
    float eps;         // 1e-6
};

// Apply NeoX half-split partial RoPE in-place on vec[0 .. rotary_dim-1] (rotary_dim=64, 32 pairs).
inline void apply_partial_rope_64_simd(thread float v_rot[2], int pair_idx, int pos, float rope_theta) {
    // pair_idx in [0..31], v_rot[0] = vec[pair_idx], v_rot[1] = vec[pair_idx + 32]
    const float inv_freq = pow(rope_theta, -float(pair_idx * 2) / 64.0f);
    const float ang = float(pos) * inv_freq;
    const float c = cos(ang);
    const float s = sin(ang);
    const float x0 = v_rot[0];
    const float x1 = v_rot[1];
    v_rot[0] = x0 * c - x1 * s;
    v_rot[1] = x1 * c + x0 * s;
}

// Fused QSA Q/Gate split + q_norm + k_norm + Partial RoPE(64) + BF16 KV cache write
// + Indexer Q norm + Partial RoPE(64) + raw Indexer K write!
// Grid: (n_q_heads + n_kv_heads + idx_q_heads + 1, T, 1) = (23, T, 1), TG: (32, 1, 1)
//   block 0..15  : Q head h (splits q_proj_out [h*512 + 0..255] & gate [h*512 + 256..511])
//   block 16..17 : KV head kh (k_norm + RoPE -> K_cache[pos], copy V -> V_cache[pos])
//   block 18..21 : Indexer Q head ih (index_q_norm + RoPE -> idx_q_out[t, ih])
//   block 22     : Raw Indexer K (copy idx_qk[t, 4*128..] -> idx_k_cache[pos])
kernel void qwen4_qsa_qkv_prep_kernel(
    device bfloat* q_out [[buffer(0)]],           // [T, 16, 256]
    device bfloat* gate_out [[buffer(1)]],        // [T, 16, 256]
    device bfloat* k_cache [[buffer(2)]],         // [max_len, 2, 256]
    device bfloat* v_cache [[buffer(3)]],         // [max_len, 2, 256]
    device bfloat* idx_q_out [[buffer(4)]],       // [T, 4, 128]
    device bfloat* idx_k_cache [[buffer(5)]],     // [max_len, 128]
    const device bfloat* q_proj_in [[buffer(6)]], // [T, 16, 512]
    const device bfloat* k_proj_in [[buffer(7)]], // [T, 2, 256]
    const device bfloat* v_proj_in [[buffer(8)]], // [T, 2, 256]
    const device bfloat* idx_qk_in [[buffer(9)]], // [T, 5, 128]
    const device float* q_norm_sc [[buffer(10)]], // [256] FP32 (1+w)
    const device float* k_norm_sc [[buffer(11)]], // [256] FP32 (1+w)
    const device float* iq_norm_sc [[buffer(12)]],// [128] FP32 (1+w)
    constant QsaPrepArgs& args [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int blk = int(tgid.x);
    const int t = int(tgid.y);
    if (t >= args.T) return;

    const int pos = args.pos_offset + t;
    const int D = args.head_dim;       // 256 (8 elems/lane)
    const int ID = args.idx_head_dim;  // 128 (4 elems/lane)

    if (blk < args.n_q_heads) {
        const int h = blk;
        const device bfloat* src_q = q_proj_in + (size_t(t) * size_t(args.n_q_heads) + size_t(h)) * size_t(2 * D);
        const device bfloat* src_g = src_q + D;
        device bfloat* dst_q = q_out + (size_t(t) * size_t(args.n_q_heads) + size_t(h)) * size_t(D);
        device bfloat* dst_g = gate_out + (size_t(t) * size_t(args.n_q_heads) + size_t(h)) * size_t(D);

        // Copy gate and load Q (strided by 32 so lane owns indices lane, lane+32, lane+64, ...)
        float qv[8];
        float sq = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            dst_g[d] = src_g[d];
            qv[i] = float(src_q[d]);
            sq += qv[i] * qv[i];
        }
        const float inv = rsqrt(simd_sum(sq) / float(D) + args.eps);
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(bfloat((qv[i] * inv) * q_norm_sc[d]));
        }
        // Apply partial RoPE on d in [0..63]: pair (lane, lane + 32) = (qv[0], qv[1])!
        float rot[2] = {qv[0], qv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        qv[0] = rot[0];
        qv[1] = rot[1];
        for (int i = 0; i < 8; ++i) {
            dst_q[int(lane) + i * 32] = bfloat(qv[i]);
        }
        return;
    }

    if (blk < args.n_q_heads + args.n_kv_heads) {
        const int kh = blk - args.n_q_heads;
        const device bfloat* src_k = k_proj_in + (size_t(t) * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);
        const device bfloat* src_v = v_proj_in + (size_t(t) * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);
        device bfloat* dst_k = k_cache + (size_t(pos) * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);
        device bfloat* dst_v = v_cache + (size_t(pos) * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);

        float kv[8];
        float sq = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            dst_v[d] = src_v[d];
            kv[i] = float(src_k[d]);
            sq += kv[i] * kv[i];
        }
        const float inv = rsqrt(simd_sum(sq) / float(D) + args.eps);
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            kv[i] = float(bfloat((kv[i] * inv) * k_norm_sc[d]));
        }
        float rot[2] = {kv[0], kv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        kv[0] = rot[0];
        kv[1] = rot[1];
        for (int i = 0; i < 8; ++i) {
            dst_k[int(lane) + i * 32] = bfloat(kv[i]);
        }
        return;
    }

    const int idx_blk = blk - (args.n_q_heads + args.n_kv_heads);
    if (idx_blk < args.idx_q_heads) {
        const int ih = idx_blk;
        const device bfloat* src = idx_qk_in + (size_t(t) * size_t(args.idx_q_heads + 1) + size_t(ih)) * size_t(ID);
        device bfloat* dst = idx_q_out + (size_t(t) * size_t(args.idx_q_heads) + size_t(ih)) * size_t(ID);
        float qv[4];
        float sq = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(src[d]);
            sq += qv[i] * qv[i];
        }
        const float inv = rsqrt(simd_sum(sq) / float(ID) + args.eps);
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(bfloat((qv[i] * inv) * iq_norm_sc[d]));
        }
        float rot[2] = {qv[0], qv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        qv[0] = rot[0];
        qv[1] = rot[1];
        for (int i = 0; i < 4; ++i) {
            dst[int(lane) + i * 32] = bfloat(qv[i]);
        }
        return;
    }

    if (idx_blk == args.idx_q_heads) {
        const device bfloat* src = idx_qk_in + (size_t(t) * size_t(args.idx_q_heads + 1) + size_t(args.idx_q_heads)) * size_t(ID);
        device bfloat* dst = idx_k_cache + size_t(pos) * size_t(ID);
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + i * 32;
            dst[d] = src[d];
        }
    }
}

struct PoolIndexArgs {
    int start_block;
    int num_blocks;
    int compress_ratio;  // 4
    int idx_head_dim;    // 128
    float rope_theta;    // 1e7
    float eps;           // 1e-6
};

// Pool 4 raw index keys -> mean(FP32)->BF16 -> index_k_norm -> Partial RoPE at block*4 -> pooled_k_cache!
// Grid: (num_blocks, 1, 1), TG: (32, 1, 1)
kernel void qwen4_qsa_pool_index_keys_kernel(
    device bfloat* pooled_k_cache [[buffer(0)]],  // [max_blocks, 128]
    const device bfloat* raw_k_cache [[buffer(1)]], // [max_len, 128]
    const device float* ik_norm_sc [[buffer(2)]], // [128] FP32 (1+w)
    constant PoolIndexArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int bi = int(tgid);
    if (bi >= args.num_blocks) return;

    const int blk = args.start_block + bi;
    const int raw_pos0 = blk * args.compress_ratio;
    const int ID = args.idx_head_dim;  // 128
    const float inv_r = 1.0f / float(args.compress_ratio);

    float kv[4];
    float sq = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int d = int(lane) + i * 32;
        float sum = 0.0f;
        for (int r = 0; r < args.compress_ratio; ++r) {
            sum += float(raw_k_cache[size_t(raw_pos0 + r) * size_t(ID) + size_t(d)]);
        }
        kv[i] = float(bfloat(sum * inv_r));
        sq += kv[i] * kv[i];
    }
    const float inv = rsqrt(simd_sum(sq) / float(ID) + args.eps);
    for (int i = 0; i < 4; ++i) {
        const int d = int(lane) + i * 32;
        kv[i] = float(bfloat((kv[i] * inv) * ik_norm_sc[d]));
    }
    float rot[2] = {kv[0], kv[1]};
    apply_partial_rope_64_simd(rot, int(lane), raw_pos0, args.rope_theta);
    kv[0] = rot[0];
    kv[1] = rot[1];
    device bfloat* dst = pooled_k_cache + size_t(blk) * size_t(ID);
    for (int i = 0; i < 4; ++i) {
        dst[int(lane) + i * 32] = bfloat(kv[i]);
    }
}

// =============================================================================
// QSA Indexer Block Scoring & Exact Radix Top-512 Selection (for key_len >= 2052)
// =============================================================================

struct IndexerScoreArgs {
    int T;              // number of query rows
    int pos_offset;     // query_pos = pos_offset + t
    int max_blocks;     // total complete blocks in pooled_k_cache
    int idx_q_heads;    // 4
    int idx_head_dim;   // 128
    int compress_ratio; // 4
    int block_topk;     // 512
};

// Compute FP32 block scores[t, b] = sum_{h=0..3} max(dot(iq[t, h], pk[b]), 0) / sqrt(128).
// Grid: ((max_blocks + 3) / 4, T, 1), TG: (128, 1, 1) (4 simdgroups = 4 blocks per TG)
kernel void qwen4_qsa_indexer_scores_kernel(
    device float* scores_out [[buffer(0)]],        // [T, max_blocks] FP32
    const device bfloat* idx_q [[buffer(1)]],      // [T, 4, 128]
    const device bfloat* pooled_k [[buffer(2)]],   // [max_blocks, 128]
    constant IndexerScoreArgs& args [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int b = int(tgid.x) * 4 + int(sg);
    const int t = int(tgid.y);
    if (b >= args.max_blocks || t >= args.T) return;

    const int valid_blocks = (args.pos_offset + t + 1) / args.compress_ratio;
    if (b >= valid_blocks) {
        if (lane == 0) scores_out[size_t(t) * size_t(args.max_blocks) + size_t(b)] = -INFINITY;
        return;
    }

    const int ID = args.idx_head_dim;  // 128 -> 4 elems/lane
    const device bfloat* pk = pooled_k + size_t(b) * size_t(ID);
    const float k0 = float(pk[lane * 4 + 0]);
    const float k1 = float(pk[lane * 4 + 1]);
    const float k2 = float(pk[lane * 4 + 2]);
    const float k3 = float(pk[lane * 4 + 3]);

    float total = 0.0f;
    for (int h = 0; h < args.idx_q_heads; ++h) {
        const device bfloat* iq = idx_q + (size_t(t) * size_t(args.idx_q_heads) + size_t(h)) * size_t(ID);
        float dot = float(iq[lane * 4 + 0]) * k0 + float(iq[lane * 4 + 1]) * k1 +
                    float(iq[lane * 4 + 2]) * k2 + float(iq[lane * 4 + 3]) * k3;
        dot = simd_sum(dot);
        if (lane == 0) {
            total += (isnan(dot) ? dot : (dot > 0.0f ? dot : 0.0f));
        }
    }
    if (lane == 0) {
        scores_out[size_t(t) * size_t(args.max_blocks) + size_t(b)] = total * rsqrt(float(ID));
    }
}

// Exact 4-pass radix Top-512 block selection per query row (matches MLX/oMLX tie-breaking!).
// Outputs sorted winning block indices sel_blocks[t, 0..511] (int32).
// Supports up to 32768 blocks (= 131,072 tokens) per row with TG=1024, PER<=32!
// Grid: (T, 1, 1), TG: (1024, 1, 1)
kernel void qwen4_qsa_indexer_topk_kernel(
    device int* sel_blocks [[buffer(0)]],       // [T, block_topk]
    const device float* scores [[buffer(1)]],   // [T, max_blocks]
    constant IndexerScoreArgs& args [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int t = int(tgid);
    if (t >= args.T) return;

    const int n = (args.pos_offset + t + 1) / args.compress_ratio;
    const int K = args.block_topk;  // 512
    device int* out_row = sel_blocks + size_t(t) * size_t(K);
    if (n <= K) {
        // Dense row: no sparse selection needed (attention kernel checks valid_blocks <= K)
        return;
    }

    const device float* sc_row = scores + size_t(t) * size_t(args.max_blocks);
    constexpr uint TG = 1024;
    const uint per = min(32u, (uint(n) + TG - 1u) / TG);

    threadgroup atomic_uint hist[256];
    threadgroup uint decided[2];
    threadgroup uint sg_counts[32];

    uint keys[32];
    for (uint j = 0; j < per; ++j) {
        const uint e = j * TG + tid;
        if (int(e) < n) {
            const float s = sc_row[e];
            // Valid scores are >= 0.0f or NaN; map to ascending unsigned order key.
            keys[j] = isnan(s) ? 0xFFFFFFFFu : as_type<uint>(max(s, 0.0f));
        } else {
            keys[j] = 0u;
        }
    }

    uint prefix = 0u;
    uint remaining = uint(K);
    for (uint pass = 0; pass < 4; ++pass) {
        const uint shift = 24u - 8u * pass;
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < per; ++j) {
            const uint e = j * TG + tid;
            if (int(e) < n && (pass == 0 || (keys[j] >> (shift + 8u)) == prefix)) {
                atomic_fetch_add_explicit(&hist[(keys[j] >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            uint counts[8];
            uint owned = 0u;
            for (uint j = 0; j < 8; ++j) {
                counts[j] = atomic_load_explicit(&hist[8u * lane + j], memory_order_relaxed);
                owned += counts[j];
            }
            const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
            if (above < remaining && remaining <= above + owned) {
                uint acc = above;
                for (int j = 7; j >= 0; --j) {
                    if (acc + counts[j] >= remaining) {
                        decided[0] = (prefix << 8) | (8u * lane + uint(j));
                        decided[1] = remaining - acc;
                        break;
                    }
                    acc += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = decided[0];
        remaining = decided[1];
    }

    const uint threshold = prefix;
    const uint skip = atomic_load_explicit(&hist[threshold & 255u], memory_order_relaxed) - remaining;

    // Determine winning blocks (highest-index ties win when skip > 0) and compact in ascending order!
    uint write_base = 0u;
    uint tie_carry = 0u;
    for (uint j = 0; j < per; ++j) {
        const uint e = j * TG + tid;
        const bool in_bounds = (int(e) < n);
        bool hit = false;
        if (skip == 0u) {
            hit = in_bounds && (keys[j] >= threshold);
        } else {
            const uint is_tie = uint(in_bounds && (keys[j] == threshold));
            const uint sg_t = simd_sum(is_tie);
            if (lane == 0) sg_counts[sg] = sg_t;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint v = sg_counts[lane];
            const uint before_t = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
            const uint rank_t = tie_carry + before_t + simd_prefix_exclusive_sum(is_tie);
            tie_carry += simd_sum(v);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            hit = in_bounds && (keys[j] > threshold || (is_tie != 0u && rank_t >= skip));
        }
        const uint h_u = uint(hit);
        const uint sg_h = simd_sum(h_u);
        if (lane == 0) sg_counts[sg] = sg_h;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint vh = sg_counts[lane];
        const uint before_h = simd_shuffle(simd_prefix_exclusive_sum(vh), sg);
        const uint rank_h = write_base + before_h + simd_prefix_exclusive_sum(h_u);
        write_base += simd_sum(vh);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hit && int(rank_h) < K) {
            out_row[rank_h] = int(e);
        }
    }
}

// =============================================================================
// QSA Decode Split-K FlashAttention & Prefill FlashAttention (head_dim=256, GQA 8:1)
// =============================================================================

struct QsaDecodeArgs {
    int n_q_heads;      // 16
    int n_kv_heads;     // 2
    int head_dim;       // 256
    int kv_len;         // total cached tokens including current token
    int num_splits;     // 1..16
    int use_sparse;     // 1 if (kv_len / 4) > 512, else 0
    int block_topk;     // 512
    int compress_ratio; // 4
    float scale;        // 1 / sqrt(256) = 0.0625
};

// Split-K FlashDecode for 1 query row (head_dim=256, 8 elems/lane in 1 simdgroup).
// Grid: (num_splits, n_q_heads, 1), TG: (32, 1, 1)
kernel void qwen4_qsa_decode_splitk_kernel(
    device float* partial_o [[buffer(0)]],       // [n_q_heads, num_splits, 256] FP32
    device float* partial_ml [[buffer(1)]],      // [n_q_heads, num_splits, 2] FP32 (max, sum_exp)
    const device bfloat* q_in [[buffer(2)]],     // [n_q_heads, 256]
    const device bfloat* k_cache [[buffer(3)]],  // [kv_len, n_kv_heads, 256]
    const device bfloat* v_cache [[buffer(4)]],  // [kv_len, n_kv_heads, 256]
    const device int* sel_blocks [[buffer(5)]],  // [block_topk] (used if use_sparse == 1)
    constant QsaDecodeArgs& args [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int sp = int(tgid.x);
    const int qh = int(tgid.y);
    if (sp >= args.num_splits || qh >= args.n_q_heads) return;

    const int kh = qh / (args.n_q_heads / args.n_kv_heads);  // 8:1 -> qh >> 3
    const int D = args.head_dim;  // 256
    const int gqa_kv_stride = args.n_kv_heads * D;

    const int complete_tokens = (args.kv_len / args.compress_ratio) * args.compress_ratio;
    const int tail_tokens = args.kv_len - complete_tokens;
    const int total_attended = args.use_sparse
                                   ? (args.block_topk * args.compress_ratio + tail_tokens)
                                   : args.kv_len;

    const int per_split = (total_attended + args.num_splits - 1) / args.num_splits;
    const int i0 = sp * per_split;
    const int i1 = min(total_attended, i0 + per_split);

    const device bfloat* q_ptr = q_in + size_t(qh) * size_t(D);
    float qv[8];
    for (int i = 0; i < 8; ++i) qv[i] = float(q_ptr[lane * 8 + i]) * args.scale;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -INFINITY;
    float l_val = 0.0f;

    const int sparse_main = args.block_topk * args.compress_ratio;
    for (int idx = i0; idx < i1; ++idx) {
        int pos = idx;
        if (args.use_sparse) {
            if (idx < sparse_main) {
                pos = sel_blocks[idx >> 2] * 4 + (idx & 3);
            } else {
                pos = complete_tokens + (idx - sparse_main);
            }
        }
        const size_t kv_off = size_t(pos) * size_t(gqa_kv_stride) + size_t(kh * D) + size_t(lane * 8);
        const device bfloat* kp = k_cache + kv_off;
        const device bfloat* vp = v_cache + kv_off;

        float dot = 0.0f;
        for (int i = 0; i < 8; ++i) dot = fma(qv[i], float(kp[i]), dot);
        const float score = simd_sum(dot);

        const float m_new = max(m_val, score);
        const float alpha = exp(m_val - m_new);
        const float p = exp(score - m_new);
        l_val = l_val * alpha + p;
        for (int i = 0; i < 8; ++i) {
            acc[i] = fma(acc[i], alpha, p * float(vp[i]));
        }
        m_val = m_new;
    }

    const size_t po_off = (size_t(qh) * size_t(args.num_splits) + size_t(sp)) * size_t(D) + size_t(lane * 8);
    for (int i = 0; i < 8; ++i) partial_o[po_off + i] = acc[i];
    if (lane == 0) {
        const size_t ml_off = (size_t(qh) * size_t(args.num_splits) + size_t(sp)) * 2ULL;
        partial_ml[ml_off + 0] = m_val;
        partial_ml[ml_off + 1] = l_val;
    }
}

// Split-K Reduce + Fused Output Sigmoid Gate: out[qh, d] = (o[qh, d] / l) * sigmoid(gate[qh, d])
// Grid: (n_q_heads, 1, 1), TG: (32, 1, 1)
kernel void qwen4_qsa_decode_reduce_kernel(
    device bfloat* out [[buffer(0)]],             // [n_q_heads * 256]
    const device float* partial_o [[buffer(1)]],  // [n_q_heads, num_splits, 256]
    const device float* partial_ml [[buffer(2)]], // [n_q_heads, num_splits, 2]
    const device bfloat* gate_in [[buffer(3)]],   // [n_q_heads * 256]
    constant QsaDecodeArgs& args [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int qh = int(tgid);
    if (qh >= args.n_q_heads) return;

    const int D = args.head_dim;  // 256
    float m_max = -INFINITY;
    for (int sp = 0; sp < args.num_splits; ++sp) {
        const float ms = partial_ml[(size_t(qh) * size_t(args.num_splits) + size_t(sp)) * 2ULL];
        m_max = max(m_max, ms);
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float l_sum = 0.0f;
    for (int sp = 0; sp < args.num_splits; ++sp) {
        const size_t ml_off = (size_t(qh) * size_t(args.num_splits) + size_t(sp)) * 2ULL;
        const float ms = partial_ml[ml_off + 0];
        const float ls = partial_ml[ml_off + 1];
        if (ls <= 0.0f) continue;
        const float scale = exp(ms - m_max);
        l_sum += ls * scale;
        const size_t po_off = (size_t(qh) * size_t(args.num_splits) + size_t(sp)) * size_t(D) + size_t(lane * 8);
        for (int i = 0; i < 8; ++i) acc[i] = fma(partial_o[po_off + i], scale, acc[i]);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const size_t base = size_t(qh) * size_t(D) + size_t(lane * 8);
    for (int i = 0; i < 8; ++i) {
        const float g = fast_sigmoid(float(gate_in[base + i]));
        out[base + i] = bfloat((acc[i] * inv_l) * g);
    }
}

struct QsaPrefillArgs {
    int T;              // query length
    int pos_offset;     // starting query position (causal limit for row t is pos_offset + t + 1)
    int n_q_heads;      // 16
    int n_kv_heads;     // 2
    int head_dim;       // 256
    int block_topk;     // 512
    int compress_ratio; // 4
    int has_sparse;     // 1 if any row has (pos_offset + t + 1) / 4 > 512
    float scale;        // 0.0625
};

// Causal FlashAttention Prefill (head_dim=256, GQA 8:1, fused * sigmoid(gate))
// Handles BOTH dense rows (complete_blocks <= 512) AND sparse rows (sel_blocks[t, 0..511] + tail)!
// 4 simdgroups/TG = 4 query rows per TG per head.
// Grid: (n_q_heads, (T + 3) / 4, 1), TG: (128, 1, 1)
kernel void qwen4_qsa_prefill_flash_kernel(
    device bfloat* out [[buffer(0)]],             // [T, n_q_heads * 256]
    const device bfloat* q_in [[buffer(1)]],      // [T, n_q_heads * 256]
    const device bfloat* gate_in [[buffer(2)]],   // [T, n_q_heads * 256]
    const device bfloat* k_cache [[buffer(3)]],   // [pos_offset + T, n_kv_heads, 256]
    const device bfloat* v_cache [[buffer(4)]],   // [pos_offset + T, n_kv_heads, 256]
    const device int* sel_blocks [[buffer(5)]],   // [T, block_topk]
    constant QsaPrefillArgs& args [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int qh = int(tgid.x);
    const int t = int(tgid.y) * 4 + int(sg);
    if (qh >= args.n_q_heads || t >= args.T) return;

    const int kh = qh / (args.n_q_heads / args.n_kv_heads);
    const int D = args.head_dim;  // 256
    const int gqa_kv_stride = args.n_kv_heads * D;

    const int kv_len = args.pos_offset + t + 1;
    const int complete_blocks = kv_len / args.compress_ratio;
    const bool use_sparse = (args.has_sparse != 0) && (complete_blocks > args.block_topk);
    const int complete_tokens = complete_blocks * args.compress_ratio;
    const int tail_tokens = kv_len - complete_tokens;
    const int sparse_main = args.block_topk * args.compress_ratio;
    const int total_attended = use_sparse ? (sparse_main + tail_tokens) : kv_len;

    const size_t q_base = (size_t(t) * size_t(args.n_q_heads) + size_t(qh)) * size_t(D) + size_t(lane * 8);
    float qv[8];
    for (int i = 0; i < 8; ++i) qv[i] = float(q_in[q_base + i]) * args.scale;

    const device int* row_sel = use_sparse ? (sel_blocks + size_t(t) * size_t(args.block_topk)) : nullptr;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int idx = 0; idx < total_attended; ++idx) {
        int pos = idx;
        if (use_sparse) {
            if (idx < sparse_main) {
                pos = row_sel[idx >> 2] * 4 + (idx & 3);
            } else {
                pos = complete_tokens + (idx - sparse_main);
            }
        }
        const size_t kv_off = size_t(pos) * size_t(gqa_kv_stride) + size_t(kh * D) + size_t(lane * 8);
        const device bfloat* kp = k_cache + kv_off;
        const device bfloat* vp = v_cache + kv_off;

        float dot = 0.0f;
        for (int i = 0; i < 8; ++i) dot = fma(qv[i], float(kp[i]), dot);
        const float score = simd_sum(dot);

        const float m_new = max(m_val, score);
        const float alpha = exp(m_val - m_new);
        const float p = exp(score - m_new);
        l_val = l_val * alpha + p;
        for (int i = 0; i < 8; ++i) {
            acc[i] = fma(acc[i], alpha, p * float(vp[i]));
        }
        m_val = m_new;
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    for (int i = 0; i < 8; ++i) {
        const float g = fast_sigmoid(float(gate_in[q_base + i]));
        out[q_base + i] = bfloat((acc[i] * inv_l) * g);
    }
}

// =============================================================================
// Paged BF16 KV + Pooled Indexer Kernels (kPageTokens = 16, kPageIdxBlocks = 4)
// + Single-Dispatch Multi-Stream (W = 1..8) Decode Kernels!
// =============================================================================

struct QsaPrepPagedArgs {
    int T;
    int pos_offset;
    int n_q_heads;
    int n_kv_heads;
    int head_dim;
    int rotary_dim;
    int idx_q_heads;
    int idx_head_dim;
    float rope_theta;
    float eps;
};

// Single-stream paged QKV prep (prefill or decode):
// Writes K/V to k_pool/v_pool via block_table[pos >> 4] (slot = pos & 15).
// Writes raw indexer K to idx_k_chunk[(pos_offset & 3) + t] and copies old tail_prefix from idx_tail.
// Grid: (n_q_heads + n_kv_heads + idx_q_heads + 1, T, 1), TG: (32, 1, 1)
kernel void qwen4_qsa_qkv_prep_paged_kernel(
    device bfloat* q_out [[buffer(0)]],
    device bfloat* gate_out [[buffer(1)]],
    device bfloat* k_pool [[buffer(2)]],          // [num_pages, 16, 2, 256]
    device bfloat* v_pool [[buffer(3)]],          // [num_pages, 16, 2, 256]
    device bfloat* idx_q_out [[buffer(4)]],       // [T, 4, 128]
    device bfloat* idx_k_chunk [[buffer(5)]],     // [(pos_offset & 3) + T, 128]
    const device bfloat* idx_tail [[buffer(6)]],  // [4, 128] previous stream tail
    const device int* block_table [[buffer(7)]],  // [max_pages]
    const device bfloat* q_proj_in [[buffer(8)]],
    const device bfloat* k_proj_in [[buffer(9)]],
    const device bfloat* v_proj_in [[buffer(10)]],
    const device bfloat* idx_qk_in [[buffer(11)]],
    const device float* q_norm_sc [[buffer(12)]],
    const device float* k_norm_sc [[buffer(13)]],
    const device float* iq_norm_sc [[buffer(14)]],
    constant QsaPrepPagedArgs& args [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int blk = int(tgid.x);
    const int t = int(tgid.y);
    if (t >= args.T) return;

    const int pos = args.pos_offset + t;
    const int D = args.head_dim;       // 256
    const int ID = args.idx_head_dim;  // 128

    if (blk < args.n_q_heads) {
        const int h = blk;
        const device bfloat* src_q = q_proj_in + (size_t(t) * size_t(args.n_q_heads) + size_t(h)) * size_t(2 * D);
        const device bfloat* src_g = src_q + D;
        device bfloat* dst_q = q_out + (size_t(t) * size_t(args.n_q_heads) + size_t(h)) * size_t(D);
        device bfloat* dst_g = gate_out + (size_t(t) * size_t(args.n_q_heads) + size_t(h)) * size_t(D);
        float qv[8];
        float sq = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            dst_g[d] = src_g[d];
            qv[i] = float(src_q[d]);
            sq += qv[i] * qv[i];
        }
        const float inv = rsqrt(simd_sum(sq) / float(D) + args.eps);
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(bfloat((qv[i] * inv) * q_norm_sc[d]));
        }
        float rot[2] = {qv[0], qv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        qv[0] = rot[0]; qv[1] = rot[1];
        for (int i = 0; i < 8; ++i) dst_q[int(lane) + i * 32] = bfloat(qv[i]);
        return;
    }

    if (blk < args.n_q_heads + args.n_kv_heads) {
        const int kh = blk - args.n_q_heads;
        const int page = block_table[pos >> 4];
        const int slot = pos & 15;
        const size_t dst_tok = size_t(page) * 16ULL + size_t(slot);
        const device bfloat* src_k = k_proj_in + (size_t(t) * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);
        const device bfloat* src_v = v_proj_in + (size_t(t) * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);
        device bfloat* dst_k = k_pool + (dst_tok * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);
        device bfloat* dst_v = v_pool + (dst_tok * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);

        float kv[8];
        float sq = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            dst_v[d] = src_v[d];
            kv[i] = float(src_k[d]);
            sq += kv[i] * kv[i];
        }
        const float inv = rsqrt(simd_sum(sq) / float(D) + args.eps);
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            kv[i] = float(bfloat((kv[i] * inv) * k_norm_sc[d]));
        }
        float rot[2] = {kv[0], kv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        kv[0] = rot[0]; kv[1] = rot[1];
        for (int i = 0; i < 8; ++i) dst_k[int(lane) + i * 32] = bfloat(kv[i]);
        return;
    }

    const int idx_blk = blk - (args.n_q_heads + args.n_kv_heads);
    if (idx_blk < args.idx_q_heads) {
        const int ih = idx_blk;
        const device bfloat* src = idx_qk_in + (size_t(t) * size_t(args.idx_q_heads + 1) + size_t(ih)) * size_t(ID);
        device bfloat* dst = idx_q_out + (size_t(t) * size_t(args.idx_q_heads) + size_t(ih)) * size_t(ID);
        float qv[4];
        float sq = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(src[d]);
            sq += qv[i] * qv[i];
        }
        const float inv = rsqrt(simd_sum(sq) / float(ID) + args.eps);
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(bfloat((qv[i] * inv) * iq_norm_sc[d]));
        }
        float rot[2] = {qv[0], qv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        qv[0] = rot[0]; qv[1] = rot[1];
        for (int i = 0; i < 4; ++i) dst[int(lane) + i * 32] = bfloat(qv[i]);
        return;
    }

    if (idx_blk == args.idx_q_heads) {
        const int tail_prefix = args.pos_offset & 3;
        if (t == 0 && tail_prefix > 0) {
            for (int tp = 0; tp < tail_prefix; ++tp) {
                for (int i = 0; i < 4; ++i) {
                    const int d = int(lane) + i * 32;
                    idx_k_chunk[size_t(tp) * size_t(ID) + size_t(d)] = idx_tail[size_t(tp) * size_t(ID) + size_t(d)];
                }
            }
        }
        const device bfloat* src = idx_qk_in + (size_t(t) * size_t(args.idx_q_heads + 1) + size_t(args.idx_q_heads)) * size_t(ID);
        device bfloat* dst = idx_k_chunk + size_t(tail_prefix + t) * size_t(ID);
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + i * 32;
            dst[d] = src[d];
        }
    }
}

struct PoolIndexPagedArgs {
    int start_block;     // pos_offset / 4
    int num_blocks;      // ((pos_offset + T) / 4) - start_block
    int total_chunk_raw; // (pos_offset & 3) + T
    int compress_ratio;  // 4
    int idx_head_dim;    // 128
    float rope_theta;
    float eps;
};

// Pool complete 4-token blocks from idx_k_chunk into pk_pool via block_table[blk >> 2],
// AND save remaining tail (< 4 tokens) back to idx_tail (in TG index == num_blocks)!
// Grid: (num_blocks + 1, 1, 1), TG: (32, 1, 1)
kernel void qwen4_qsa_pool_index_keys_paged_kernel(
    device bfloat* pk_pool [[buffer(0)]],         // [num_pages, 4, 128]
    device bfloat* idx_tail_out [[buffer(1)]],    // [4, 128]
    const device bfloat* idx_k_chunk [[buffer(2)]], // [total_chunk_raw, 128]
    const device int* block_table [[buffer(3)]],  // [max_pages]
    const device float* ik_norm_sc [[buffer(4)]], // [128]
    constant PoolIndexPagedArgs& args [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int bi = int(tgid);
    const int ID = args.idx_head_dim;

    if (bi == args.num_blocks) {
        // Save trailing (< 4) raw indexer keys back into stream's 4-token idx_tail_out.
        const int consumed = args.num_blocks * args.compress_ratio;
        const int rem = args.total_chunk_raw - consumed;
        for (int r = 0; r < rem; ++r) {
            for (int i = 0; i < 4; ++i) {
                const int d = int(lane) + i * 32;
                idx_tail_out[size_t(r) * size_t(ID) + size_t(d)] =
                    idx_k_chunk[size_t(consumed + r) * size_t(ID) + size_t(d)];
            }
        }
        return;
    }
    if (bi > args.num_blocks) return;

    const int blk = args.start_block + bi;
    const int raw_pos0 = blk * args.compress_ratio;
    const int chunk_off = bi * args.compress_ratio;
    const float inv_r = 1.0f / float(args.compress_ratio);

    float kv[4];
    float sq = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int d = int(lane) + i * 32;
        float sum = 0.0f;
        for (int r = 0; r < args.compress_ratio; ++r) {
            sum += float(idx_k_chunk[size_t(chunk_off + r) * size_t(ID) + size_t(d)]);
        }
        kv[i] = float(bfloat(sum * inv_r));
        sq += kv[i] * kv[i];
    }
    const float inv = rsqrt(simd_sum(sq) / float(ID) + args.eps);
    for (int i = 0; i < 4; ++i) {
        const int d = int(lane) + i * 32;
        kv[i] = float(bfloat((kv[i] * inv) * ik_norm_sc[d]));
    }
    float rot[2] = {kv[0], kv[1]};
    apply_partial_rope_64_simd(rot, int(lane), raw_pos0, args.rope_theta);
    kv[0] = rot[0]; kv[1] = rot[1];

    const int page = block_table[blk >> 2];
    const int slot_b = blk & 3;
    device bfloat* dst = pk_pool + (size_t(page) * 4ULL + size_t(slot_b)) * size_t(ID);
    for (int i = 0; i < 4; ++i) dst[int(lane) + i * 32] = bfloat(kv[i]);
}

// Blocked Paged indexer scores: hoists all 4 idx_q heads into float4 regs ONCE per simdgroup,
// sweeps 16 consecutive blocks/sg -> 16x fewer idx_q loads & 16x fewer TGs at 500K context!
// Grid: ((max_blocks + 63) / 64, T, 1), TG: (128, 1, 1)
kernel void qwen4_qsa_indexer_scores_paged_kernel(
    device float* scores_out [[buffer(0)]],
    const device bfloat* idx_q [[buffer(1)]],
    const device bfloat* pk_pool [[buffer(2)]],
    const device int* block_table [[buffer(3)]],
    constant IndexerScoreArgs& args [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int b0 = (int(tgid.x) * 4 + int(sg)) * 16;
    const int t = int(tgid.y);
    if (b0 >= args.max_blocks || t >= args.T) return;

    const int b1 = min(args.max_blocks, b0 + 16);
    const int valid_blocks = (args.pos_offset + t + 1) / args.compress_ratio;
    const int ID = args.idx_head_dim;  // 128
    const float inv_sqrt_id = rsqrt(float(ID));

    // Hoist all 4 indexer query heads into registers ONCE for all 16 blocks!
    const device bfloat* iq_base = idx_q + size_t(t) * size_t(args.idx_q_heads) * size_t(ID);
    const float4 iq0 = float4(reinterpret_cast<const device bfloat4*>(iq_base + 0 * ID)[lane]);
    const float4 iq1 = float4(reinterpret_cast<const device bfloat4*>(iq_base + 1 * ID)[lane]);
    const float4 iq2 = float4(reinterpret_cast<const device bfloat4*>(iq_base + 2 * ID)[lane]);
    const float4 iq3 = float4(reinterpret_cast<const device bfloat4*>(iq_base + 3 * ID)[lane]);

    device float* sc_row = scores_out + size_t(t) * size_t(args.max_blocks);
    for (int b = b0; b < b1; ++b) {
        if (b >= valid_blocks) {
            if (lane == 0) sc_row[b] = -INFINITY;
            continue;
        }
        const int page = block_table[b >> 2];
        const int slot_b = b & 3;
        const device bfloat4* pk4 = reinterpret_cast<const device bfloat4*>(
            pk_pool + (size_t(page) * 4ULL + size_t(slot_b)) * size_t(ID));
        const float4 kv = float4(pk4[lane]);

        const float4 p0 = iq0 * kv;
        const float4 p1 = iq1 * kv;
        const float4 p2 = iq2 * kv;
        const float4 p3 = iq3 * kv;
        const float d0 = simd_sum((p0.x + p0.y) + (p0.z + p0.w));
        const float d1 = simd_sum((p1.x + p1.y) + (p1.z + p1.w));
        const float d2 = simd_sum((p2.x + p2.y) + (p2.z + p2.w));
        const float d3 = simd_sum((p3.x + p3.y) + (p3.z + p3.w));
        if (lane == 0) {
            float total = (isnan(d0) ? d0 : max(d0, 0.0f)) +
                          (isnan(d1) ? d1 : max(d1, 0.0f)) +
                          (isnan(d2) ? d2 : max(d2, 0.0f)) +
                          (isnan(d3) ? d3 : max(d3, 0.0f));
            sc_row[b] = total * inv_sqrt_id;
        }
    }
}

// Single-stream GQA 8:1 KV-Shared Paged Split-K FlashDecode!
// 1 TG = 256 threads = 8 simdgroups (ALL 8 Q-heads sharing 1 KV head kh!).
// Cooperatively loads 4 KV tokens into 4 KiB SRAM (sK[4][64], sV[4][64]) -> 8x LESS KV DRAM traffic!
// Grid: (num_splits, n_kv_heads, 1), TG: (256, 1, 1)
kernel void qwen4_qsa_decode_splitk_paged_kernel(
    device float* partial_o [[buffer(0)]],
    device float* partial_ml [[buffer(1)]],
    const device bfloat* q_in [[buffer(2)]],
    const device bfloat* k_pool [[buffer(3)]],
    const device bfloat* v_pool [[buffer(4)]],
    const device int* block_table [[buffer(5)]],
    const device int* sel_blocks [[buffer(6)]],
    constant QsaDecodeArgs& args [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int sp = int(tgid.x);
    const int kh = int(tgid.y);
    if (sp >= args.num_splits || kh >= args.n_kv_heads) return;

    const int gqa_ratio = args.n_q_heads / args.n_kv_heads;  // 8
    const int qh = kh * gqa_ratio + int(sg);
    const bool valid_qh = (int(sg) < gqa_ratio) && (qh < args.n_q_heads);
    const int D = args.head_dim;  // 256
    const int gqa_kv_stride = args.n_kv_heads * D;

    const int complete_tokens = (args.kv_len / args.compress_ratio) * args.compress_ratio;
    const int tail_tokens = args.kv_len - complete_tokens;
    const int sparse_main = args.block_topk * args.compress_ratio;
    const int total_attended = args.use_sparse ? (sparse_main + tail_tokens) : args.kv_len;

    const int per_split = (total_attended + args.num_splits - 1) / args.num_splits;
    const int i0 = sp * per_split;
    const int i1 = min(total_attended, i0 + per_split);

    float4 qv0 = float4(0.0f), qv1 = float4(0.0f);
    if (valid_qh) {
        const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(q_in + size_t(qh) * size_t(D));
        qv0 = float4(q4[lane * 2 + 0]) * args.scale;
        qv1 = float4(q4[lane * 2 + 1]) * args.scale;
    }

    threadgroup bfloat4 sK[4][64];
    threadgroup bfloat4 sV[4][64];
    const int lt = int(tid >> 6);   // 0..3
    const int lv = int(tid & 63u);  // 0..63 (64 * 4 = 256)

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int blk_i = i0; blk_i < i1; blk_i += 4) {
        const int tile_len = min(4, i1 - blk_i);
        if (lt < tile_len) {
            const int idx = blk_i + lt;
            int pos = idx;
            if (args.use_sparse) {
                if (idx < sparse_main) pos = sel_blocks[idx >> 2] * 4 + (idx & 3);
                else pos = complete_tokens + (idx - sparse_main);
            }
            const int page = block_table[pos >> 4];
            const int slot = pos & 15;
            const size_t tok_off = (size_t(page) * 16ULL + size_t(slot)) * size_t(gqa_kv_stride) + size_t(kh * D);
            sK[lt][lv] = reinterpret_cast<const device bfloat4*>(k_pool + tok_off)[lv];
            sV[lt][lv] = reinterpret_cast<const device bfloat4*>(v_pool + tok_off)[lv];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_qh) {
            for (int ti = 0; ti < tile_len; ++ti) {
                const float4 dp = fma(qv1, float4(sK[ti][lane * 2 + 1]), qv0 * float4(sK[ti][lane * 2 + 0]));
                const float score = simd_sum((dp.x + dp.y) + (dp.z + dp.w));
                const float m_new = max(m_val, score);
                const float alpha = exp(m_val - m_new);
                const float p = exp(score - m_new);
                l_val = l_val * alpha + p;
                acc0 = fma(acc0, alpha, p * float4(sV[ti][lane * 2 + 0]));
                acc1 = fma(acc1, alpha, p * float4(sV[ti][lane * 2 + 1]));
                m_val = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_qh) {
        device float4* po4 = reinterpret_cast<device float4*>(
            partial_o + (size_t(qh) * size_t(args.num_splits) + size_t(sp)) * size_t(D));
        po4[lane * 2 + 0] = acc0;
        po4[lane * 2 + 1] = acc1;
        if (lane == 0) {
            const size_t ml_off = (size_t(qh) * size_t(args.num_splits) + size_t(sp)) * 2ULL;
            partial_ml[ml_off + 0] = m_val;
            partial_ml[ml_off + 1] = l_val;
        }
    }
}

// Single-stream GQA 8:1 KV-Shared Paged Causal FlashAttention Prefill!
// All 8 Q-heads of kh for query token t share identical sel_blocks[t] & K/V -> 8x LESS DRAM traffic!
// Grid: (n_kv_heads, T, 1), TG: (256, 1, 1)
kernel void qwen4_qsa_prefill_flash_paged_kernel(
    device bfloat* out [[buffer(0)]],
    const device bfloat* q_in [[buffer(1)]],
    const device bfloat* gate_in [[buffer(2)]],
    const device bfloat* k_pool [[buffer(3)]],
    const device bfloat* v_pool [[buffer(4)]],
    const device int* block_table [[buffer(5)]],
    const device int* sel_blocks [[buffer(6)]],
    constant QsaPrefillArgs& args [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int kh = int(tgid.x);
    const int t = int(tgid.y);
    if (kh >= args.n_kv_heads || t >= args.T) return;

    const int gqa_ratio = args.n_q_heads / args.n_kv_heads;  // 8
    const int qh = kh * gqa_ratio + int(sg);
    const bool valid_qh = (int(sg) < gqa_ratio) && (qh < args.n_q_heads);
    const int D = args.head_dim;  // 256
    const int gqa_kv_stride = args.n_kv_heads * D;

    const int kv_len = args.pos_offset + t + 1;
    const int complete_blocks = kv_len / args.compress_ratio;
    const bool use_sparse = (args.has_sparse != 0) && (complete_blocks > args.block_topk);
    const int complete_tokens = complete_blocks * args.compress_ratio;
    const int tail_tokens = kv_len - complete_tokens;
    const int sparse_main = args.block_topk * args.compress_ratio;
    const int total_attended = use_sparse ? (sparse_main + tail_tokens) : kv_len;

    const size_t q_row = (size_t(t) * size_t(args.n_q_heads) + size_t(valid_qh ? qh : 0)) * size_t(D);
    float4 qv0 = float4(0.0f), qv1 = float4(0.0f);
    if (valid_qh) {
        const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(q_in + q_row);
        qv0 = float4(q4[lane * 2 + 0]) * args.scale;
        qv1 = float4(q4[lane * 2 + 1]) * args.scale;
    }

    const device int* row_sel = use_sparse ? (sel_blocks + size_t(t) * size_t(args.block_topk)) : nullptr;

    threadgroup bfloat4 sK[4][64];
    threadgroup bfloat4 sV[4][64];
    const int lt = int(tid >> 6);   // 0..3
    const int lv = int(tid & 63u);  // 0..63

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int blk_i = 0; blk_i < total_attended; blk_i += 4) {
        const int tile_len = min(4, total_attended - blk_i);
        if (lt < tile_len) {
            const int idx = blk_i + lt;
            int pos = idx;
            if (use_sparse) {
                if (idx < sparse_main) pos = row_sel[idx >> 2] * 4 + (idx & 3);
                else pos = complete_tokens + (idx - sparse_main);
            }
            const int page = block_table[pos >> 4];
            const int slot = pos & 15;
            const size_t tok_off = (size_t(page) * 16ULL + size_t(slot)) * size_t(gqa_kv_stride) + size_t(kh * D);
            sK[lt][lv] = reinterpret_cast<const device bfloat4*>(k_pool + tok_off)[lv];
            sV[lt][lv] = reinterpret_cast<const device bfloat4*>(v_pool + tok_off)[lv];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_qh) {
            for (int ti = 0; ti < tile_len; ++ti) {
                const float4 dp = fma(qv1, float4(sK[ti][lane * 2 + 1]), qv0 * float4(sK[ti][lane * 2 + 0]));
                const float score = simd_sum((dp.x + dp.y) + (dp.z + dp.w));
                const float m_new = max(m_val, score);
                const float alpha = exp(m_val - m_new);
                const float p = exp(score - m_new);
                l_val = l_val * alpha + p;
                acc0 = fma(acc0, alpha, p * float4(sV[ti][lane * 2 + 0]));
                acc1 = fma(acc1, alpha, p * float4(sV[ti][lane * 2 + 1]));
                m_val = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_qh) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        const device bfloat4* g4 = reinterpret_cast<const device bfloat4*>(gate_in + q_row);
        const float4 gv0 = float4(g4[lane * 2 + 0]);
        const float4 gv1 = float4(g4[lane * 2 + 1]);
        device bfloat4* o4 = reinterpret_cast<device bfloat4*>(out + q_row);
        o4[lane * 2 + 0] = bfloat4(float4(
            (acc0.x * inv_l) * fast_sigmoid(gv0.x), (acc0.y * inv_l) * fast_sigmoid(gv0.y),
            (acc0.z * inv_l) * fast_sigmoid(gv0.z), (acc0.w * inv_l) * fast_sigmoid(gv0.w)));
        o4[lane * 2 + 1] = bfloat4(float4(
            (acc1.x * inv_l) * fast_sigmoid(gv1.x), (acc1.y * inv_l) * fast_sigmoid(gv1.y),
            (acc1.z * inv_l) * fast_sigmoid(gv1.z), (acc1.w * inv_l) * fast_sigmoid(gv1.w)));
    }
}

// -----------------------------------------------------------------------------
// Single-Dispatch Multi-Stream (W = 1..8) Paged QSA Decode Kernels!
// -----------------------------------------------------------------------------

struct QsaPrepMultiArgs {
    int W;
    int n_q_heads;
    int n_kv_heads;
    int head_dim;
    int rotary_dim;
    int idx_q_heads;
    int idx_head_dim;
    int bt_stride;     // max_pages per stream in packed d_bt_multi [W, bt_stride]
    float rope_theta;
    float eps;
    int pos[8];        // current token position for each stream s in 0..W-1
};

// 1 single dispatch covers ALL W=1..8 streams:
// Q/Gate split + q_norm + k_norm + RoPE + paged KV write + idx_q norm/RoPE
// + idx_tail update + INLINE 4-token indexer pooling into pk_pool when (pos & 3) == 3!
// Grid: (n_q_heads + n_kv_heads + idx_q_heads + 1, W, 1) = (23, W, 1), TG: (32, 1, 1)
kernel void qwen4_qsa_qkv_prep_paged_multi_kernel(
    device bfloat* q_out [[buffer(0)]],
    device bfloat* gate_out [[buffer(1)]],
    device bfloat* k_pool [[buffer(2)]],
    device bfloat* v_pool [[buffer(3)]],
    device bfloat* pk_pool [[buffer(4)]],
    device bfloat* idx_q_out [[buffer(5)]],
    const device int* bt_multi [[buffer(6)]],      // [W, bt_stride]
    const device bfloat* q_proj_in [[buffer(7)]],
    const device bfloat* k_proj_in [[buffer(8)]],
    const device bfloat* v_proj_in [[buffer(9)]],
    const device bfloat* idx_qk_in [[buffer(10)]],
    const device float* q_norm_sc [[buffer(11)]],
    const device float* k_norm_sc [[buffer(12)]],
    const device float* iq_norm_sc [[buffer(13)]],
    const device float* ik_norm_sc [[buffer(14)]],
    device bfloat* tail0 [[buffer(15)]],
    device bfloat* tail1 [[buffer(16)]],
    device bfloat* tail2 [[buffer(17)]],
    device bfloat* tail3 [[buffer(18)]],
    device bfloat* tail4 [[buffer(19)]],
    device bfloat* tail5 [[buffer(20)]],
    device bfloat* tail6 [[buffer(21)]],
    device bfloat* tail7 [[buffer(22)]],
    constant QsaPrepMultiArgs& args [[buffer(23)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int blk = int(tgid.x);
    const int s = int(tgid.y);
    if (s >= args.W) return;

    const int pos = args.pos[s];
    const int D = args.head_dim;       // 256
    const int ID = args.idx_head_dim;  // 128

    if (blk < args.n_q_heads) {
        const int h = blk;
        const device bfloat* src_q = q_proj_in + (size_t(s) * size_t(args.n_q_heads) + size_t(h)) * size_t(2 * D);
        const device bfloat* src_g = src_q + D;
        device bfloat* dst_q = q_out + (size_t(s) * size_t(args.n_q_heads) + size_t(h)) * size_t(D);
        device bfloat* dst_g = gate_out + (size_t(s) * size_t(args.n_q_heads) + size_t(h)) * size_t(D);
        float qv[8];
        float sq = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            dst_g[d] = src_g[d];
            qv[i] = float(src_q[d]);
            sq += qv[i] * qv[i];
        }
        const float inv = rsqrt(simd_sum(sq) / float(D) + args.eps);
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(bfloat((qv[i] * inv) * q_norm_sc[d]));
        }
        float rot[2] = {qv[0], qv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        qv[0] = rot[0]; qv[1] = rot[1];
        for (int i = 0; i < 8; ++i) dst_q[int(lane) + i * 32] = bfloat(qv[i]);
        return;
    }

    if (blk < args.n_q_heads + args.n_kv_heads) {
        const int kh = blk - args.n_q_heads;
        const int page = bt_multi[s * args.bt_stride + (pos >> 4)];
        const int slot = pos & 15;
        const size_t dst_tok = size_t(page) * 16ULL + size_t(slot);
        const device bfloat* src_k = k_proj_in + (size_t(s) * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);
        const device bfloat* src_v = v_proj_in + (size_t(s) * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);
        device bfloat* dst_k = k_pool + (dst_tok * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);
        device bfloat* dst_v = v_pool + (dst_tok * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);
        float kv[8];
        float sq = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            dst_v[d] = src_v[d];
            kv[i] = float(src_k[d]);
            sq += kv[i] * kv[i];
        }
        const float inv = rsqrt(simd_sum(sq) / float(D) + args.eps);
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            kv[i] = float(bfloat((kv[i] * inv) * k_norm_sc[d]));
        }
        float rot[2] = {kv[0], kv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        kv[0] = rot[0]; kv[1] = rot[1];
        for (int i = 0; i < 8; ++i) dst_k[int(lane) + i * 32] = bfloat(kv[i]);
        return;
    }

    const int idx_blk = blk - (args.n_q_heads + args.n_kv_heads);
    if (idx_blk < args.idx_q_heads) {
        const int ih = idx_blk;
        const device bfloat* src = idx_qk_in + (size_t(s) * size_t(args.idx_q_heads + 1) + size_t(ih)) * size_t(ID);
        device bfloat* dst = idx_q_out + (size_t(s) * size_t(args.idx_q_heads) + size_t(ih)) * size_t(ID);
        float qv[4];
        float sq = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(src[d]);
            sq += qv[i] * qv[i];
        }
        const float inv = rsqrt(simd_sum(sq) / float(ID) + args.eps);
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(bfloat((qv[i] * inv) * iq_norm_sc[d]));
        }
        float rot[2] = {qv[0], qv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        qv[0] = rot[0]; qv[1] = rot[1];
        for (int i = 0; i < 4; ++i) dst[int(lane) + i * 32] = bfloat(qv[i]);
        return;
    }

    if (idx_blk == args.idx_q_heads) {
        device bfloat* tail = (s == 0) ? tail0 : (s == 1) ? tail1 : (s == 2) ? tail2 : (s == 3) ? tail3
                            : (s == 4) ? tail4 : (s == 5) ? tail5 : (s == 6) ? tail6 : tail7;
        const device bfloat* src = idx_qk_in + (size_t(s) * size_t(args.idx_q_heads + 1) + size_t(args.idx_q_heads)) * size_t(ID);
        const int tslot = pos & 3;
        if (tslot < 3) {
            device bfloat* dst = tail + size_t(tslot) * size_t(ID);
            for (int i = 0; i < 4; ++i) {
                const int d = int(lane) + i * 32;
                dst[d] = src[d];
            }
        } else {
            // 4th token completes a pooled indexer block! Pool directly into pk_pool!
            float kv[4];
            float sq = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int d = int(lane) + i * 32;
                const float sum = float(tail[0 * ID + d]) + float(tail[1 * ID + d]) +
                                  float(tail[2 * ID + d]) + float(src[d]);
                kv[i] = float(bfloat(sum * 0.25f));
                sq += kv[i] * kv[i];
            }
            const float inv = rsqrt(simd_sum(sq) / float(ID) + args.eps);
            for (int i = 0; i < 4; ++i) {
                const int d = int(lane) + i * 32;
                kv[i] = float(bfloat((kv[i] * inv) * ik_norm_sc[d]));
            }
            const int raw_pos0 = pos - 3;
            float rot[2] = {kv[0], kv[1]};
            apply_partial_rope_64_simd(rot, int(lane), raw_pos0, args.rope_theta);
            kv[0] = rot[0]; kv[1] = rot[1];
            const int blk_id = pos >> 2;
            const int page = bt_multi[s * args.bt_stride + (blk_id >> 2)];
            const int slot_b = blk_id & 3;
            device bfloat* dst = pk_pool + (size_t(page) * 4ULL + size_t(slot_b)) * size_t(ID);
            for (int i = 0; i < 4; ++i) dst[int(lane) + i * 32] = bfloat(kv[i]);
        }
    }
}

struct QsaDecodeMultiArgs {
    int W;
    int n_q_heads;
    int n_kv_heads;
    int head_dim;
    int num_splits;
    int block_topk;
    int compress_ratio;
    int bt_stride;
    float scale;
    int kv_len[8];
    int use_sparse[8];
};

// Single-Dispatch Multi-Stream (W=1..8) Blocked Paged Indexer Scores + Exact Radix Top-512!
// Replaces W separate per-stream indexer pairs (160 -> 20 dispatches/step at 8-way 500K pool!)
struct IndexerMultiArgs {
    int W;
    int bt_stride;
    int score_stride;
    int idx_q_heads;
    int idx_head_dim;
    int compress_ratio;
    int block_topk;
    int max_blocks;
    int complete_blocks[8];
    int use_sparse[8];
};

// Grid: ((max_blocks + 63) / 64, W, 1), TG: (128, 1, 1)
kernel void qwen4_qsa_indexer_scores_paged_multi_kernel(
    device float* scores_out [[buffer(0)]],      // [W, score_stride]
    const device bfloat* idx_q [[buffer(1)]],    // [W, 4, 128]
    const device bfloat* pk_pool [[buffer(2)]],  // [num_pages, 4, 128]
    const device int* bt_multi [[buffer(3)]],    // [W, bt_stride]
    constant IndexerMultiArgs& args [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int s = int(tgid.y);
    if (s >= args.W || !args.use_sparse[s]) return;

    const int n_blk = args.complete_blocks[s];
    const int b0 = (int(tgid.x) * 4 + int(sg)) * 16;
    if (b0 >= n_blk) return;

    const int b1 = min(n_blk, b0 + 16);
    const int ID = args.idx_head_dim;  // 128
    const float inv_sqrt_id = rsqrt(float(ID));

    const device bfloat* iq_base = idx_q + size_t(s) * size_t(args.idx_q_heads) * size_t(ID);
    const float4 iq0 = float4(reinterpret_cast<const device bfloat4*>(iq_base + 0 * ID)[lane]);
    const float4 iq1 = float4(reinterpret_cast<const device bfloat4*>(iq_base + 1 * ID)[lane]);
    const float4 iq2 = float4(reinterpret_cast<const device bfloat4*>(iq_base + 2 * ID)[lane]);
    const float4 iq3 = float4(reinterpret_cast<const device bfloat4*>(iq_base + 3 * ID)[lane]);

    const device int* bt = bt_multi + size_t(s) * size_t(args.bt_stride);
    device float* sc_row = scores_out + size_t(s) * size_t(args.score_stride);

    for (int b = b0; b < b1; ++b) {
        const int page = bt[b >> 2];
        const int slot_b = b & 3;
        const device bfloat4* pk4 = reinterpret_cast<const device bfloat4*>(
            pk_pool + (size_t(page) * 4ULL + size_t(slot_b)) * size_t(ID));
        const float4 kv = float4(pk4[lane]);

        const float4 p0 = iq0 * kv;
        const float4 p1 = iq1 * kv;
        const float4 p2 = iq2 * kv;
        const float4 p3 = iq3 * kv;
        const float d0 = simd_sum((p0.x + p0.y) + (p0.z + p0.w));
        const float d1 = simd_sum((p1.x + p1.y) + (p1.z + p1.w));
        const float d2 = simd_sum((p2.x + p2.y) + (p2.z + p2.w));
        const float d3 = simd_sum((p3.x + p3.y) + (p3.z + p3.w));
        if (lane == 0) {
            float total = (isnan(d0) ? d0 : max(d0, 0.0f)) +
                          (isnan(d1) ? d1 : max(d1, 0.0f)) +
                          (isnan(d2) ? d2 : max(d2, 0.0f)) +
                          (isnan(d3) ? d3 : max(d3, 0.0f));
            sc_row[b] = total * inv_sqrt_id;
        }
    }
}

// Single-Dispatch Multi-Stream Exact 4-Pass Radix Top-512 (supports up to 131,072 tokens/stream!)
// Grid: (W, 1, 1), TG: (1024, 1, 1)
kernel void qwen4_qsa_indexer_topk_multi_kernel(
    device int* sel_multi [[buffer(0)]],        // [W, block_topk]
    const device float* scores [[buffer(1)]],   // [W, score_stride]
    constant IndexerMultiArgs& args [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int s = int(tgid);
    if (s >= args.W || !args.use_sparse[s]) return;

    const int n = args.complete_blocks[s];
    const int K = args.block_topk;  // 512
    if (n <= K) return;

    device int* out_row = sel_multi + size_t(s) * size_t(K);
    const device float* sc_row = scores + size_t(s) * size_t(args.score_stride);
    constexpr uint TG = 1024;
    const uint per = min(32u, (uint(n) + TG - 1u) / TG);

    threadgroup atomic_uint hist[256];
    threadgroup uint decided[2];
    threadgroup uint sg_counts[32];

    uint keys[32];
    for (uint j = 0; j < per; ++j) {
        const uint e = j * TG + tid;
        if (int(e) < n) {
            const float sv = sc_row[e];
            keys[j] = isnan(sv) ? 0xFFFFFFFFu : as_type<uint>(max(sv, 0.0f));
        } else {
            keys[j] = 0u;
        }
    }

    uint prefix = 0u;
    uint remaining = uint(K);
    for (uint pass = 0; pass < 4; ++pass) {
        const uint shift = 24u - 8u * pass;
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < per; ++j) {
            const uint e = j * TG + tid;
            if (int(e) < n && (pass == 0 || (keys[j] >> (shift + 8u)) == prefix)) {
                atomic_fetch_add_explicit(&hist[(keys[j] >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            uint counts[8];
            uint owned = 0u;
            for (uint j = 0; j < 8; ++j) {
                counts[j] = atomic_load_explicit(&hist[8u * lane + j], memory_order_relaxed);
                owned += counts[j];
            }
            const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
            if (above < remaining && remaining <= above + owned) {
                uint acc = above;
                for (int j = 7; j >= 0; --j) {
                    if (acc + counts[j] >= remaining) {
                        decided[0] = (prefix << 8) | (8u * lane + uint(j));
                        decided[1] = remaining - acc;
                        break;
                    }
                    acc += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = decided[0];
        remaining = decided[1];
    }

    const uint threshold = prefix;
    const uint skip = atomic_load_explicit(&hist[threshold & 255u], memory_order_relaxed) - remaining;

    uint write_base = 0u;
    uint tie_carry = 0u;
    for (uint j = 0; j < per; ++j) {
        const uint e = j * TG + tid;
        const bool in_bounds = (int(e) < n);
        bool hit = false;
        if (skip == 0u) {
            hit = in_bounds && (keys[j] >= threshold);
        } else {
            const uint is_tie = uint(in_bounds && (keys[j] == threshold));
            const uint sg_t = simd_sum(is_tie);
            if (lane == 0) sg_counts[sg] = sg_t;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint v = sg_counts[lane];
            const uint before_t = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
            const uint rank_t = tie_carry + before_t + simd_prefix_exclusive_sum(is_tie);
            tie_carry += simd_sum(v);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            hit = in_bounds && (keys[j] > threshold || (is_tie != 0u && rank_t >= skip));
        }
        const uint h_u = uint(hit);
        const uint sg_h = simd_sum(h_u);
        if (lane == 0) sg_counts[sg] = sg_h;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint vh = sg_counts[lane];
        const uint before_h = simd_shuffle(simd_prefix_exclusive_sum(vh), sg);
        const uint rank_h = write_base + before_h + simd_prefix_exclusive_sum(h_u);
        write_base += simd_sum(vh);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hit && int(rank_h) < K) {
            out_row[rank_h] = int(e);
        }
    }
}

// 1 single dispatch GQA 8:1 KV-Shared Split-K FlashDecode covering ALL W=1..8 streams on the Paged KV Pool!
// 1 TG = 256 threads = 8 simdgroups (ALL 8 Q-heads sharing 1 KV head kh!) -> 8x LESS KV DRAM traffic!
// Grid: (num_splits, n_kv_heads, W), TG: (256, 1, 1)
kernel void qwen4_qsa_decode_splitk_paged_multi_kernel(
    device float* partial_o [[buffer(0)]],       // [W, n_q_heads, num_splits, 256]
    device float* partial_ml [[buffer(1)]],      // [W, n_q_heads, num_splits, 2]
    const device bfloat* q_in [[buffer(2)]],     // [W, n_q_heads, 256]
    const device bfloat* k_pool [[buffer(3)]],
    const device bfloat* v_pool [[buffer(4)]],
    const device int* bt_multi [[buffer(5)]],    // [W, bt_stride]
    const device int* sel_multi [[buffer(6)]],   // [W, block_topk]
    constant QsaDecodeMultiArgs& args [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int sp = int(tgid.x);
    const int kh = int(tgid.y);
    const int s = int(tgid.z);
    if (sp >= args.num_splits || kh >= args.n_kv_heads || s >= args.W) return;

    const int gqa_ratio = args.n_q_heads / args.n_kv_heads;  // 8
    const int qh = kh * gqa_ratio + int(sg);
    const bool valid_qh = (int(sg) < gqa_ratio) && (qh < args.n_q_heads);
    const int D = args.head_dim;  // 256
    const int gqa_kv_stride = args.n_kv_heads * D;
    const int kv_len = args.kv_len[s];
    const int use_sparse = args.use_sparse[s];

    const int complete_tokens = (kv_len / args.compress_ratio) * args.compress_ratio;
    const int tail_tokens = kv_len - complete_tokens;
    const int sparse_main = args.block_topk * args.compress_ratio;
    const int total_attended = use_sparse ? (sparse_main + tail_tokens) : kv_len;

    const int per_split = (total_attended + args.num_splits - 1) / args.num_splits;
    const int i0 = sp * per_split;
    const int i1 = min(total_attended, i0 + per_split);

    float4 qv0 = float4(0.0f), qv1 = float4(0.0f);
    if (valid_qh) {
        const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(
            q_in + (size_t(s) * size_t(args.n_q_heads) + size_t(qh)) * size_t(D));
        qv0 = float4(q4[lane * 2 + 0]) * args.scale;
        qv1 = float4(q4[lane * 2 + 1]) * args.scale;
    }

    const device int* bt = bt_multi + size_t(s) * size_t(args.bt_stride);
    const device int* sel = sel_multi + size_t(s) * size_t(args.block_topk);

    threadgroup bfloat4 sK[4][64];
    threadgroup bfloat4 sV[4][64];
    const int lt = int(tid >> 6);   // 0..3
    const int lv = int(tid & 63u);  // 0..63

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int blk_i = i0; blk_i < i1; blk_i += 4) {
        const int tile_len = min(4, i1 - blk_i);
        if (lt < tile_len) {
            const int idx = blk_i + lt;
            int pos = idx;
            if (use_sparse) {
                if (idx < sparse_main) pos = sel[idx >> 2] * 4 + (idx & 3);
                else pos = complete_tokens + (idx - sparse_main);
            }
            const int page = bt[pos >> 4];
            const int slot = pos & 15;
            const size_t tok_off = (size_t(page) * 16ULL + size_t(slot)) * size_t(gqa_kv_stride) + size_t(kh * D);
            sK[lt][lv] = reinterpret_cast<const device bfloat4*>(k_pool + tok_off)[lv];
            sV[lt][lv] = reinterpret_cast<const device bfloat4*>(v_pool + tok_off)[lv];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_qh) {
            for (int ti = 0; ti < tile_len; ++ti) {
                const float4 dp = fma(qv1, float4(sK[ti][lane * 2 + 1]), qv0 * float4(sK[ti][lane * 2 + 0]));
                const float score = simd_sum((dp.x + dp.y) + (dp.z + dp.w));
                const float m_new = max(m_val, score);
                const float alpha = exp(m_val - m_new);
                const float p = exp(score - m_new);
                l_val = l_val * alpha + p;
                acc0 = fma(acc0, alpha, p * float4(sV[ti][lane * 2 + 0]));
                acc1 = fma(acc1, alpha, p * float4(sV[ti][lane * 2 + 1]));
                m_val = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_qh) {
        const size_t head_slot = (size_t(s) * size_t(args.n_q_heads) + size_t(qh)) * size_t(args.num_splits) + size_t(sp);
        device float4* po4 = reinterpret_cast<device float4*>(partial_o + head_slot * size_t(D));
        po4[lane * 2 + 0] = acc0;
        po4[lane * 2 + 1] = acc1;
        if (lane == 0) {
            partial_ml[head_slot * 2ULL + 0] = m_val;
            partial_ml[head_slot * 2ULL + 1] = l_val;
        }
    }
}

// 1 single dispatch Split-K Reduce + Output Sigmoid Gate covering ALL W=1..8 streams!
// Grid: (n_q_heads, W, 1), TG: (32, 1, 1)
kernel void qwen4_qsa_decode_reduce_multi_kernel(
    device bfloat* out [[buffer(0)]],             // [W, n_q_heads * 256]
    const device float* partial_o [[buffer(1)]],
    const device float* partial_ml [[buffer(2)]],
    const device bfloat* gate_in [[buffer(3)]],   // [W, n_q_heads * 256]
    constant QsaDecodeMultiArgs& args [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int qh = int(tgid.x);
    const int s = int(tgid.y);
    if (qh >= args.n_q_heads || s >= args.W) return;

    const int D = args.head_dim;  // 256
    const size_t base_hs = (size_t(s) * size_t(args.n_q_heads) + size_t(qh)) * size_t(args.num_splits);
    float m_max = -INFINITY;
    for (int sp = 0; sp < args.num_splits; ++sp) {
        m_max = max(m_max, partial_ml[(base_hs + size_t(sp)) * 2ULL]);
    }

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float l_sum = 0.0f;
    for (int sp = 0; sp < args.num_splits; ++sp) {
        const size_t hs = base_hs + size_t(sp);
        const float ms = partial_ml[hs * 2ULL + 0];
        const float ls = partial_ml[hs * 2ULL + 1];
        if (ls <= 0.0f) continue;
        const float sc = exp(ms - m_max);
        l_sum += ls * sc;
        const device float4* po4 = reinterpret_cast<const device float4*>(partial_o + hs * size_t(D));
        acc0 = fma(po4[lane * 2 + 0], sc, acc0);
        acc1 = fma(po4[lane * 2 + 1], sc, acc1);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const size_t row_off = (size_t(s) * size_t(args.n_q_heads) + size_t(qh)) * size_t(D);
    const device bfloat4* g4 = reinterpret_cast<const device bfloat4*>(gate_in + row_off);
    const float4 gv0 = float4(g4[lane * 2 + 0]);
    const float4 gv1 = float4(g4[lane * 2 + 1]);
    device bfloat4* o4 = reinterpret_cast<device bfloat4*>(out + row_off);
    o4[lane * 2 + 0] = bfloat4(float4(
        (acc0.x * inv_l) * fast_sigmoid(gv0.x), (acc0.y * inv_l) * fast_sigmoid(gv0.y),
        (acc0.z * inv_l) * fast_sigmoid(gv0.z), (acc0.w * inv_l) * fast_sigmoid(gv0.w)));
    o4[lane * 2 + 1] = bfloat4(float4(
        (acc1.x * inv_l) * fast_sigmoid(gv1.x), (acc1.y * inv_l) * fast_sigmoid(gv1.y),
        (acc1.z * inv_l) * fast_sigmoid(gv1.z), (acc1.w * inv_l) * fast_sigmoid(gv1.w)));
}

// =============================================================================
// Group-32 Symmetric Q8 Paged KV Kernels (272 B/head = 46.9% smaller KV pool!)
// =============================================================================

struct Q8Head256 {
    char4 q[64];    // 256 bytes: 8 groups x 32 int8 (group g = elements [g*32 .. g*32+31])
    half scale[8];  // 16 bytes: FP16 per-group symmetric scale
};  // 272 bytes total (16-byte aligned)

static inline void store_q8_head256_simd(device Q8Head256* dst, const thread float v[8], uint lane) {
    device char* qbytes = reinterpret_cast<device char*>(dst->q);
    for (int i = 0; i < 8; ++i) {
        const float amax = simd_max(fabs(v[i]));
        const half hsc = half(min(amax / 127.0f, 65504.0f));
        const float fsc = float(hsc);
        const float inv_sc = (fsc > 0.0f) ? (1.0f / fsc) : 0.0f;
        const int qi = int(rint(clamp(v[i] * inv_sc, -127.0f, 127.0f)));
        qbytes[i * 32 + int(lane)] = char(qi);
        if (lane == 0) dst->scale[i] = hsc;
    }
}

// 1. Single-stream paged QKV prep -> Q8_G32 KV pool (prefill or decode)
kernel void qwen4_qsa_qkv_prep_paged_q8_kernel(
    device bfloat* q_out [[buffer(0)]],
    device bfloat* gate_out [[buffer(1)]],
    device Q8Head256* k_pool [[buffer(2)]],       // [num_pages, 16, 2] Q8Head256
    device Q8Head256* v_pool [[buffer(3)]],       // [num_pages, 16, 2] Q8Head256
    device bfloat* idx_q_out [[buffer(4)]],
    device bfloat* idx_k_chunk [[buffer(5)]],
    const device bfloat* idx_tail [[buffer(6)]],
    const device int* block_table [[buffer(7)]],
    const device bfloat* q_proj_in [[buffer(8)]],
    const device bfloat* k_proj_in [[buffer(9)]],
    const device bfloat* v_proj_in [[buffer(10)]],
    const device bfloat* idx_qk_in [[buffer(11)]],
    const device float* q_norm_sc [[buffer(12)]],
    const device float* k_norm_sc [[buffer(13)]],
    const device float* iq_norm_sc [[buffer(14)]],
    constant QsaPrepPagedArgs& args [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int blk = int(tgid.x);
    const int t = int(tgid.y);
    if (t >= args.T) return;

    const int pos = args.pos_offset + t;
    const int D = args.head_dim;       // 256
    const int ID = args.idx_head_dim;  // 128

    if (blk < args.n_q_heads) {
        const int h = blk;
        const device bfloat* src_q = q_proj_in + (size_t(t) * size_t(args.n_q_heads) + size_t(h)) * size_t(2 * D);
        const device bfloat* src_g = src_q + D;
        device bfloat* dst_q = q_out + (size_t(t) * size_t(args.n_q_heads) + size_t(h)) * size_t(D);
        device bfloat* dst_g = gate_out + (size_t(t) * size_t(args.n_q_heads) + size_t(h)) * size_t(D);
        float qv[8];
        float sq = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            dst_g[d] = src_g[d];
            qv[i] = float(src_q[d]);
            sq += qv[i] * qv[i];
        }
        const float inv = rsqrt(simd_sum(sq) / float(D) + args.eps);
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(bfloat((qv[i] * inv) * q_norm_sc[d]));
        }
        float rot[2] = {qv[0], qv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        qv[0] = rot[0]; qv[1] = rot[1];
        for (int i = 0; i < 8; ++i) dst_q[int(lane) + i * 32] = bfloat(qv[i]);
        return;
    }

    if (blk < args.n_q_heads + args.n_kv_heads) {
        const int kh = blk - args.n_q_heads;
        const int page = block_table[pos >> 4];
        const int slot = pos & 15;
        const size_t dst_head = (size_t(page) * 16ULL + size_t(slot)) * size_t(args.n_kv_heads) + size_t(kh);
        const device bfloat* src_k = k_proj_in + (size_t(t) * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);
        const device bfloat* src_v = v_proj_in + (size_t(t) * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);

        float kv[8];
        float vv[8];
        float sq = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            vv[i] = float(src_v[d]);
            kv[i] = float(src_k[d]);
            sq += kv[i] * kv[i];
        }
        store_q8_head256_simd(v_pool + dst_head, vv, lane);

        const float inv = rsqrt(simd_sum(sq) / float(D) + args.eps);
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            kv[i] = float(bfloat((kv[i] * inv) * k_norm_sc[d]));
        }
        float rot[2] = {kv[0], kv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        kv[0] = rot[0]; kv[1] = rot[1];
        store_q8_head256_simd(k_pool + dst_head, kv, lane);
        return;
    }

    const int idx_blk = blk - (args.n_q_heads + args.n_kv_heads);
    if (idx_blk < args.idx_q_heads) {
        const int ih = idx_blk;
        const device bfloat* src = idx_qk_in + (size_t(t) * size_t(args.idx_q_heads + 1) + size_t(ih)) * size_t(ID);
        device bfloat* dst = idx_q_out + (size_t(t) * size_t(args.idx_q_heads) + size_t(ih)) * size_t(ID);
        float qv[4];
        float sq = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(src[d]);
            sq += qv[i] * qv[i];
        }
        const float inv = rsqrt(simd_sum(sq) / float(ID) + args.eps);
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(bfloat((qv[i] * inv) * iq_norm_sc[d]));
        }
        float rot[2] = {qv[0], qv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        qv[0] = rot[0]; qv[1] = rot[1];
        for (int i = 0; i < 4; ++i) dst[int(lane) + i * 32] = bfloat(qv[i]);
        return;
    }

    if (idx_blk == args.idx_q_heads) {
        const int tail_prefix = args.pos_offset & 3;
        if (t == 0 && tail_prefix > 0) {
            for (int tp = 0; tp < tail_prefix; ++tp) {
                for (int i = 0; i < 4; ++i) {
                    const int d = int(lane) + i * 32;
                    idx_k_chunk[size_t(tp) * size_t(ID) + size_t(d)] = idx_tail[size_t(tp) * size_t(ID) + size_t(d)];
                }
            }
        }
        const device bfloat* src = idx_qk_in + (size_t(t) * size_t(args.idx_q_heads + 1) + size_t(args.idx_q_heads)) * size_t(ID);
        device bfloat* dst = idx_k_chunk + size_t(tail_prefix + t) * size_t(ID);
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + i * 32;
            dst[d] = src[d];
        }
    }
}

// 2. Single-stream GQA 8:1 KV-Shared Split-K FlashDecode reading Q8_G32 KV pool
kernel void qwen4_qsa_decode_splitk_paged_q8_kernel(
    device float* partial_o [[buffer(0)]],
    device float* partial_ml [[buffer(1)]],
    const device bfloat* q_in [[buffer(2)]],
    const device Q8Head256* k_pool [[buffer(3)]],
    const device Q8Head256* v_pool [[buffer(4)]],
    const device int* block_table [[buffer(5)]],
    const device int* sel_blocks [[buffer(6)]],
    constant QsaDecodeArgs& args [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int sp = int(tgid.x);
    const int kh = int(tgid.y);
    if (sp >= args.num_splits || kh >= args.n_kv_heads) return;

    const int gqa_ratio = args.n_q_heads / args.n_kv_heads;
    const int qh = kh * gqa_ratio + int(sg);
    const bool valid_qh = (int(sg) < gqa_ratio) && (qh < args.n_q_heads);
    const int D = args.head_dim;  // 256

    const int complete_tokens = (args.kv_len / args.compress_ratio) * args.compress_ratio;
    const int tail_tokens = args.kv_len - complete_tokens;
    const int sparse_main = args.block_topk * args.compress_ratio;
    const int total_attended = args.use_sparse ? (sparse_main + tail_tokens) : args.kv_len;

    const int per_split = (total_attended + args.num_splits - 1) / args.num_splits;
    const int i0 = sp * per_split;
    const int i1 = min(total_attended, i0 + per_split);

    float4 qv0 = float4(0.0f), qv1 = float4(0.0f);
    if (valid_qh) {
        const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(q_in + size_t(qh) * size_t(D));
        qv0 = float4(q4[lane * 2 + 0]) * args.scale;
        qv1 = float4(q4[lane * 2 + 1]) * args.scale;
    }

    threadgroup bfloat4 sK[4][64];
    threadgroup bfloat4 sV[4][64];
    const int lt = int(tid >> 6);   // 0..3
    const int lv = int(tid & 63u);  // 0..63
    const int g = lv >> 3;          // 0..7 (8 char4 per 32-dim group)

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int blk_i = i0; blk_i < i1; blk_i += 4) {
        const int tile_len = min(4, i1 - blk_i);
        if (lt < tile_len) {
            const int idx = blk_i + lt;
            int pos = idx;
            if (args.use_sparse) {
                if (idx < sparse_main) pos = sel_blocks[idx >> 2] * 4 + (idx & 3);
                else pos = complete_tokens + (idx - sparse_main);
            }
            const int page = block_table[pos >> 4];
            const int slot = pos & 15;
            const size_t tok_head = (size_t(page) * 16ULL + size_t(slot)) * size_t(args.n_kv_heads) + size_t(kh);
            const device Q8Head256* khp = k_pool + tok_head;
            const device Q8Head256* vhp = v_pool + tok_head;
            sK[lt][lv] = bfloat4(float4(khp->q[lv]) * float(khp->scale[g]));
            sV[lt][lv] = bfloat4(float4(vhp->q[lv]) * float(vhp->scale[g]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_qh) {
            for (int ti = 0; ti < tile_len; ++ti) {
                const float4 dp = fma(qv1, float4(sK[ti][lane * 2 + 1]), qv0 * float4(sK[ti][lane * 2 + 0]));
                const float score = simd_sum((dp.x + dp.y) + (dp.z + dp.w));
                const float m_new = max(m_val, score);
                const float alpha = exp(m_val - m_new);
                const float p = exp(score - m_new);
                l_val = l_val * alpha + p;
                acc0 = fma(acc0, alpha, p * float4(sV[ti][lane * 2 + 0]));
                acc1 = fma(acc1, alpha, p * float4(sV[ti][lane * 2 + 1]));
                m_val = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_qh) {
        device float4* po4 = reinterpret_cast<device float4*>(
            partial_o + (size_t(qh) * size_t(args.num_splits) + size_t(sp)) * size_t(D));
        po4[lane * 2 + 0] = acc0;
        po4[lane * 2 + 1] = acc1;
        if (lane == 0) {
            const size_t ml_off = (size_t(qh) * size_t(args.num_splits) + size_t(sp)) * 2ULL;
            partial_ml[ml_off + 0] = m_val;
            partial_ml[ml_off + 1] = l_val;
        }
    }
}

// 3. Single-stream GQA 8:1 KV-Shared Paged Causal FlashAttention Prefill reading Q8_G32 KV pool
kernel void qwen4_qsa_prefill_flash_paged_q8_kernel(
    device bfloat* out [[buffer(0)]],
    const device bfloat* q_in [[buffer(1)]],
    const device bfloat* gate_in [[buffer(2)]],
    const device Q8Head256* k_pool [[buffer(3)]],
    const device Q8Head256* v_pool [[buffer(4)]],
    const device int* block_table [[buffer(5)]],
    const device int* sel_blocks [[buffer(6)]],
    constant QsaPrefillArgs& args [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int kh = int(tgid.x);
    const int t = int(tgid.y);
    if (kh >= args.n_kv_heads || t >= args.T) return;

    const int gqa_ratio = args.n_q_heads / args.n_kv_heads;
    const int qh = kh * gqa_ratio + int(sg);
    const bool valid_qh = (int(sg) < gqa_ratio) && (qh < args.n_q_heads);
    const int D = args.head_dim;

    const int kv_len = args.pos_offset + t + 1;
    const int complete_blocks = kv_len / args.compress_ratio;
    const bool use_sparse = (args.has_sparse != 0) && (complete_blocks > args.block_topk);
    const int complete_tokens = complete_blocks * args.compress_ratio;
    const int tail_tokens = kv_len - complete_tokens;
    const int sparse_main = args.block_topk * args.compress_ratio;
    const int total_attended = use_sparse ? (sparse_main + tail_tokens) : kv_len;

    const size_t q_row = (size_t(t) * size_t(args.n_q_heads) + size_t(valid_qh ? qh : 0)) * size_t(D);
    float4 qv0 = float4(0.0f), qv1 = float4(0.0f);
    if (valid_qh) {
        const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(q_in + q_row);
        qv0 = float4(q4[lane * 2 + 0]) * args.scale;
        qv1 = float4(q4[lane * 2 + 1]) * args.scale;
    }

    const device int* row_sel = use_sparse ? (sel_blocks + size_t(t) * size_t(args.block_topk)) : nullptr;

    threadgroup bfloat4 sK[4][64];
    threadgroup bfloat4 sV[4][64];
    const int lt = int(tid >> 6);
    const int lv = int(tid & 63u);
    const int g = lv >> 3;

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int blk_i = 0; blk_i < total_attended; blk_i += 4) {
        const int tile_len = min(4, total_attended - blk_i);
        if (lt < tile_len) {
            const int idx = blk_i + lt;
            int pos = idx;
            if (use_sparse) {
                if (idx < sparse_main) pos = row_sel[idx >> 2] * 4 + (idx & 3);
                else pos = complete_tokens + (idx - sparse_main);
            }
            const int page = block_table[pos >> 4];
            const int slot = pos & 15;
            const size_t tok_head = (size_t(page) * 16ULL + size_t(slot)) * size_t(args.n_kv_heads) + size_t(kh);
            const device Q8Head256* khp = k_pool + tok_head;
            const device Q8Head256* vhp = v_pool + tok_head;
            sK[lt][lv] = bfloat4(float4(khp->q[lv]) * float(khp->scale[g]));
            sV[lt][lv] = bfloat4(float4(vhp->q[lv]) * float(vhp->scale[g]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_qh) {
            for (int ti = 0; ti < tile_len; ++ti) {
                const float4 dp = fma(qv1, float4(sK[ti][lane * 2 + 1]), qv0 * float4(sK[ti][lane * 2 + 0]));
                const float score = simd_sum((dp.x + dp.y) + (dp.z + dp.w));
                const float m_new = max(m_val, score);
                const float alpha = exp(m_val - m_new);
                const float p = exp(score - m_new);
                l_val = l_val * alpha + p;
                acc0 = fma(acc0, alpha, p * float4(sV[ti][lane * 2 + 0]));
                acc1 = fma(acc1, alpha, p * float4(sV[ti][lane * 2 + 1]));
                m_val = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_qh) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        const device bfloat4* g4 = reinterpret_cast<const device bfloat4*>(gate_in + q_row);
        const float4 gv0 = float4(g4[lane * 2 + 0]);
        const float4 gv1 = float4(g4[lane * 2 + 1]);
        device bfloat4* o4 = reinterpret_cast<device bfloat4*>(out + q_row);
        o4[lane * 2 + 0] = bfloat4(float4(
            (acc0.x * inv_l) * fast_sigmoid(gv0.x), (acc0.y * inv_l) * fast_sigmoid(gv0.y),
            (acc0.z * inv_l) * fast_sigmoid(gv0.z), (acc0.w * inv_l) * fast_sigmoid(gv0.w)));
        o4[lane * 2 + 1] = bfloat4(float4(
            (acc1.x * inv_l) * fast_sigmoid(gv1.x), (acc1.y * inv_l) * fast_sigmoid(gv1.y),
            (acc1.z * inv_l) * fast_sigmoid(gv1.z), (acc1.w * inv_l) * fast_sigmoid(gv1.w)));
    }
}

// 4. Multi-stream (W=1..8) paged QKV prep -> Q8_G32 KV pool + inline indexer pooling
kernel void qwen4_qsa_qkv_prep_paged_multi_q8_kernel(
    device bfloat* q_out [[buffer(0)]],
    device bfloat* gate_out [[buffer(1)]],
    device Q8Head256* k_pool [[buffer(2)]],
    device Q8Head256* v_pool [[buffer(3)]],
    device bfloat* pk_pool [[buffer(4)]],
    device bfloat* idx_q_out [[buffer(5)]],
    const device int* bt_multi [[buffer(6)]],
    const device bfloat* q_proj_in [[buffer(7)]],
    const device bfloat* k_proj_in [[buffer(8)]],
    const device bfloat* v_proj_in [[buffer(9)]],
    const device bfloat* idx_qk_in [[buffer(10)]],
    const device float* q_norm_sc [[buffer(11)]],
    const device float* k_norm_sc [[buffer(12)]],
    const device float* iq_norm_sc [[buffer(13)]],
    const device float* ik_norm_sc [[buffer(14)]],
    device bfloat* tail0 [[buffer(15)]],
    device bfloat* tail1 [[buffer(16)]],
    device bfloat* tail2 [[buffer(17)]],
    device bfloat* tail3 [[buffer(18)]],
    device bfloat* tail4 [[buffer(19)]],
    device bfloat* tail5 [[buffer(20)]],
    device bfloat* tail6 [[buffer(21)]],
    device bfloat* tail7 [[buffer(22)]],
    constant QsaPrepMultiArgs& args [[buffer(23)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int blk = int(tgid.x);
    const int s = int(tgid.y);
    if (s >= args.W) return;

    const int pos = args.pos[s];
    const int D = args.head_dim;       // 256
    const int ID = args.idx_head_dim;  // 128

    if (blk < args.n_q_heads) {
        const int h = blk;
        const device bfloat* src_q = q_proj_in + (size_t(s) * size_t(args.n_q_heads) + size_t(h)) * size_t(2 * D);
        const device bfloat* src_g = src_q + D;
        device bfloat* dst_q = q_out + (size_t(s) * size_t(args.n_q_heads) + size_t(h)) * size_t(D);
        device bfloat* dst_g = gate_out + (size_t(s) * size_t(args.n_q_heads) + size_t(h)) * size_t(D);
        float qv[8];
        float sq = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            dst_g[d] = src_g[d];
            qv[i] = float(src_q[d]);
            sq += qv[i] * qv[i];
        }
        const float inv = rsqrt(simd_sum(sq) / float(D) + args.eps);
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(bfloat((qv[i] * inv) * q_norm_sc[d]));
        }
        float rot[2] = {qv[0], qv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        qv[0] = rot[0]; qv[1] = rot[1];
        for (int i = 0; i < 8; ++i) dst_q[int(lane) + i * 32] = bfloat(qv[i]);
        return;
    }

    if (blk < args.n_q_heads + args.n_kv_heads) {
        const int kh = blk - args.n_q_heads;
        const int page = bt_multi[s * args.bt_stride + (pos >> 4)];
        const int slot = pos & 15;
        const size_t dst_head = (size_t(page) * 16ULL + size_t(slot)) * size_t(args.n_kv_heads) + size_t(kh);
        const device bfloat* src_k = k_proj_in + (size_t(s) * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);
        const device bfloat* src_v = v_proj_in + (size_t(s) * size_t(args.n_kv_heads) + size_t(kh)) * size_t(D);
        float kv[8];
        float vv[8];
        float sq = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            vv[i] = float(src_v[d]);
            kv[i] = float(src_k[d]);
            sq += kv[i] * kv[i];
        }
        store_q8_head256_simd(v_pool + dst_head, vv, lane);

        const float inv = rsqrt(simd_sum(sq) / float(D) + args.eps);
        for (int i = 0; i < 8; ++i) {
            const int d = int(lane) + i * 32;
            kv[i] = float(bfloat((kv[i] * inv) * k_norm_sc[d]));
        }
        float rot[2] = {kv[0], kv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        kv[0] = rot[0]; kv[1] = rot[1];
        store_q8_head256_simd(k_pool + dst_head, kv, lane);
        return;
    }

    const int idx_blk = blk - (args.n_q_heads + args.n_kv_heads);
    if (idx_blk < args.idx_q_heads) {
        const int ih = idx_blk;
        const device bfloat* src = idx_qk_in + (size_t(s) * size_t(args.idx_q_heads + 1) + size_t(ih)) * size_t(ID);
        device bfloat* dst = idx_q_out + (size_t(s) * size_t(args.idx_q_heads) + size_t(ih)) * size_t(ID);
        float qv[4];
        float sq = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(src[d]);
            sq += qv[i] * qv[i];
        }
        const float inv = rsqrt(simd_sum(sq) / float(ID) + args.eps);
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + i * 32;
            qv[i] = float(bfloat((qv[i] * inv) * iq_norm_sc[d]));
        }
        float rot[2] = {qv[0], qv[1]};
        apply_partial_rope_64_simd(rot, int(lane), pos, args.rope_theta);
        qv[0] = rot[0]; qv[1] = rot[1];
        for (int i = 0; i < 4; ++i) dst[int(lane) + i * 32] = bfloat(qv[i]);
        return;
    }

    if (idx_blk == args.idx_q_heads) {
        device bfloat* tail = (s == 0) ? tail0 : (s == 1) ? tail1 : (s == 2) ? tail2 : (s == 3) ? tail3
                            : (s == 4) ? tail4 : (s == 5) ? tail5 : (s == 6) ? tail6 : tail7;
        const device bfloat* src = idx_qk_in + (size_t(s) * size_t(args.idx_q_heads + 1) + size_t(args.idx_q_heads)) * size_t(ID);
        const int tslot = pos & 3;
        if (tslot < 3) {
            device bfloat* dst = tail + size_t(tslot) * size_t(ID);
            for (int i = 0; i < 4; ++i) {
                const int d = int(lane) + i * 32;
                dst[d] = src[d];
            }
        } else {
            float kv[4];
            float sq = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int d = int(lane) + i * 32;
                const float sum = float(tail[0 * ID + d]) + float(tail[1 * ID + d]) +
                                  float(tail[2 * ID + d]) + float(src[d]);
                kv[i] = float(bfloat(sum * 0.25f));
                sq += kv[i] * kv[i];
            }
            const float inv = rsqrt(simd_sum(sq) / float(ID) + args.eps);
            for (int i = 0; i < 4; ++i) {
                const int d = int(lane) + i * 32;
                kv[i] = float(bfloat((kv[i] * inv) * ik_norm_sc[d]));
            }
            const int raw_pos0 = pos - 3;
            float rot[2] = {kv[0], kv[1]};
            apply_partial_rope_64_simd(rot, int(lane), raw_pos0, args.rope_theta);
            kv[0] = rot[0]; kv[1] = rot[1];
            const int blk_id = pos >> 2;
            const int page = bt_multi[s * args.bt_stride + (blk_id >> 2)];
            const int slot_b = blk_id & 3;
            device bfloat* dst = pk_pool + (size_t(page) * 4ULL + size_t(slot_b)) * size_t(ID);
            for (int i = 0; i < 4; ++i) dst[int(lane) + i * 32] = bfloat(kv[i]);
        }
    }
}

// 5. Multi-stream (W=1..8) GQA 8:1 KV-Shared Split-K FlashDecode reading Q8_G32 KV pool
kernel void qwen4_qsa_decode_splitk_paged_multi_q8_kernel(
    device float* partial_o [[buffer(0)]],
    device float* partial_ml [[buffer(1)]],
    const device bfloat* q_in [[buffer(2)]],
    const device Q8Head256* k_pool [[buffer(3)]],
    const device Q8Head256* v_pool [[buffer(4)]],
    const device int* bt_multi [[buffer(5)]],
    const device int* sel_multi [[buffer(6)]],
    constant QsaDecodeMultiArgs& args [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int sp = int(tgid.x);
    const int kh = int(tgid.y);
    const int s = int(tgid.z);
    if (sp >= args.num_splits || kh >= args.n_kv_heads || s >= args.W) return;

    const int gqa_ratio = args.n_q_heads / args.n_kv_heads;
    const int qh = kh * gqa_ratio + int(sg);
    const bool valid_qh = (int(sg) < gqa_ratio) && (qh < args.n_q_heads);
    const int D = args.head_dim;
    const int kv_len = args.kv_len[s];
    const int use_sparse = args.use_sparse[s];

    const int complete_tokens = (kv_len / args.compress_ratio) * args.compress_ratio;
    const int tail_tokens = kv_len - complete_tokens;
    const int sparse_main = args.block_topk * args.compress_ratio;
    const int total_attended = use_sparse ? (sparse_main + tail_tokens) : kv_len;

    const int per_split = (total_attended + args.num_splits - 1) / args.num_splits;
    const int i0 = sp * per_split;
    const int i1 = min(total_attended, i0 + per_split);

    float4 qv0 = float4(0.0f), qv1 = float4(0.0f);
    if (valid_qh) {
        const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(
            q_in + (size_t(s) * size_t(args.n_q_heads) + size_t(qh)) * size_t(D));
        qv0 = float4(q4[lane * 2 + 0]) * args.scale;
        qv1 = float4(q4[lane * 2 + 1]) * args.scale;
    }

    const device int* bt = bt_multi + size_t(s) * size_t(args.bt_stride);
    const device int* sel = sel_multi + size_t(s) * size_t(args.block_topk);

    threadgroup bfloat4 sK[4][64];
    threadgroup bfloat4 sV[4][64];
    const int lt = int(tid >> 6);
    const int lv = int(tid & 63u);
    const int g = lv >> 3;

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int blk_i = i0; blk_i < i1; blk_i += 4) {
        const int tile_len = min(4, i1 - blk_i);
        if (lt < tile_len) {
            const int idx = blk_i + lt;
            int pos = idx;
            if (use_sparse) {
                if (idx < sparse_main) pos = sel[idx >> 2] * 4 + (idx & 3);
                else pos = complete_tokens + (idx - sparse_main);
            }
            const int page = bt[pos >> 4];
            const int slot = pos & 15;
            const size_t tok_head = (size_t(page) * 16ULL + size_t(slot)) * size_t(args.n_kv_heads) + size_t(kh);
            const device Q8Head256* khp = k_pool + tok_head;
            const device Q8Head256* vhp = v_pool + tok_head;
            sK[lt][lv] = bfloat4(float4(khp->q[lv]) * float(khp->scale[g]));
            sV[lt][lv] = bfloat4(float4(vhp->q[lv]) * float(vhp->scale[g]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_qh) {
            for (int ti = 0; ti < tile_len; ++ti) {
                const float4 dp = fma(qv1, float4(sK[ti][lane * 2 + 1]), qv0 * float4(sK[ti][lane * 2 + 0]));
                const float score = simd_sum((dp.x + dp.y) + (dp.z + dp.w));
                const float m_new = max(m_val, score);
                const float alpha = exp(m_val - m_new);
                const float p = exp(score - m_new);
                l_val = l_val * alpha + p;
                acc0 = fma(acc0, alpha, p * float4(sV[ti][lane * 2 + 0]));
                acc1 = fma(acc1, alpha, p * float4(sV[ti][lane * 2 + 1]));
                m_val = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_qh) {
        const size_t head_slot = (size_t(s) * size_t(args.n_q_heads) + size_t(qh)) * size_t(args.num_splits) + size_t(sp);
        device float4* po4 = reinterpret_cast<device float4*>(partial_o + head_slot * size_t(D));
        po4[lane * 2 + 0] = acc0;
        po4[lane * 2 + 1] = acc1;
        if (lane == 0) {
            partial_ml[head_slot * 2ULL + 0] = m_val;
            partial_ml[head_slot * 2ULL + 1] = l_val;
        }
    }
}
