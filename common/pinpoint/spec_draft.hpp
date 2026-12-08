#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace pinpoint {

// Fast, zero-GPU-cost incremental Suffix / N-gram Lookup Drafter.
// Indexes prompt + generated tokens in O(1) per token and drafts up to K continuation
// tokens in <20 us on CPU. Always verifies exact token match before returning drafts
// (zero hash-collision false drafts). Strictly lossless when paired with target verify.
class SuffixDraftIndex {
public:
    static constexpr int kMaxIndexedTokens = 131072;

    void reset() {
        tokens_.clear();
        tbl6_.clear();
        tbl4_.clear();
        tbl3_.clear();
        tbl2_.clear();
        active_chunks_mask_ = kDefaultActiveChunksMask;
        short_ngram_cooldown_ = 0;
    }

    // Default active 4K-row lm_head chunks for MTP draft:
    //   chunks 0..15  -> token IDs 0..65535 (core BPE English/code/ASCII/JSON/punctuation, >99.5% coverage)
    //   chunk  60     -> token IDs 245760..248319 (special tokens: <|im_end|>, </think>, <tool_call>)
    static constexpr uint64_t kDefaultActiveChunksMask = 0xFFFFULL | (1ULL << 60);

    uint64_t active_vocab_chunks() const { return active_chunks_mask_; }

    void mark_vocab_token(int32_t tok) {
        if (tok >= 0) {
            const uint32_t c = static_cast<uint32_t>(tok) >> 12;
            if (c < 64u) {
                active_chunks_mask_ |= (1ULL << c);
            }
        }
    }

    void append_tokens(const int32_t* toks, int count) {
        if (!toks || count <= 0) return;
        // If a massive prompt arrives, mark vocab chunks for all tokens and index the tail window.
        for (int i = 0; i < count; ++i) {
            mark_vocab_token(toks[i]);
        }
        int start = 0;
        if (count > kMaxIndexedTokens) {
            reset_index_only();
            start = count - kMaxIndexedTokens;
        } else if (static_cast<int>(tokens_.size()) + count > kMaxIndexedTokens) {
            // Retain the most recent half + new tokens cleanly.
            const int keep = std::min(static_cast<int>(tokens_.size()), kMaxIndexedTokens / 2);
            std::vector<int32_t> tail(tokens_.end() - keep, tokens_.end());
            reset_index_only();
            tokens_.reserve(static_cast<size_t>(keep + count));
            for (int32_t t : tail) push_one_indexed(t);
        } else {
            tokens_.reserve(tokens_.size() + static_cast<size_t>(count));
        }
        for (int i = start; i < count; ++i) {
            push_one_indexed(toks[i]);
        }
    }

    void append_token(int32_t tok) {
        mark_vocab_token(tok);
        if (static_cast<int>(tokens_.size()) >= kMaxIndexedTokens) {
            const int keep = kMaxIndexedTokens / 2;
            std::vector<int32_t> tail(tokens_.end() - keep, tokens_.end());
            reset_index_only();
            tokens_.reserve(static_cast<size_t>(keep + 1024));
            for (int32_t t : tail) push_one_indexed(t);
        }
        push_one_indexed(tok);
    }

    size_t size() const { return tokens_.size(); }

    // Draft up to `max_k` tokens following `anchor_token` (which is the next token to be fed
    // into the model; it may or may not already be appended at the back of tokens_).
    // If `anchor_already_appended == false`, searches for the suffix [...tokens_.back(), anchor_token].
    // Returns number of drafted tokens written to `out_drafts` (0..max_k).
    // If `out_matched_ngram != nullptr`, writes the matched n-gram order (0 if no match).
    int draft(int32_t anchor_token, int max_k, int min_ngram,
              std::vector<int32_t>& out_drafts,
              bool anchor_already_appended = false,
              int* out_matched_ngram = nullptr) const {
        out_drafts.clear();
        if (out_matched_ngram) *out_matched_ngram = 0;
        if (max_k <= 0 || tokens_.empty()) return 0;
        const int eff_min = std::clamp(min_ngram, 2, 6);

        // Construct the trailing 6 tokens ending with anchor_token.
        const int n_tok = static_cast<int>(tokens_.size());
        int32_t tail[6] = {0, 0, 0, 0, 0, 0};
        int tail_len = 0;
        if (anchor_already_appended) {
            tail_len = std::min(6, n_tok);
            for (int i = 0; i < tail_len; ++i) {
                tail[6 - tail_len + i] = tokens_[static_cast<size_t>(n_tok - tail_len + i)];
            }
        } else {
            const int take = std::min(5, n_tok);
            tail_len = take + 1;
            for (int i = 0; i < take; ++i) {
                tail[6 - tail_len + i] = tokens_[static_cast<size_t>(n_tok - take + i)];
            }
            tail[5] = anchor_token;
        }

        // Exclude the current suffix itself when anchor_already_appended == true.
        const int max_match_end = anchor_already_appended ? (n_tok - 2) : (n_tok - 1);
        if (max_match_end < eff_min - 1) return 0;

        auto try_ngram = [&](int ng, const std::unordered_map<uint64_t, PosPair>& tbl, bool require_repeat) -> int {
            if (tail_len < ng || ng < eff_min) return 0;
            const int32_t* key_ptr = tail + (6 - ng);
            const uint64_t h = hash_ngram(key_ptr, ng);
            auto it = tbl.find(h);
            if (it == tbl.end()) return 0;
            const PosPair& pp = it->second;
            if (require_repeat && pp.prev < 0) return 0;

            const int32_t cands[2] = {pp.latest, pp.prev};
            for (int ci = 0; ci < 2; ++ci) {
                const int m = cands[ci];
                if (m < ng - 1 || m > max_match_end) continue;
                // Exact collision-free verification of all ng tokens!
                bool exact = true;
                for (int j = 0; j < ng; ++j) {
                    if (tokens_[static_cast<size_t>(m - ng + 1 + j)] != key_ptr[j]) {
                        exact = false;
                        break;
                    }
                }
                if (!exact) continue;

                // Extract up to max_k continuation tokens starting at m + 1.
                // If the continuation reaches the end of tokens_, allow periodic extension
                // from the matched cycle (great for repeated indentation/tables/JSON/code!).
                const int avail = (anchor_already_appended ? n_tok : (n_tok + 1)) - (m + 1);
                if (avail <= 0) continue;
                out_drafts.reserve(static_cast<size_t>(max_k));
                for (int k = 0; k < max_k; ++k) {
                    const int src_pos = m + 1 + k;
                    if (src_pos < n_tok) {
                        out_drafts.push_back(tokens_[static_cast<size_t>(src_pos)]);
                    } else if (!anchor_already_appended && src_pos == n_tok) {
                        out_drafts.push_back(anchor_token);
                    } else {
                        // Periodic extension from already-drafted tokens (only if we already have >= 1 real token)
                        const int off = src_pos - (anchor_already_appended ? n_tok : (n_tok + 1));
                        if (off >= 0 && off < static_cast<int>(out_drafts.size())) {
                            out_drafts.push_back(out_drafts[static_cast<size_t>(off)]);
                        } else {
                            break;
                        }
                    }
                }
                return static_cast<int>(out_drafts.size());
            }
            return 0;
        };

        // Longest-first search: 6-gram -> 4-gram -> 3-gram -> repeated 2-gram.
        if (int got = try_ngram(6, tbl6_, false); got > 0) {
            if (out_matched_ngram) *out_matched_ngram = 6;
            return got;
        }
        if (int got = try_ngram(4, tbl4_, false); got > 0) {
            if (out_matched_ngram) *out_matched_ngram = 4;
            return got;
        }
        if (short_ngram_cooldown_ == 0) {
            if (int got = try_ngram(3, tbl3_, false); got > 0) {
                if (out_matched_ngram) *out_matched_ngram = 3;
                return got;
            }
            if (eff_min <= 2) {
                if (int got = try_ngram(2, tbl2_, true); got > 0) {
                    if (out_matched_ngram) *out_matched_ngram = 2;
                    return got;
                }
            }
        }
        return 0;
    }

    // Adaptive cooldown for short (<=3-gram) accidental matches on novel prose:
    // If a <=3-gram match yields 0 accepted tokens, require >=4-gram for the next 3 rounds.
    void note_round_outcome(bool used_suffix, int matched_ng, int accepted) {
        if (used_suffix && matched_ng <= 3) {
            if (accepted == 0) {
                short_ngram_cooldown_ = 3;
            } else if (short_ngram_cooldown_ > 0) {
                --short_ngram_cooldown_;
            }
        } else if (short_ngram_cooldown_ > 0) {
            --short_ngram_cooldown_;
        }
    }

private:
    struct PosPair {
        int32_t latest = -1;
        int32_t prev = -1;
    };

    static inline uint64_t hash_ngram(const int32_t* p, int n) {
        uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(n);
        for (int i = 0; i < n; ++i) {
            uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(p[i])) + 0x9E3779B97F4A7C15ULL;
            v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
            h ^= v;
            h *= 1099511628211ULL;
        }
        return h ^ (h >> 31);
    }

    static inline void insert_pos(std::unordered_map<uint64_t, PosPair>& tbl, uint64_t h, int32_t pos) {
        auto it = tbl.find(h);
        if (it == tbl.end()) {
            tbl.emplace(h, PosPair{pos, -1});
        } else {
            it->second.prev = it->second.latest;
            it->second.latest = pos;
        }
    }

    void reset_index_only() {
        tokens_.clear();
        tbl6_.clear();
        tbl4_.clear();
        tbl3_.clear();
        tbl2_.clear();
    }

    void push_one_indexed(int32_t tok) {
        const int32_t pos = static_cast<int32_t>(tokens_.size());
        tokens_.push_back(tok);
        const int len = pos + 1;
        const int32_t* base = tokens_.data();
        if (len >= 2) insert_pos(tbl2_, hash_ngram(base + len - 2, 2), pos);
        if (len >= 3) insert_pos(tbl3_, hash_ngram(base + len - 3, 3), pos);
        if (len >= 4) insert_pos(tbl4_, hash_ngram(base + len - 4, 4), pos);
        if (len >= 6) insert_pos(tbl6_, hash_ngram(base + len - 6, 6), pos);
    }

    std::vector<int32_t> tokens_;
    std::unordered_map<uint64_t, PosPair> tbl6_;
    std::unordered_map<uint64_t, PosPair> tbl4_;
    std::unordered_map<uint64_t, PosPair> tbl3_;
    std::unordered_map<uint64_t, PosPair> tbl2_;
    uint64_t active_chunks_mask_ = kDefaultActiveChunksMask;
    int short_ngram_cooldown_ = 0;
};

}  // namespace pinpoint
