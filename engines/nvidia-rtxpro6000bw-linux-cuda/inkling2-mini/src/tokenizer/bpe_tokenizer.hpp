// Byte-level BPE tokenizer for the official tokenizer.json of thinkingmachines/Inkling-2-Mini (commit fcd43a42).
// Rules of that file: no normalizer; pre-tokenizer = o200k split regex (behaviour Isolated) + ByteLevel without
// its own regex; BPE with ignore_merges = true; 60 added tokens, all special, no strip flags. Encoding with
// parse_special = true matches added tokens literally first (the HF tokenizers default).
// Ported from engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/src/tokenizer/bpe_tokenizer.hpp.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mx {

struct AddedToken {
    int32_t id = -1;
    std::string content;
    bool special = false;
    bool single_word = false;
    bool lstrip = false;
    bool rstrip = false;
    bool normalized = false;
};

class BpeTokenizer {
public:
    bool load_from_file(const std::string& path, std::string* err = nullptr);
    bool load_from_json_str(const std::string& json_text, std::string* err = nullptr);

    bool is_loaded() const { return loaded_; }
    size_t vocab_size() const { return id_to_token_.size(); }
    // "<|content_model_end_sampling|>" (200006 in the official file) and "<|endoftext|>" (199999).
    int32_t eos_token_id() const { return eos_id_; }
    int32_t pad_token_id() const { return pad_id_; }

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    // Bytes of the tokens. A special token gives its text, or nothing with skip_special_tokens.
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;
    std::string decode_token(int32_t id, bool skip_special_tokens = false) const;

    int32_t token_to_id(const std::string& token) const;  // -1 if unknown
    bool is_special_token(int32_t id) const {
        return id >= 0 && static_cast<size_t>(id) < id_is_special_.size() && id_is_special_[static_cast<size_t>(id)] != 0;
    }

    // The o200k split rule, exposed for tests.
    static std::vector<std::string> pretokenize_o200k(const std::string& text);

private:
    void init_byte_tables();
    void bpe_encode_piece(const std::string& raw_utf8, std::vector<int32_t>& out) const;
    std::string bytes_to_gpt2_unicode(const std::string& bytes) const;
    std::string gpt2_unicode_to_bytes(const std::string& text) const;

    bool loaded_ = false;
    bool ignore_merges_ = true;
    int32_t eos_id_ = -1;
    int32_t pad_id_ = -1;

    std::unordered_map<std::string, int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::vector<uint8_t> id_is_special_;

    struct MergeInfo {
        uint32_t rank = 0;
        int32_t merged_id = -1;
    };
    std::unordered_map<uint64_t, MergeInfo> merges_;  // key (first_id << 32) | second_id

    std::vector<AddedToken> added_tokens_;  // longest first, for literal matching
    std::unordered_map<std::string, int32_t> added_token_map_;

    std::string byte_to_u8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
};

}  // namespace mx
