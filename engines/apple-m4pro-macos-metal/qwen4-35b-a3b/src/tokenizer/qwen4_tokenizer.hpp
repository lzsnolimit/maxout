#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

// Native C++ Qwen4 tiktoken BPE tokenizer + Qwen4 chat framing.
// Loads `tiktoken.model` (248,044 base tokens) + `tokenizer_config.json` special tokens (276 slots).
class Qwen4Tokenizer {
public:
    bool load(const std::string& model_dir, std::string* err = nullptr);

    std::vector<int32_t> encode(const std::string& text, bool allow_special = false) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(int32_t id) const;

    // Build standard Qwen4 chat prompt token IDs:
    //   <|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n
    std::vector<int32_t> encode_chat_prompt(const std::string& system_prompt,
                                            const std::string& user_prompt,
                                            bool enable_thinking = false) const;

    int vocab_size() const { return static_cast<int>(id_to_bytes_.size()); }
    int32_t eos_id() const { return eos_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    bool is_special(int32_t id) const { return id >= num_base_tokens_; }

private:
    void bpe_encode_chunk(const std::string& chunk, std::vector<int32_t>& out) const;
    void encode_ordinary(const std::string& text, std::vector<int32_t>& out) const;

    int num_base_tokens_ = 0;
    int32_t eos_id_ = 248044;
    int32_t im_start_id_ = 248045;
    int32_t im_end_id_ = 248046;
    std::vector<std::string> id_to_bytes_;
    std::unordered_map<std::string, int32_t> bytes_to_id_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    std::vector<std::pair<std::string, int32_t>> specials_by_len_desc_;
};

}  // namespace qwen4
