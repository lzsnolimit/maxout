#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink4060 {

struct ChatContentPart {
    std::string type = "text";      // "text", "input_text", "image", "input_image", "image_url", "audio", ...
    std::string text;               // for text parts
    int num_image_tokens = 1;       // for image parts: number of <|unused_200054|> placeholders to emit
};

struct ChatImageSpan {
    int start_pos = 0;
    int num_tokens = 0;
};

struct ChatToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;  // canonical compact sorted-key JSON object string
};

struct ChatMessage {
    std::string role;               // "system", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;  // optional for assistant turns
    std::string name;               // optional for tool / assistant turns
    std::vector<ChatContentPart> parts;  // non-empty for multimodal content array messages
    std::vector<ChatToolCall> tool_calls;  // optional for assistant turns
    std::string tool_call_id;              // optional for tool turns
};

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
    BpeTokenizer() = default;

    // Load HuggingFace tokenizer.json (pure C++20, zero Python).
    bool load_from_file(const std::string& path, std::string* err = nullptr);
    bool load_from_json_str(const std::string& json_text, std::string* err = nullptr);

    bool is_loaded() const { return loaded_; }
    size_t vocab_size() const { return id_to_token_.size(); }
    int32_t eos_token_id() const { return eos_id_; }
    int32_t pad_token_id() const { return pad_id_; }

    // Exact HF tokenizers encode (o200k_base regex pre-tokenizer + GPT-2 byte-level + ignore_merges + BPE).
    // When parse_special=true (matching HF tokenizers), added_tokens are matched literally before BPE.
    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;

    // Exact decode back to UTF-8 text.
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;
    std::string decode_token(int32_t id, bool skip_special_tokens = false) const;

    // Lookup token string -> ID (-1 if not found).
    int32_t token_to_id(const std::string& token) const;
    bool is_special_token(int32_t id) const {
        return (id >= 0 && static_cast<size_t>(id) < id_is_special_.size()) &&
               (id_is_special_[static_cast<size_t>(id)] != 0);
    }

    // Render Inkling-2 chat template (matching upstream Inkling-2 chat_template.jinja).
    // reasoning_effort: "none", "minimal", "low", "medium", "high", "xhigh", "max", or numeric string in [0.0, 0.99].
    static bool render_chat_template(const std::vector<ChatMessage>& messages,
                                     const std::string& reasoning_effort,
                                     std::string& out_prompt,
                                     std::string* err = nullptr,
                                     const std::string& tools_declare_json = "");

    // Structural multimodal chat tokenization: matches render_chat_template() identically while
    // recording exact token spans for each image content part and keeping literal special-token
    // strings inside user/system/tool text from hijacking image placeholders or control tags.
    bool tokenize_chat_messages(const std::vector<ChatMessage>& messages,
                                const std::string& reasoning_effort,
                                std::vector<int32_t>& out_ids,
                                std::vector<ChatImageSpan>* out_image_spans = nullptr,
                                std::string* err = nullptr,
                                const std::string& tools_declare_json = "") const;

    // Pre-tokenizer exposed for unit testing against o200k_base rules.
    static std::vector<std::string> pretokenize_o200k(const std::string& text);

private:
    void init_byte_tables();
    void bpe_encode_piece(const std::string& raw_utf8, std::vector<int32_t>& out) const;
    std::string bytes_to_gpt2_unicode(const std::string& bytes) const;
    std::string gpt2_unicode_to_bytes(const std::string& text) const;

    bool loaded_ = false;
    bool ignore_merges_ = true;
    int32_t eos_id_ = 200006;
    int32_t pad_id_ = 199999;

    std::unordered_map<std::string, int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::vector<uint8_t> id_is_special_;

    // Merge rank map: key = (uint64_t(first_id) << 32) | uint32_t(second_id), value = (rank, merged_id)
    struct MergeInfo {
        uint32_t rank = 0;
        int32_t merged_id = -1;
    };
    std::unordered_map<uint64_t, MergeInfo> merges_;

    // Sorted longest-first for greedy literal special-token splitting
    std::vector<AddedToken> added_tokens_;
    std::unordered_map<std::string, int32_t> added_token_map_;

    // GPT-2 byte-level codec tables
    std::string byte_to_u8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
};

}  // namespace ink4060
