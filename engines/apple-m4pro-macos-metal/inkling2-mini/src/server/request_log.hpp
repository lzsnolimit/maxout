#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink4060 {

struct LoggedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct LoggedRequestInput {
    std::string id;
    std::string protocol;     // "openai" | "anthropic"
    std::string endpoint;     // "/v1/chat/completions", "/v1/messages", etc.
    std::string model;
    bool stream = false;
    int http_status = 200;
    std::string finish_reason;
    std::string error;

    // Each element is a canonical JSON object string representing one input message
    // (with raw images already saved via save_image() and referenced by filename).
    std::vector<std::string> canonical_messages_json;
    std::string tools_json;

    std::string response_thinking;
    std::string response_content;
    std::vector<LoggedToolCall> response_tool_calls;
    std::vector<std::string> image_files;

    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    double prompt_ms = 0.0;
    double predicted_ms = 0.0;
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
    uint64_t draft_proposed = 0;
    uint64_t draft_accepted = 0;
};

struct RequestLogStats {
    uint64_t used_bytes = 0;
    uint64_t max_bytes = 0;
    size_t entry_count = 0;
    size_t blob_count = 0;
    size_t image_count = 0;
    std::string logs_dir;
};

// Personal self-hosted request & image logger (<app_dir>/logs/, default 500 MB cap).
// Content-addresses message blobs & raw images and deduplicates shared multi-turn prefixes
// via (prefix_ref, prefix_len, delta_messages), with strict total disk cap & automatic pruning.
class RequestLogStore {
public:
    RequestLogStore() = default;

    bool init(const std::string& logs_dir,
              uint64_t max_bytes = 500ULL * 1024 * 1024,
              std::string* err = nullptr);

    bool is_open() const { return open_; }

    // Content-addressed raw image save (<hash32>.<ext>). Safe to call concurrently.
    std::string save_image(const uint8_t* data, size_t len, const std::string& media_type);

    // Log a completed/failed request with shared-prefix deduplication and cap enforcement.
    void log_request(const LoggedRequestInput& in);

    // Optional defense-in-depth: redact any occurrence of the active API key in logged errors/previews.
    void set_redacted_api_key(const std::string& api_key);

    // Recent request summaries (newest first) + storage stats JSON for Web UI / API.
    std::string list_recent_json(size_t limit = 50) const;

    // Full reconstructed request detail JSON (resolving prefix_ref chain + loading blobs).
    bool get_detail_json(const std::string& id, std::string& out_json) const;

    // Read a stored image file by safe basename (<hex32>.<ext>).
    bool read_image_file(const std::string& filename,
                         std::vector<uint8_t>& out_bytes,
                         std::string& out_mime) const;

    RequestLogStats stats() const;

private:
    struct IndexEntry {
        std::string id;
        uint64_t ts_ms = 0;
        std::string protocol;
        std::string endpoint;
        std::string model;
        bool stream = false;
        int http_status = 200;
        std::string finish_reason;
        std::string error;

        std::string prefix_ref;
        size_t prefix_len = 0;
        std::vector<std::string> delta_blobs;  // blob hashes for messages[prefix_len .. total-1]
        size_t total_messages = 0;
        std::string tools_blob;
        std::vector<std::string> image_files;

        std::string response_thinking_blob;
        std::string response_content_blob;
        std::string response_tools_blob;
        std::string preview;

        int prompt_tokens = 0;
        int cached_tokens = 0;
        int completion_tokens = 0;
        double prompt_ms = 0.0;
        double predicted_ms = 0.0;
        double prefill_tps = 0.0;
        double decode_tps = 0.0;
        uint64_t draft_proposed = 0;
        uint64_t draft_accepted = 0;
    };

    std::string write_blob_locked(const std::string& content);
    bool read_blob_file(const std::string& hash, std::string& out) const;
    std::vector<std::string> resolve_all_msg_blobs_locked(const IndexEntry& e) const;
    std::string serialize_entry_line(const IndexEntry& e) const;
    bool parse_entry_line(const std::string& line, IndexEntry& out) const;
    void rebuild_prefix_index_locked();
    void load_existing_jsonl_locked();
    void rewrite_jsonl_locked();
    uint64_t compute_disk_usage_locked(size_t* out_blobs = nullptr, size_t* out_imgs = nullptr) const;
    void enforce_cap_locked();

    mutable std::mutex mu_;
    bool open_ = false;
    std::string logs_dir_;
    std::string blobs_dir_;
    std::string images_dir_;
    std::string jsonl_path_;
    uint64_t max_bytes_ = 500ULL * 1024 * 1024;

    std::vector<IndexEntry> entries_;
    std::unordered_map<std::string, size_t> id_to_idx_;
    // Rolling prefix hash -> (req_id, prefix_len)
    std::unordered_map<std::string, std::pair<std::string, size_t>> prefix_index_;
    // Recently saved image filenames -> unix_ms (protects in-flight requests from concurrent GC)
    std::unordered_map<std::string, uint64_t> pinned_images_;
    std::string redacted_api_key_;
};

}  // namespace ink4060
