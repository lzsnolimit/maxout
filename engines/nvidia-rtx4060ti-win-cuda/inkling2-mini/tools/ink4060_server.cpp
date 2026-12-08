#include "cache/cuda_backend.hpp"
#include "cache/kv_pool.hpp"
#include "cache/prefix_cache.hpp"
#include "cache/ssd_cache.hpp"
#include "core/config.hpp"
#include "core/path_utils.hpp"
#include "engine/dspark.hpp"
#include "engine/model_runner.hpp"
#include "engine/vision.hpp"
#include "format/ik4060_loader.hpp"
#include "server/http_server.hpp"
#include "server/request_log.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#else
#include <unistd.h>
#endif

using namespace ink4060;

namespace {

namespace fs = std::filesystem;

std::atomic<bool> g_stop_requested{false};
std::atomic<bool> g_server_ready{false};
std::atomic<bool> g_shutdown_done{false};

void signal_handler(int) {
    g_stop_requested.store(true);
}

#if defined(_WIN32)
BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    switch (ctrl_type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            g_stop_requested.store(true);
            if (!g_server_ready.load()) {
                return FALSE;
            }
            for (int i = 0; i < 50 && !g_shutdown_done.load(); ++i) {
                Sleep(100);
            }
            return TRUE;
        default:
            return FALSE;
    }
}
#endif

fs::path get_app_dir() {
#if defined(_WIN32)
    std::wstring wbuf(4096, L'\0');
    DWORD len = GetModuleFileNameW(nullptr, wbuf.data(), static_cast<DWORD>(wbuf.size()));
    if (len > 0 && len < wbuf.size()) {
        wbuf.resize(len);
        return fs::path(wbuf).parent_path();
    }
#elif defined(__linux__)
    char buf[4096] = {};
    ssize_t len = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        return fs::path(buf).parent_path();
    }
#endif
    std::error_code ec;
    return fs::current_path(ec);
}

std::vector<std::string> get_utf8_args(int argc, char** argv) {
    std::vector<std::string> out;
#if defined(_WIN32)
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv && wargc > 0) {
        out.reserve(static_cast<size_t>(wargc));
        for (int i = 0; i < wargc; ++i) {
            out.push_back(path_to_utf8_str(fs::path(wargv[i])));
        }
        LocalFree(wargv);
        return out;
    }
#endif
    out.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) out.emplace_back(argv[i] ? argv[i] : "");
    return out;
}

std::string auto_discover_model(const fs::path& app_dir) {
    std::error_code ec;
    const fs::path candidates[] = {
        app_dir / "ink4060-12g-tight.ik4060",
        app_dir / "weights" / "ink4060-12g-tight.ik4060",
        fs::path("ink4060-12g-tight.ik4060"),
        fs::path("weights") / "ink4060-12g-tight.ik4060",
    };
    for (const auto& p : candidates) {
        if (fs::exists(p, ec) && fs::is_regular_file(p, ec)) {
            return path_to_utf8_str(p);
        }
        ec.clear();
    }
    // Fallback: first *.ik4060 in app_dir
    for (const auto& de : fs::directory_iterator(app_dir, ec)) {
        if (de.is_regular_file(ec) && de.path().extension() == ".ik4060") {
            return path_to_utf8_str(de.path());
        }
    }
    return "";
}

void open_browser_url(const std::string& url) {
#if defined(_WIN32)
    ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#else
    (void)url;
#endif
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> args = get_utf8_args(argc, argv);
    const fs::path app_dir = get_app_dir();

    std::string model_path;
    std::string tok_path;
    std::string config_path = path_to_utf8_str(app_dir / "ink4060.config.json");
    std::string ssd_cache_dir = path_to_utf8_str(app_dir / "kv_cache");
    std::string logs_dir = path_to_utf8_str(app_dir / "logs");
    double ssd_cache_gb = 200.0;
    size_t ssd_cache_mib_override = 0;
    bool has_ssd_cache_mib_override = false;
    size_t log_max_mb = 500;

    ServerConfig scfg{};
    bool has_cli_host = false;
    bool has_cli_port = false;
    bool has_cli_api_key = false;
    bool has_cli_max_active = false;
    bool has_cli_resident_slots = false;
    std::string cli_host;
    int cli_port = 18088;
    std::string cli_api_key;
    int cli_max_active = 4;
    scfg.max_active_requests = 4;

    int explicit_max_ctx = 0;        // 0 => AUTO-VRAM (golden default!)
    size_t explicit_kv_mib = 0;      // 0 => AUTO-VRAM
    size_t host_kv_mib = 0;
    size_t max_gpu_weights_mib = 0;
    size_t ram_cache_mib = 0;        // default: auto 25% of total physical system RAM
    bool has_explicit_ram_cache = false;
    size_t headroom_mib = 512;
    int resident_slots = 4;          // 4 dedicated resident slots for 4-way joint speculative batching!
    bool use_k4v4 = true;            // v1.0 golden default: k4v4 AUTO-VRAM (~155K 0-spill on 16GB!)
    bool kv_global_k3v3 = false;     // --kv-quant k4v4-g3: global paged KV k3v3 + E4M3 scales, local k4v4
    int dspark_kv_window = 0;        // --dspark-kv-window N: DSpark layer-1 KV sliding window (0 = full context)
    bool enable_dspark = true;
    bool use_graph = true;
    bool use_l2 = true;
    bool no_open = false;

    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto next_val = [&]() -> std::string {
            return (i + 1 < args.size()) ? args[++i] : std::string();
        };
        if (a == "--model") model_path = next_val();
        else if (a == "--tokenizer") tok_path = next_val();
        else if (a == "--config") config_path = next_val();
        else if (a == "--host") { cli_host = next_val(); has_cli_host = true; }
        else if (a == "--port") { cli_port = std::atoi(next_val().c_str()); has_cli_port = true; }
        else if (a == "--api-key") { cli_api_key = next_val(); has_cli_api_key = true; }
        else if (a == "--model-id") scfg.model_id = next_val();
        else if (a == "--effort") scfg.default_reasoning_effort = next_val();
        else if (a == "--max-total-ctx" || a == "--kv-pool-tokens") explicit_max_ctx = std::atoi(next_val().c_str());
        else if (a == "--kv-mib") explicit_kv_mib = static_cast<size_t>(std::strtoull(next_val().c_str(), nullptr, 10));
        else if (a == "--kv-quant") {
            std::string q = next_val();
            kv_global_k3v3 = (q == "k4v4-g3" || q == "k8v4-g3");
            use_k4v4 = (q == "k4v4" || q == "4" || q == "q4" || q == "k4v4-g3");
        } else if (a == "--dspark-kv-window") {
            dspark_kv_window = std::max(0, std::atoi(next_val().c_str()));
            if (dspark_kv_window > 0) dspark_kv_window = std::max(dspark_kv_window, 2048);
        } else if (a == "--host-kv-mib") host_kv_mib = static_cast<size_t>(std::strtoull(next_val().c_str(), nullptr, 10));
        else if (a == "--max-gpu-weights-mib") max_gpu_weights_mib = static_cast<size_t>(std::strtoull(next_val().c_str(), nullptr, 10));
        else if (a == "--ram-cache-mib") {
            std::string rv = next_val();
            if (rv == "auto") {
                has_explicit_ram_cache = false;
            } else {
                ram_cache_mib = static_cast<size_t>(std::strtoull(rv.c_str(), nullptr, 10));
                has_explicit_ram_cache = true;
            }
        }
        else if (a == "--ssd-cache-dir") ssd_cache_dir = next_val();
        else if (a == "--ssd-cache-gb") ssd_cache_gb = std::clamp(std::strtod(next_val().c_str(), nullptr), 0.0, 1048576.0);
        else if (a == "--ssd-cache-mib") {
            ssd_cache_mib_override = static_cast<size_t>(std::strtoull(next_val().c_str(), nullptr, 10));
            has_ssd_cache_mib_override = true;
        }
        else if (a == "--log-dir") logs_dir = next_val();
        else if (a == "--log-max-mb") log_max_mb = static_cast<size_t>(std::strtoull(next_val().c_str(), nullptr, 10));
        else if (a == "--vram-headroom-mib") headroom_mib = static_cast<size_t>(std::strtoull(next_val().c_str(), nullptr, 10));
        else if (a == "--resident-slots") { resident_slots = std::max(1, std::atoi(next_val().c_str())); has_cli_resident_slots = true; }
        else if (a == "--max-active" || a == "--max-concurrency") { cli_max_active = std::clamp(std::atoi(next_val().c_str()), 0, 256); has_cli_max_active = true; }
        else if (a == "--chunk") scfg.prefill_chunk_tokens = std::max(16, std::atoi(next_val().c_str()));
        else if (a == "--no-dspark") enable_dspark = false;
        else if (a == "--no-graph") use_graph = false;
        else if (a == "--no-l2-pin") use_l2 = false;
        else if (a == "--no-open") no_open = true;
        else if (a == "--help" || a == "-h") {
            std::printf(
                "ink4060 - Personal Local LLM Server (RTX 4060 Ti 16G / RTX 5060 Ti 16G)\n"
                "Usage: %s [--model <model.ik4060>] [--tokenizer <tokenizer.json>] [--port 18088] [--max-active 0] [--no-open]\n"
                "Zero-config defaults: k4v4 AUTO-VRAM (~155K), 25%% RAM cache, 200 GiB SSD cache (<app_dir>\\kv_cache),\n"
                "                      chunk=1024, DSpark ON, Vision ON (0 MiB permanent VRAM), Web UI at http://127.0.0.1:<port>/\n",
                argv[0]);
            return 0;
        }
    }

    if (const char* env_no_open = std::getenv("INK4060_NO_OPEN"); env_no_open && std::string(env_no_open) == "1") {
        no_open = true;
    }

    // Load persisted local settings (<app_dir>/ink4060.config.json) if present
    AppSettings app_cfg{};
    if (load_app_settings_file(config_path, app_cfg, nullptr)) {
        scfg.port = app_cfg.port;
        scfg.allow_lan = app_cfg.allow_lan;
        scfg.host = app_cfg.allow_lan ? "0.0.0.0" : "127.0.0.1";
        scfg.api_key = app_cfg.api_key;
        scfg.max_active_requests = app_cfg.max_active_requests;
    }
    if (has_cli_port && cli_port >= 1024 && cli_port <= 65535) scfg.port = cli_port;
    if (has_cli_host && !cli_host.empty()) {
        scfg.host = cli_host;
        scfg.allow_lan = (cli_host == "0.0.0.0");
    }
    if (has_cli_api_key) scfg.api_key = cli_api_key;
    if (has_cli_max_active) scfg.max_active_requests = cli_max_active;
    if (!has_cli_resident_slots && scfg.max_active_requests > 0 && scfg.max_active_requests < resident_slots) {
        resident_slots = scfg.max_active_requests;
    }
    scfg.config_path = config_path;
    scfg.kv_quant_label = KvLayout::from_config(InklingConfig{}, use_k4v4, kv_global_k3v3).label();

    if (model_path.empty()) {
        model_path = auto_discover_model(app_dir);
    }
    if (model_path.empty()) {
        std::fprintf(stderr,
                     "[ERROR] No .ik4060 model file found in %s.\n"
                     "        Run start.bat to download ink4060-12g-tight.ik4060 automatically, or pass --model <file.ik4060>.\n",
                     path_to_utf8_str(app_dir).c_str());
        return 1;
    }

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);
#if defined(_WIN32)
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#endif

    // Query GPU info
    {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            char gbuf[256];
            std::snprintf(gbuf, sizeof(gbuf), "%s (sm_%d%d)", prop.name, prop.major, prop.minor);
            scfg.gpu_name = gbuf;
            std::printf("[GPU] %s | Total VRAM=%.0f MiB\n", gbuf, prop.totalGlobalMem / (1024.0 * 1024.0));
        }
    }

    std::string err;
    BpeTokenizer tok;
    if (!tok_path.empty()) {
        if (!tok.load_from_file(tok_path, &err)) {
            std::fprintf(stderr, "[ERROR] Tokenizer load failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("[LOAD] Tokenizer loaded from file (%s): vocab=%zu, eos=%d\n",
                    tok_path.c_str(), tok.vocab_size(), tok.eos_token_id());
    } else {
        std::string embedded_tok_json;
        if (Ik4060ModelWeights::extract_embedded_tokenizer_json(model_path, embedded_tok_json, &err)) {
            if (!tok.load_from_json_str(embedded_tok_json, &err)) {
                std::fprintf(stderr, "[ERROR] Embedded tokenizer parse failed: %s\n", err.c_str());
                return 1;
            }
            std::printf("[LOAD] Tokenizer loaded from self-contained .ik4060 (%zu B): vocab=%zu, eos=%d\n",
                        embedded_tok_json.size(), tok.vocab_size(), tok.eos_token_id());
        } else {
            // Legacy .ik4060 fallback: try tokenizer.json alongside the model file before failing
            std::error_code ec;
            const fs::path sibling_tok = utf8_or_acp_to_path(model_path).parent_path() / "tokenizer.json";
            const std::string sibling_tok_str = path_to_utf8_str(sibling_tok);
            if (fs::exists(sibling_tok, ec) && tok.load_from_file(sibling_tok_str, &err)) {
                std::printf("[LOAD] Tokenizer loaded from fallback file (%s): vocab=%zu, eos=%d\n",
                            sibling_tok_str.c_str(), tok.vocab_size(), tok.eos_token_id());
            } else {
                std::fprintf(stderr, "[ERROR] Embedded tokenizer load failed: %s\n", err.c_str());
                return 1;
            }
        }
    }

    auto cuda_be = std::make_shared<CudaMemoryBackend>();
    size_t max_gpu_weight_bytes = max_gpu_weights_mib * 1024ULL * 1024ULL;
    if (max_gpu_weight_bytes == 0) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t min_reserve = (headroom_mib + 512ULL) * 1024ULL * 1024ULL;
            if (free_b > min_reserve) max_gpu_weight_bytes = free_b - min_reserve;
        }
    }
    Ik4060ModelWeights weights;
    auto t0 = std::chrono::steady_clock::now();
    if (!weights.load(model_path, cuda_be, enable_dspark, &err, max_gpu_weight_bytes)) {
        std::fprintf(stderr, "[ERROR] Model load failed: %s\n", err.c_str());
        return 1;
    }
    cuda_be->sync();
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto& mr = weights.memory_report();
    std::printf("[LOAD] Model loaded in %.2fs: GPU=%.1f MiB (Normal=%.1f, L2=%.1f, Drafter=%.1f), "
                "HostEmbed=%.1f MiB, HostMappedWeights=%.1f MiB (%zu tensors), "
                "Vision=%s (%.1f MiB, %zu tensors, 0 MiB permanent VRAM)\n",
                load_s, mr.total_gpu_bytes() / (1024.0 * 1024.0),
                mr.gpu_normal_bytes / (1024.0 * 1024.0),
                mr.gpu_l2_persist_bytes / (1024.0 * 1024.0),
                mr.gpu_drafter_bytes / (1024.0 * 1024.0),
                mr.host_pinned_bytes / (1024.0 * 1024.0),
                mr.host_mapped_weights_bytes / (1024.0 * 1024.0),
                mr.host_mapped_weight_tensors,
                weights.has_vision() ? "READY (lazy on-demand)" : "NONE",
                mr.vision_file_bytes / (1024.0 * 1024.0),
                mr.vision_tensor_count);

    const InklingConfig& cfg = weights.config();
    const bool use_dspark = enable_dspark && cfg.mtp.enabled && (mr.gpu_drafter_bytes > 0);
    scfg.default_use_dspark = use_dspark;

    const GpuMemoryView mem_at_sizing = query_gpu_memory_view();
    const AutoContextBudget budget = compute_auto_context_budget(
        cfg, use_dspark, resident_slots, scfg.prefill_chunk_tokens,
        explicit_max_ctx, explicit_kv_mib, headroom_mib, use_k4v4, host_kv_mib,
        kv_global_k3v3, dspark_kv_window, std::max(4, scfg.max_active_requests) + 1);
    scfg.max_total_context_tokens = budget.max_total_context_tokens;
    {
        constexpr double MiB = 1024.0 * 1024.0;
        VramConfigReport& vr = scfg.vram;
        if (mem_at_sizing.has_physical) {
            vr.physical_free_at_sizing_mib = mem_at_sizing.physical_free_mib;
            vr.physical_total_mib = mem_at_sizing.physical_total_mib;
        }
        vr.budget_free_at_sizing_mib = budget.free_vram_before_pool_bytes / MiB;
        vr.reserved_mib = budget.reserved_headroom_bytes / MiB;
        vr.headroom_flag_mib = headroom_mib;
        vr.headroom_mib = budget.headroom_mib_in_force;
        vr.moe_pf_batch = budget.moe_pf_batch_extra_bytes > 0;
        vr.moe_pf_batch_scratch_mib = budget.moe_pf_batch_extra_bytes / MiB;
        vr.pool_tokens = budget.max_total_context_tokens;
        vr.pool_kv_mib = budget.target_kv_vram_bytes / MiB;
    }

    std::printf("[AUTO-CTX] Mode=%s | KV=%s | Free VRAM after weights=%.1f / %.1f MiB | Reserved=%.1f MiB\n",
                (explicit_max_ctx == 0 && explicit_kv_mib == 0) ? "AUTO-VRAM" : "EXPLICIT-CAPPED",
                kv_global_k3v3 ? (use_k4v4 ? "k4v4-g3 (global 6.5 KiB/tok)" : "k8v4-g3 (global 6.5 KiB/tok)")
                               : (use_k4v4 ? "k4v4 (9.0 KiB/tok)" : "k8v4 (13.0 KiB/tok)"),
                budget.free_vram_before_pool_bytes / (1024.0 * 1024.0),
                budget.total_vram_bytes / (1024.0 * 1024.0),
                budget.reserved_headroom_bytes / (1024.0 * 1024.0));
    std::printf("[AUTO-CTX] Total Dynamic Context Pool = %d tokens (VRAM KV=%.1f MiB, HostMapped KV=%.1f MiB, DSpark KV=%.1f MiB, ResidentSlots=%d, MaxActive=%d)\n",
                budget.max_total_context_tokens,
                budget.target_kv_vram_bytes / (1024.0 * 1024.0),
                budget.host_kv_bytes / (1024.0 * 1024.0),
                budget.dspark_kv_vram_bytes / (1024.0 * 1024.0),
                resident_slots,
                scfg.max_active_requests);

    const AutoRamCacheBudget ram_budget = compute_auto_ram_cache_budget(has_explicit_ram_cache, ram_cache_mib, 0.25);
    std::printf("[AUTO-RAM] Mode=%s | System RAM=%.2f GiB (Avail=%.2f GiB) | Prompt Cache RAM Budget=%.1f MiB (%.2f GiB)%s\n",
                ram_budget.auto_sized ? "AUTO-25%" : "EXPLICIT",
                ram_budget.total_phys_bytes / (1024.0 * 1024.0 * 1024.0),
                ram_budget.avail_phys_bytes / (1024.0 * 1024.0 * 1024.0),
                ram_budget.budget_bytes / (1024.0 * 1024.0),
                ram_budget.budget_bytes / (1024.0 * 1024.0 * 1024.0),
                ram_budget.clamped_by_avail ? " [clamped to preserve OS headroom]" : "");

    KvLayout layout = KvLayout::from_config(cfg, use_k4v4, kv_global_k3v3);
    DynamicKvPool pool(layout, budget.target_kv_vram_bytes, static_cast<size_t>(resident_slots), cuda_be, budget.host_kv_bytes);
    PrefixCache pcache(pool, ram_budget.budget_bytes);

    std::shared_ptr<SsdCacheStore> ssd_store;
    const uint64_t ssd_budget_bytes = has_ssd_cache_mib_override
                                          ? (static_cast<uint64_t>(ssd_cache_mib_override) * 1024ULL * 1024ULL)
                                          : static_cast<uint64_t>(std::llround(ssd_cache_gb * 1024.0 * 1024.0 * 1024.0));
    const bool ssd_requested = !ssd_cache_dir.empty() && ssd_cache_dir != "off" && ssd_cache_dir != "none" && ssd_budget_bytes > 0;
    if (ssd_requested) {
        const SsdNamespaceKey ns_key = compute_ssd_namespace_key(weights.fingerprint().lo, weights.fingerprint().hi, layout);
        auto store = std::make_shared<SsdCacheStore>();
        std::string ssd_err;
        auto ts0 = std::chrono::steady_clock::now();
        if (store->open(ssd_cache_dir, ssd_budget_bytes, ns_key, layout, &ssd_err)) {
            const size_t restored_blks = pcache.attach_ssd_store(store, /*write_through=*/true);
            const double ssd_init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            const SsdStoreStats sst = store->stats();
            ssd_store = std::move(store);
            std::printf("[SSD-CACHE] Ready in %.1f ms | Dir=%s | NS=%s | DriveFree=%.1f / %.1f GiB | Budget=%.2f GiB (Used=%.1f MiB)\n",
                        ssd_init_ms, sst.cache_dir.c_str(), sst.namespace_hex.c_str(),
                        sst.drive_free_bytes / (1024.0 * 1024.0 * 1024.0),
                        sst.drive_total_bytes / (1024.0 * 1024.0 * 1024.0),
                        sst.budget_bytes / (1024.0 * 1024.0 * 1024.0),
                        sst.used_bytes / (1024.0 * 1024.0));
            std::printf("[SSD-CACHE] Restored across restart: %zu prefix blocks (%zu packs), %zu HybridCheckpoints, %zu DSpark checkpoints\n",
                        restored_blks, sst.stored_packs, sst.stored_checkpoints, sst.stored_dspark_checkpoints);
            if (sst.budget_bytes < sst.requested_budget_bytes) {
                std::printf("[SSD-CACHE] WARN: Budget clamped from %.2f GiB to %.2f GiB to preserve drive free-space headroom\n",
                            sst.requested_budget_bytes / (1024.0 * 1024.0 * 1024.0),
                            sst.budget_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        } else {
            std::fprintf(stderr, "[WARN] SSD Prompt Cache disabled: %s\n", ssd_err.c_str());
        }
    } else {
        std::printf("[SSD-CACHE] Disabled (--ssd-cache-dir off or --ssd-cache-gb 0)\n");
    }

    // Personal full request & image log store (<app_dir>/logs/, default 500 MB cap, prefix-deduplicated)
    RequestLogStore log_store;
    if (!logs_dir.empty() && logs_dir != "off" && logs_dir != "none" && log_max_mb > 0) {
        std::string lerr;
        if (log_store.init(logs_dir, static_cast<uint64_t>(log_max_mb) * 1024ULL * 1024ULL, &lerr)) {
            const RequestLogStats ls = log_store.stats();
            std::printf("[LOGS] Ready | Dir=%s | Cap=%zu MB | Existing=%zu reqs (%.2f MB)\n",
                        ls.logs_dir.c_str(), log_max_mb, ls.entry_count, ls.used_bytes / (1024.0 * 1024.0));
        } else {
            std::fprintf(stderr, "[WARN] Request logging disabled: %s\n", lerr.c_str());
        }
    }

    RunnerConfig rcfg{};
    rcfg.max_prefill_chunk = scfg.prefill_chunk_tokens;
    rcfg.max_seq_len = static_cast<int>(pool.stats().max_tokens_capacity());
    rcfg.use_cuda_graph = use_graph;
    rcfg.use_l2_pinning = use_l2;
    rcfg.enable_dspark = use_dspark;
    rcfg.moe_prefill_batch = ModelRunner::moe_prefill_batch_env();

    ModelRunner runner;
    if (!runner.init(weights, pool, cuda_be, rcfg, &err)) {
        std::fprintf(stderr, "[ERROR] ModelRunner init failed: %s\n", err.c_str());
        return 1;
    }
    {
        // One line with what the pool sizing saw and chose (also in /api/status "vram_config"). "Physical free" is
        // the adapter-wide value (NVML, as nvidia-smi). "Budget free" is cudaMemGetInfo: under WDDM it is the OS
        // budget of this process minus its own usage, and the pool is sized from it.
        VramConfigReport& vr = scfg.vram;
        vr.scratch_mib = runner.scratch_vram_bytes() / (1024.0 * 1024.0);
        const GpuMemoryView now = query_gpu_memory_view();
        char phys[96] = "not readable (NVML)";
        if (vr.physical_free_at_sizing_mib >= 0.0) {
            std::snprintf(phys, sizeof(phys), "%.1f / %.1f MiB", vr.physical_free_at_sizing_mib, vr.physical_total_mib);
        }
        std::printf("[VRAM-CFG] Physical free VRAM at sizing (adapter-wide)=%s | Budget free at sizing (cudaMemGetInfo)=%.1f MiB | "
                    "Pool=%d tokens (%.1f MiB) | Scratch=%.2f MiB | MoE pair prefill=%s (+%.2f MiB scratch) | "
                    "Headroom in force=%zu MiB (--vram-headroom-mib %zu) | Reserved=%.1f MiB\n",
                    phys, vr.budget_free_at_sizing_mib, vr.pool_tokens, vr.pool_kv_mib, vr.scratch_mib,
                    rcfg.moe_prefill_batch ? "on" : "off", vr.moe_pf_batch_scratch_mib,
                    vr.headroom_mib, vr.headroom_flag_mib, vr.reserved_mib);
        if (now.has_physical || now.has_process) {
            std::printf("[VRAM-CFG] After pool and scratch: physical free=%.1f MiB | process dedicated=%.1f MiB (budget %.1f) | "
                        "process shared=%.1f MiB (-1 = not readable)\n",
                        now.physical_free_mib, now.process_dedicated_mib, now.process_dedicated_budget_mib,
                        now.process_shared_mib);
        }
    }

    std::unique_ptr<DSparkDrafter> drafter;
    if (use_dspark) {
        drafter = std::make_unique<DSparkDrafter>();
        drafter->set_global_window(dspark_kv_window, std::max(4, scfg.max_active_requests) + 1);
        auto td0 = std::chrono::steady_clock::now();
        if (!drafter->init(weights, cuda_be, budget.max_total_context_tokens,
                           scfg.prefill_chunk_tokens, resident_slots, &err)) {
            std::fprintf(stderr, "[ERROR] DSparkDrafter init failed: %s\n", err.c_str());
            return 1;
        }
        drafter->set_cuda_graph(use_graph);
        if (ssd_store) drafter->attach_ssd_store(ssd_store);
        const double d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        std::printf("[INIT] DSpark Block-%d Drafter ready in %.1f ms (workspace+KV=%.1f MiB, graph=%s)\n",
                    drafter->block_size(), d_ms, drafter->workspace_vram_bytes() / (1024.0 * 1024.0),
                    use_graph ? "ON" : "OFF");
    }

    std::unique_ptr<VisionEncoder> vision;
    if (weights.has_vision() && cfg.vision.enabled) {
        vision = std::make_unique<VisionEncoder>();
        if (vision->init(weights, cuda_be, &err)) {
            std::printf("[INIT] VisionEncoder ready (PE-Lang %dL, %dpx patch, 2x2 merge, 0 MiB permanent VRAM)\n",
                        cfg.vision.num_hidden_layers, cfg.vision.native_patch_size);
        } else {
            std::fprintf(stderr, "[WARN] VisionEncoder init skipped: %s\n", err.c_str());
            vision.reset();
        }
    }

    ContinuousScheduler scheduler(runner, drafter.get(), pool, pcache, tok, cfg, scfg, vision.get());
    scheduler.start();

    HttpServer server(scfg, scheduler, tok, log_store.is_open() ? &log_store : nullptr);
    if (!server.start(&err)) {
        std::fprintf(stderr, "[ERROR] HttpServer start failed: %s\n", err.c_str());
        scheduler.stop();
        return 1;
    }

    const std::string ui_url = "http://127.0.0.1:" + std::to_string(server.port()) + "/";
    std::printf("[READY] ink4060 Personal Server listening on http://%s:%d\n",
                scfg.host.c_str(), server.port());
    std::printf("        Web UI (loopback): %s\n", ui_url.c_str());
    std::printf("        OpenAI API       : http://%s:%d/v1  (/v1/chat/completions, /v1/completions, /v1/models)\n",
                scfg.host.c_str(), server.port());
    std::printf("        Anthropic API    : http://%s:%d     (/v1/messages, /v1/messages/count_tokens)\n",
                scfg.host.c_str(), server.port());
    std::fflush(stdout);
    g_server_ready.store(true);

    if (!no_open) {
        open_browser_url(ui_url);
    }

    while (!g_stop_requested.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    std::printf("\n[SHUTDOWN] Stopping ink4060 server...\n");
    server.stop_accepting();
    scheduler.stop();
    server.stop();
    pcache.flush_ssd();
    if (ssd_store) {
        const SsdStoreStats sst = ssd_store->stats();
        std::printf("[SHUTDOWN] SSD cache flushed: %zu blocks, %zu ckpts, %zu dspark ckpts (%.1f MiB used)\n",
                    sst.stored_blocks, sst.stored_checkpoints, sst.stored_dspark_checkpoints,
                    sst.used_bytes / (1024.0 * 1024.0));
    }
    std::fflush(stdout);
    g_shutdown_done.store(true);
    return 0;
}
