#pragma once

#include <cstdio>
#include <filesystem>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace pinpoint {

// Convert a UTF-8 string (with graceful CP_ACP fallback on Windows) into std::filesystem::path.
// Prevents non-ASCII Chinese/Unicode path failures on Windows non-UTF-8 system locales.
inline std::filesystem::path utf8_or_acp_to_path(const std::string& s) {
#if defined(_WIN32)
    if (s.empty()) return std::filesystem::path();
    const int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                         s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (wlen > 0) {
        std::wstring ws(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                            s.data(), static_cast<int>(s.size()), ws.data(), wlen);
        return std::filesystem::path(std::move(ws));
    }
    return std::filesystem::path(s);
#else
    return std::filesystem::path(s);
#endif
}

// Convert std::filesystem::path into a lossless UTF-8 std::string on all platforms.
inline std::string path_to_utf8_str(const std::filesystem::path& p) {
#if defined(_WIN32)
    const std::wstring ws = p.wstring();
    if (ws.empty()) return "";
    const int ulen = WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()),
                                         nullptr, 0, nullptr, nullptr);
    if (ulen > 0) {
        std::string out(static_cast<size_t>(ulen), '\0');
        WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()),
                            out.data(), ulen, nullptr, nullptr);
        return out;
    }
    return p.string();
#else
    return p.string();
#endif
}

// Open a FILE* safely for UTF-8 (or Windows ACP) paths on all platforms.
inline FILE* fopen_utf8(const std::string& path, const char* mode) {
#if defined(_WIN32)
    const std::filesystem::path p = utf8_or_acp_to_path(path);
    wchar_t wmode[8] = {};
    for (size_t i = 0; i < 7 && mode[i] != '\0'; ++i) {
        wmode[i] = static_cast<wchar_t>(mode[i]);
    }
    return _wfopen(p.c_str(), wmode);
#else
    return std::fopen(path.c_str(), mode);
#endif
}

}  // namespace pinpoint
