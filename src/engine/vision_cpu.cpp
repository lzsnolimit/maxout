#include "engine/vision_cpu.hpp"
#include "core/path_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <wincodec.h>
#include <objbase.h>
#elif defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#endif

namespace ink4060 {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline uint64_t fnv1a_64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16);
}

// Pure C++20 fallback decoder for uncompressed 24/32-bit BMP & binary P6 PPM (works on macOS + Linux + Windows)
bool decode_bmp_or_ppm_fallback(const uint8_t* data, size_t len, RgbImage& out) {
    // Binary PPM (P6)
    if (len >= 9 && data[0] == 'P' && data[1] == '6' && (data[2] == ' ' || data[2] == '\n' || data[2] == '\r' || data[2] == '\t')) {
        size_t pos = 2;
        auto skip_ws_comments = [&]() {
            while (pos < len) {
                if (data[pos] == '#') {
                    while (pos < len && data[pos] != '\n') ++pos;
                } else if (data[pos] == ' ' || data[pos] == '\n' || data[pos] == '\r' || data[pos] == '\t') {
                    ++pos;
                } else {
                    break;
                }
            }
        };
        auto read_int = [&](int& val) -> bool {
            skip_ws_comments();
            if (pos >= len || data[pos] < '0' || data[pos] > '9') return false;
            val = 0;
            while (pos < len && data[pos] >= '0' && data[pos] <= '9') {
                val = val * 10 + (data[pos++] - '0');
                if (val > 16384) return false;
            }
            return true;
        };
        int w = 0, h = 0, maxv = 0;
        if (!read_int(w) || !read_int(h) || !read_int(maxv) || w <= 0 || h <= 0 || maxv != 255) return false;
        if (pos >= len) return false;
        ++pos;  // single whitespace byte after maxval
        const size_t need = static_cast<size_t>(w) * static_cast<size_t>(h) * 3ULL;
        if (pos + need > len) return false;
        out.width = w;
        out.height = h;
        out.rgb.assign(data + pos, data + pos + need);
        return true;
    }

    // Uncompressed 24-bit or 32-bit Windows BMP
    if (len >= 54 && data[0] == 'B' && data[1] == 'M') {
        auto u16 = [&](size_t o) -> uint16_t { return static_cast<uint16_t>(data[o] | (data[o + 1] << 8)); };
        auto u32 = [&](size_t o) -> uint32_t {
            return static_cast<uint32_t>(data[o]) | (static_cast<uint32_t>(data[o + 1]) << 8) |
                   (static_cast<uint32_t>(data[o + 2]) << 16) | (static_cast<uint32_t>(data[o + 3]) << 24);
        };
        auto i32 = [&](size_t o) -> int32_t { return static_cast<int32_t>(u32(o)); };
        const uint32_t pix_off = u32(10);
        const int32_t w = i32(18);
        const int32_t h_signed = i32(22);
        const uint16_t bpp = u16(28);
        const uint32_t comp = u32(30);
        if (w <= 0 || h_signed == 0 || w > 16384 || std::abs(h_signed) > 16384) return false;
        if (comp != 0 || (bpp != 24 && bpp != 32)) return false;
        const int h = std::abs(h_signed);
        const bool top_down = (h_signed < 0);
        const size_t bytes_pp = bpp / 8;
        const size_t row_stride = ((static_cast<size_t>(w) * bytes_pp) + 3ULL) & ~3ULL;
        if (static_cast<size_t>(pix_off) + row_stride * static_cast<size_t>(h) > len) return false;
        out.width = w;
        out.height = h;
        out.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3ULL);
        for (int y = 0; y < h; ++y) {
            const int src_y = top_down ? y : (h - 1 - y);
            const uint8_t* src = data + pix_off + static_cast<size_t>(src_y) * row_stride;
            uint8_t* dst = out.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 3ULL;
            for (int x = 0; x < w; ++x) {
                // BMP stores BGR(A)
                dst[3 * x + 0] = src[bytes_pp * x + 2];
                dst[3 * x + 1] = src[bytes_pp * x + 1];
                dst[3 * x + 2] = src[bytes_pp * x + 0];
            }
        }
        return true;
    }
    return false;
}

#if defined(_WIN32)
bool decode_with_wic(const uint8_t* data, size_t len, RgbImage& out, std::string* err) {
    HRESULT hr_init = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool did_init = SUCCEEDED(hr_init);

    IWICImagingFactory* factory = nullptr;
    IWICStream* stream = nullptr;
    IWICBitmapDecoder* decoder = nullptr;
    IWICBitmapFrameDecode* frame = nullptr;
    IWICFormatConverter* conv = nullptr;

    auto cleanup = [&]() {
        if (conv) conv->Release();
        if (frame) frame->Release();
        if (decoder) decoder->Release();
        if (stream) stream->Release();
        if (factory) factory->Release();
        if (did_init) CoUninitialize();
    };

    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_PPV_ARGS(&factory));
    if (FAILED(hr) || !factory) {
        cleanup();
        if (err) *err = "WIC CoCreateInstance failed";
        return false;
    }
    hr = factory->CreateStream(&stream);
    if (FAILED(hr) || !stream) {
        cleanup();
        if (err) *err = "WIC CreateStream failed";
        return false;
    }
    hr = stream->InitializeFromMemory(const_cast<BYTE*>(reinterpret_cast<const BYTE*>(data)),
                                      static_cast<DWORD>(len));
    if (FAILED(hr)) {
        cleanup();
        if (err) *err = "WIC InitializeFromMemory failed";
        return false;
    }
    hr = factory->CreateDecoderFromStream(stream, nullptr, WICDecodeMetadataCacheOnDemand, &decoder);
    if (FAILED(hr) || !decoder) {
        cleanup();
        if (err) *err = "WIC CreateDecoderFromStream failed (unsupported or corrupt image)";
        return false;
    }
    hr = decoder->GetFrame(0, &frame);
    if (FAILED(hr) || !frame) {
        cleanup();
        if (err) *err = "WIC GetFrame(0) failed";
        return false;
    }
    UINT w = 0, h = 0;
    hr = frame->GetSize(&w, &h);
    if (FAILED(hr) || w == 0 || h == 0 || w > 16384 || h > 16384) {
        cleanup();
        if (err) *err = "WIC invalid image dimensions";
        return false;
    }
    hr = factory->CreateFormatConverter(&conv);
    if (FAILED(hr) || !conv) {
        cleanup();
        if (err) *err = "WIC CreateFormatConverter failed";
        return false;
    }
    hr = conv->Initialize(frame, GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone,
                          nullptr, 0.0, WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) {
        cleanup();
        if (err) *err = "WIC FormatConverter Initialize(24bppRGB) failed";
        return false;
    }

    const UINT stride = w * 3u;
    out.width = static_cast<int>(w);
    out.height = static_cast<int>(h);
    out.rgb.resize(static_cast<size_t>(stride) * static_cast<size_t>(h));
    hr = conv->CopyPixels(nullptr, stride, static_cast<UINT>(out.rgb.size()), out.rgb.data());
    cleanup();
    if (FAILED(hr)) {
        out = RgbImage{};
        if (err) *err = "WIC CopyPixels failed";
        return false;
    }
    return true;
}
#endif

// Separable FP32 Lanczos3 resize matching Inkling2ImageProcessor
inline float lanczos3_weight(float x) {
    x = std::fabs(x);
    if (x < 1e-6f) return 1.0f;
    if (x >= 3.0f) return 0.0f;
    const float px = static_cast<float>(kPi) * x;
    const float px3 = px / 3.0f;
    return (std::sin(px) / px) * (std::sin(px3) / px3);
}

void resize_rgb_lanczos3(const uint8_t* src, int sw, int sh,
                         std::vector<float>& dst_rgb, int dw, int dh) {
    // 1. Horizontal pass: [sh, dw, 3]
    std::vector<float> tmp(static_cast<size_t>(sh) * static_cast<size_t>(dw) * 3ULL, 0.0f);
    const float x_ratio = static_cast<float>(sw) / static_cast<float>(dw);
    const float x_scale = std::max(1.0f, x_ratio);
    const float x_radius = 3.0f * x_scale;

    for (int dx = 0; dx < dw; ++dx) {
        const float cx = (static_cast<float>(dx) + 0.5f) * x_ratio - 0.5f;
        const int x0 = std::max(0, static_cast<int>(std::floor(cx - x_radius)));
        const int x1 = std::min(sw - 1, static_cast<int>(std::ceil(cx + x_radius)));
        std::vector<float> wts(static_cast<size_t>(x1 - x0 + 1));
        float wsum = 0.0f;
        for (int sx = x0; sx <= x1; ++sx) {
            const float w = lanczos3_weight((static_cast<float>(sx) - cx) / x_scale);
            wts[static_cast<size_t>(sx - x0)] = w;
            wsum += w;
        }
        const float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 1.0f;
        for (float& w : wts) w *= inv_w;

        for (int sy = 0; sy < sh; ++sy) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            const uint8_t* srow = src + static_cast<size_t>(sy) * sw * 3ULL;
            for (int sx = x0; sx <= x1; ++sx) {
                const float w = wts[static_cast<size_t>(sx - x0)];
                r += w * static_cast<float>(srow[3 * sx + 0]);
                g += w * static_cast<float>(srow[3 * sx + 1]);
                b += w * static_cast<float>(srow[3 * sx + 2]);
            }
            float* dptr = tmp.data() + (static_cast<size_t>(sy) * dw + dx) * 3ULL;
            dptr[0] = r;
            dptr[1] = g;
            dptr[2] = b;
        }
    }

    // 2. Vertical pass: [dh, dw, 3]
    dst_rgb.assign(static_cast<size_t>(dh) * static_cast<size_t>(dw) * 3ULL, 0.0f);
    const float y_ratio = static_cast<float>(sh) / static_cast<float>(dh);
    const float y_scale = std::max(1.0f, y_ratio);
    const float y_radius = 3.0f * y_scale;

    for (int dy = 0; dy < dh; ++dy) {
        const float cy = (static_cast<float>(dy) + 0.5f) * y_ratio - 0.5f;
        const int y0 = std::max(0, static_cast<int>(std::floor(cy - y_radius)));
        const int y1 = std::min(sh - 1, static_cast<int>(std::ceil(cy + y_radius)));
        std::vector<float> wts(static_cast<size_t>(y1 - y0 + 1));
        float wsum = 0.0f;
        for (int sy = y0; sy <= y1; ++sy) {
            const float w = lanczos3_weight((static_cast<float>(sy) - cy) / y_scale);
            wts[static_cast<size_t>(sy - y0)] = w;
            wsum += w;
        }
        const float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 1.0f;
        for (float& w : wts) w *= inv_w;

        float* drow = dst_rgb.data() + static_cast<size_t>(dy) * dw * 3ULL;
        for (int sy = y0; sy <= y1; ++sy) {
            const float w = wts[static_cast<size_t>(sy - y0)];
            const float* srow = tmp.data() + static_cast<size_t>(sy) * dw * 3ULL;
            for (int dx = 0; dx < dw * 3; ++dx) {
                drow[dx] += w * srow[dx];
            }
        }
        for (int dx = 0; dx < dw * 3; ++dx) {
            drow[dx] = std::clamp(drow[dx], 0.0f, 255.0f);
        }
    }
}

}  // namespace

bool vision_decode_base64(const std::string& b64, std::vector<uint8_t>& out, std::string* err) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((b64.size() * 3) / 4);
    uint32_t buf = 0;
    int bits = 0;
    for (unsigned char c : b64) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') break;
        const int8_t v = kDec[c];
        if (v < 0) {
            if (err) *err = "Invalid base64 character in image data URI";
            return false;
        }
        buf = (buf << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((buf >> bits) & 0xFFu));
        }
    }
    if (out.empty()) {
        if (err) *err = "Empty base64 image payload";
        return false;
    }
    return true;
}

bool vision_decode_image_bytes(const uint8_t* data, size_t len, RgbImage& out, std::string* err) {
    out = RgbImage{};
    if (!data || len == 0) {
        if (err) *err = "Empty image buffer";
        return false;
    }
    bool ok = false;
#if defined(_WIN32)
    ok = decode_with_wic(data, len, out, err);
    if (!ok) {
        ok = decode_bmp_or_ppm_fallback(data, len, out);
        if (ok && err) err->clear();
    }
#elif defined(__APPLE__)
    {
        CFDataRef cf_data = CFDataCreateWithBytesNoCopy(
            kCFAllocatorDefault, data, static_cast<CFIndex>(len), kCFAllocatorNull);
        if (cf_data) {
            CGImageSourceRef src = CGImageSourceCreateWithData(cf_data, nullptr);
            if (src) {
                CGImageRef cg_img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
                if (cg_img) {
                    const size_t w = CGImageGetWidth(cg_img);
                    const size_t h = CGImageGetHeight(cg_img);
                    if (w > 0 && h > 0 && w <= 16384 && h <= 16384) {
                        std::vector<uint8_t> rgba(w * h * 4ULL, 0);
                        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
                        if (cs) {
                            CGContextRef ctx = CGBitmapContextCreate(
                                rgba.data(), w, h, 8, w * 4ULL, cs,
                                static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) |
                                static_cast<uint32_t>(kCGBitmapByteOrder32Big));
                            if (ctx) {
                                // Composite onto white background before drawing (matches WIC 24bppRGB flattening).
                                CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
                                CGContextFillRect(ctx, CGRectMake(0.0, 0.0, static_cast<CGFloat>(w), static_cast<CGFloat>(h)));
                                CGContextDrawImage(ctx, CGRectMake(0.0, 0.0, static_cast<CGFloat>(w), static_cast<CGFloat>(h)), cg_img);
                                out.width = static_cast<int>(w);
                                out.height = static_cast<int>(h);
                                out.rgb.resize(w * h * 3ULL);
                                for (size_t i = 0; i < w * h; ++i) {
                                    out.rgb[3 * i + 0] = rgba[4 * i + 0];
                                    out.rgb[3 * i + 1] = rgba[4 * i + 1];
                                    out.rgb[3 * i + 2] = rgba[4 * i + 2];
                                }
                                ok = true;
                                CGContextRelease(ctx);
                            }
                            CGColorSpaceRelease(cs);
                        }
                    }
                    CGImageRelease(cg_img);
                }
                CFRelease(src);
            }
            CFRelease(cf_data);
        }
        if (!ok) {
            ok = decode_bmp_or_ppm_fallback(data, len, out);
            if (!ok && err) {
                *err = "ImageIO failed to decode image buffer (unsupported or corrupt image)";
            }
        }
    }
#else
    ok = decode_bmp_or_ppm_fallback(data, len, out);
    if (!ok && err) {
        *err = "Unsupported image format on non-Windows build (use BMP/PPM or Windows WIC PNG/JPEG)";
    }
#endif
    if (!ok) return false;
    uint64_t h = fnv1a_64(&out.width, sizeof(out.width));
    h = fnv1a_64(&out.height, sizeof(out.height), h);
    out.content_hash = fnv1a_64(out.rgb.data(), out.rgb.size(), h);
    return true;
}

bool vision_decode_image_file(const std::string& path, RgbImage& out, std::string* err) {
    std::ifstream f(utf8_or_acp_to_path(path), std::ios::binary | std::ios::ate);
    if (!f) {
        if (err) *err = "Cannot open image file: " + path;
        return false;
    }
    const std::streamsize sz = f.tellg();
    if (sz <= 0 || sz > 64LL * 1024 * 1024) {
        if (err) *err = "Invalid image file size: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) {
        if (err) *err = "Failed reading image file: " + path;
        return false;
    }
    return vision_decode_image_bytes(raw.data(), raw.size(), out, err);
}

bool vision_decode_image_url_or_path(const std::string& url_or_path,
                                     RgbImage& out,
                                     std::string* err,
                                     bool allow_local_files) {
    auto ascii_lower = [](std::string s) {
        for (char& c : s) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        return s;
    };
    const std::string head5 = ascii_lower(url_or_path.substr(0, std::min<size_t>(5, url_or_path.size())));
    if (head5 == "data:") {
        const size_t comma = url_or_path.find(',');
        if (comma == std::string::npos) {
            if (err) *err = "Malformed data: URI (missing comma)";
            return false;
        }
        const std::string hdr = ascii_lower(url_or_path.substr(0, comma));
        if (hdr.rfind("data:audio/", 0) == 0) {
            if (err) *err = "Inkling 2 does not accept audio input";
            return false;
        }
        if (hdr.find(";base64") == std::string::npos) {
            if (err) *err = "Only base64 data:image/...;base64,... URIs are supported";
            return false;
        }
        std::vector<uint8_t> raw;
        if (!vision_decode_base64(url_or_path.substr(comma + 1), raw, err)) return false;
        return vision_decode_image_bytes(raw.data(), raw.size(), out, err);
    }
    const std::string head8 = ascii_lower(url_or_path.substr(0, std::min<size_t>(8, url_or_path.size())));
    if (head8.rfind("http://", 0) == 0 || head8.rfind("https://", 0) == 0) {
        if (err) *err = "Remote http(s) image_url fetch is disabled; pass a data:image/...;base64,... URI";
        return false;
    }
    if (!allow_local_files) {
        if (err) *err = "HTTP image_url requires a data:image/...;base64,... URI (local file paths are disabled over HTTP)";
        return false;
    }
    if (head8.rfind("file://", 0) == 0) {
        std::string p = url_or_path.substr(7);
#if defined(_WIN32)
        if (p.size() >= 3 && p[0] == '/' && p[2] == ':') p.erase(0, 1);
#endif
        return vision_decode_image_file(p, out, err);
    }
    return vision_decode_image_file(url_or_path, out, err);
}

int vision_max_tokens_for_scratch(size_t borrow_scratch_bytes, int max_cap) {
    const int cap = (max_cap > 0) ? max_cap : 1024;
    if (borrow_scratch_bytes == 0) return cap;
    // Weight staging needs 34 MiB + ~1 MiB fixed CLS/alignment margin; activations need ~48.1 KiB per merged token
    // (use conservative 50 KiB divisor so total_needed is guaranteed <= borrow_scratch_bytes with 0 extra VRAM).
    constexpr size_t kFixedStageBytes = 35ULL * 1024ULL * 1024ULL;
    constexpr size_t kBytesPerMergedToken = 50ULL * 1024ULL;
    if (borrow_scratch_bytes <= kFixedStageBytes + 16ULL * kBytesPerMergedToken) {
        return std::min(cap, 16);
    }
    const size_t act_budget = borrow_scratch_bytes - kFixedStageBytes;
    const int max_by_scratch = static_cast<int>(act_budget / kBytesPerMergedToken);
    return std::max(16, std::min(cap, max_by_scratch));
}

void vision_compute_image_grid(int width, int height,
                               const VisionConfig& vc,
                               int max_image_tokens,
                               int& out_gh_merged,
                               int& out_gw_merged,
                               int* out_resized_w,
                               int* out_resized_h) {
    const int PM = vc.merged_patch_pixels();  // 40
    int w = std::max(1, width);
    int h = std::max(1, height);
    const int cur_gh = (h + PM - 1) / PM;
    const int cur_gw = (w + PM - 1) / PM;
    if (max_image_tokens > 0 && cur_gh * cur_gw > max_image_tokens) {
        double scale = std::sqrt(static_cast<double>(max_image_tokens) / static_cast<double>(cur_gh * cur_gw));
        int nw = std::max(1, static_cast<int>(std::floor(w * scale)));
        int nh = std::max(1, static_cast<int>(std::floor(h * scale)));
        while (((nh + PM - 1) / PM) * ((nw + PM - 1) / PM) > max_image_tokens && (nw > 1 || nh > 1)) {
            scale *= 0.96;
            nw = std::max(1, static_cast<int>(std::floor(w * scale)));
            nh = std::max(1, static_cast<int>(std::floor(h * scale)));
        }
        w = nw;
        h = nh;
    }
    out_gh_merged = (h + PM - 1) / PM;
    out_gw_merged = (w + PM - 1) / PM;
    if (out_resized_w) *out_resized_w = w;
    if (out_resized_h) *out_resized_h = h;
}

void vision_preprocess_image(const RgbImage& img,
                             const VisionConfig& vc,
                             int max_image_tokens,
                             std::vector<uint16_t>& out_patches_bf16,
                             std::vector<int32_t>& out_meta_rc,
                             int& out_gh_merged,
                             int& out_gw_merged) {
    const int P = vc.native_patch_size;    // 20
    const int M = vc.adapter_merge_size;   // 2

    int w = std::max(1, img.width);
    int h = std::max(1, img.height);
    int target_w = w, target_h = h;
    vision_compute_image_grid(w, h, vc, max_image_tokens, out_gh_merged, out_gw_merged, &target_w, &target_h);

    std::vector<float> scaled_rgb;
    if (target_w != w || target_h != h) {
        resize_rgb_lanczos3(img.rgb.data(), w, h, scaled_rgb, target_w, target_h);
        w = target_w;
        h = target_h;
    } else {
        scaled_rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3ULL);
        for (size_t i = 0; i < scaled_rgb.size(); ++i) {
            scaled_rgb[i] = static_cast<float>(img.rgb[i]);
        }
    }
    const int gh = out_gh_merged * M;
    const int gw = out_gw_merged * M;
    const int n_patches = gh * gw;
    const int patch_dim = P * P * 3;  // 1200 (HWC [20, 20, 3])

    out_patches_bf16.resize(static_cast<size_t>(n_patches) * static_cast<size_t>(patch_dim));
    out_meta_rc.resize(static_cast<size_t>(1 + n_patches) * 2ULL);
    // Token 0 is CLS (row = -1, col = -1)
    out_meta_rc[0] = -1;
    out_meta_rc[1] = -1;

    // Emit native 20x20 patches in block-major (my, mx, dy, dx) order so 2x2 merge is a zero-copy reshape!
    const uint16_t pad_bf16 = f32_to_bf16_host(-1.0f);
    constexpr float kScale = 2.0f / 255.0f;

    int p_idx = 0;
    for (int my = 0; my < out_gh_merged; ++my) {
        for (int mx = 0; mx < out_gw_merged; ++mx) {
            for (int dy = 0; dy < M; ++dy) {
                for (int dx = 0; dx < M; ++dx) {
                    const int row = my * M + dy;
                    const int col = mx * M + dx;
                    const int t = 1 + p_idx;
                    out_meta_rc[2 * t] = row;
                    out_meta_rc[2 * t + 1] = col;

                    uint16_t* dst = out_patches_bf16.data() + static_cast<size_t>(p_idx) * patch_dim;
                    const int py0 = row * P;
                    const int px0 = col * P;
                    for (int iy = 0; iy < P; ++iy) {
                        const int sy = py0 + iy;
                        for (int ix = 0; ix < P; ++ix) {
                            const int sx = px0 + ix;
                            uint16_t* pd = dst + (iy * P + ix) * 3;
                            if (sy < h && sx < w) {
                                const float* sp = scaled_rgb.data() + (static_cast<size_t>(sy) * w + sx) * 3ULL;
                                pd[0] = f32_to_bf16_host(sp[0] * kScale - 1.0f);
                                pd[1] = f32_to_bf16_host(sp[1] * kScale - 1.0f);
                                pd[2] = f32_to_bf16_host(sp[2] * kScale - 1.0f);
                            } else {
                                pd[0] = pad_bf16;
                                pd[1] = pad_bf16;
                                pd[2] = pad_bf16;
                            }
                        }
                    }
                    ++p_idx;
                }
            }
        }
    }
}

}  // namespace ink4060
