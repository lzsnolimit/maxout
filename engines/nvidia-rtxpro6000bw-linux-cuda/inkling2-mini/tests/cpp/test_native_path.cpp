// Host test of src/engine/native_path.hpp (node X1): the activation quantisation of the native path, the tile
// plan, the variant rule, the floor arithmetic and the host model of the FP4 instruction.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "engine/native_path.hpp"
#include "mini_test.hpp"

using namespace mxn;

namespace {

uint64_t g_seed = 0x853C49E6748FEA9Bull;
uint32_t rnd32() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(g_seed >> 32);
}
float rndf(float gain) { return (static_cast<float>(rnd32() >> 8) / 8388608.0f - 1.0f) * gain; }

const float kE2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

void test_e2m1() {
    for (uint32_t c = 0; c < 8; ++c) {
        CHECK(e2m1_code(kE2m1[c]) == c);
        CHECK(e2m1_code(-kE2m1[c]) == (c | 8u));
    }
    // Ties go to the even code; values above 6 stay at 6.
    CHECK(e2m1_code(0.25f) == 0u);
    CHECK(e2m1_code(0.75f) == 2u);
    CHECK(e2m1_code(1.25f) == 2u);
    CHECK(e2m1_code(1.75f) == 4u);
    CHECK(e2m1_code(2.5f) == 4u);
    CHECK(e2m1_code(3.5f) == 6u);
    CHECK(e2m1_code(5.0f) == 6u);
    CHECK(e2m1_code(5.01f) == 7u);
    CHECK(e2m1_code(1.0e30f) == 7u);
    CHECK(e2m1_code(-1.0e30f) == 15u);
    CHECK(e2m1_code(-0.0f) == 8u);
    for (int i = 0; i < 20000; ++i) {
        const float x = rndf(7.0f);
        const float v = mx::e2m1_to_f32(e2m1_code(x));
        float best = 1e30f;
        for (float t : kE2m1) best = std::min(best, std::fabs(std::fabs(x) - t));
        CHECK(std::fabs(std::fabs(x) - std::fabs(v)) <= best);
        CHECK(x == 0.0f || (v <= 0.0f) == (x < 0.0f) || v == 0.0f);
    }
}

void test_e4m3() {
    for (uint32_t c = 0; c < 0x7f; ++c) {
        CHECK(f32_to_e4m3(mx::e4m3_to_f32(c)) == c);
        if (c > 0) CHECK(f32_to_e4m3(-mx::e4m3_to_f32(c)) == (c | 0x80u));
    }
    for (uint32_t c = 0; c + 1 < 0x7f; ++c) {
        const float lo = mx::e4m3_to_f32(c), hi = mx::e4m3_to_f32(c + 1), mid = 0.5f * (lo + hi);
        CHECK(f32_to_e4m3(mid) == ((c & 1u) ? c + 1 : c));   // tie: the even code
        CHECK(f32_to_e4m3(lo + 0.26f * (hi - lo)) == c);
        CHECK(f32_to_e4m3(lo + 0.74f * (hi - lo)) == c + 1);
    }
    CHECK(f32_to_e4m3(448.0f) == 0x7eu);
    CHECK(f32_to_e4m3(1.0e9f) == 0x7eu);
    CHECK(f32_to_e4m3(-1.0e9f) == 0xfeu);
    CHECK(f32_to_e4m3(0.0f) == 0u);
    CHECK(f32_to_e4m3(1.0e-30f) == 0u);
    CHECK(f32_to_e4m3(mx::bits_to_f32(0x7fc00000u)) == 0x7fu);
    CHECK(f32_to_e4m3(1.0f) == 0x38u);
    CHECK(f32_to_e4m3(2.0f) == 0x40u);
    for (int i = 0; i < 20000; ++i) {
        const float x = std::fabs(rndf(500.0f)) * (i % 3 == 0 ? 1.0e-3f : 1.0f);
        const float v = mx::e4m3_to_f32(f32_to_e4m3(x));
        float best = 1e30f;
        for (uint32_t c = 0; c < 0x7f; ++c) best = std::min(best, std::fabs(x - mx::e4m3_to_f32(c)));
        CHECK(std::fabs(x - v) <= best);
    }
}

// A second form of the block rule, written from the description in docs/NATIVE_PATH.md.
uint32_t ref_block(const float* x, float amax, uint8_t* bytes) {
    float enc = 1536.0f / amax;
    if (!(enc < kFp32Max)) enc = kFp32Max;
    const float dec = 1.0f / enc, outer = amax * (1.0f / 1536.0f);
    float bmax = 0.0f;
    for (int j = 0; j < 16; ++j) bmax = std::max(bmax, std::fabs(x[j]));
    uint32_t code[2];
    float err[2];
    uint8_t cand[2][8];
    const float div[2] = {1.0f / 6.0f, 0.25f};
    for (int c = 0; c < 2; ++c) {
        float s = bmax * (enc * div[c]);
        if (s > 448.0f) s = 448.0f;
        code[c] = f32_to_e4m3(s);
        const float sq = mx::e4m3_to_f32(code[c]);
        float inv = 1.0f / (sq * dec);
        if (!(inv < kFp32Max)) inv = kFp32Max;
        float e[16];
        for (int j = 0; j < 8; ++j) cand[c][j] = 0;
        for (int j = 0; j < 16; ++j) {
            const uint32_t q = e2m1_code(x[j] * inv);
            cand[c][j / 2] = static_cast<uint8_t>(cand[c][j / 2] | (q << (4 * (j % 2))));
            e[j] = std::fabs((mx::e2m1_to_f32(q) * sq) * outer - x[j]);
        }
        const float p0 = e[0] + e[1], p1 = e[2] + e[3], p2 = e[4] + e[5], p3 = e[6] + e[7];
        const float p4 = e[8] + e[9], p5 = e[10] + e[11], p6 = e[12] + e[13], p7 = e[14] + e[15];
        err[c] = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
    }
    const int pick = err[1] < err[0] ? 1 : 0;
    for (int j = 0; j < 8; ++j) bytes[j] = cand[pick][j];
    return code[pick];
}

void test_nv_quant() {
    const NvRow z = nv_row(0.0f);
    CHECK(z.encoder == kFp32Max && z.outer == 0.0f);
    const NvRow r1 = nv_row(1536.0f);
    CHECK(r1.encoder == 1.0f && r1.decoder == 1.0f && r1.outer == 1536.0f * kNvInvEncoder);
    {
        float x[16] = {};
        uint8_t b[8];
        CHECK(nv_quant_block(x, z, b) == 0u);
        for (int j = 0; j < 8; ++j) CHECK(b[j] == 0);
    }
    int fours = 0, sixes = 0;
    double err2 = 0, ref2 = 0;
    for (int it = 0; it < 4000; ++it) {
        float x[16], amax = 0.0f;
        const float gain = it % 5 == 0 ? 0.01f : (it % 7 == 0 ? 30.0f : 1.0f);
        for (int j = 0; j < 16; ++j) {
            x[j] = mx::bf16_to_f32(mx::f32_to_bf16(rndf(gain) * (rnd32() % 4 == 0 ? 0.1f : 1.0f)));
            amax = std::max(amax, std::fabs(x[j]));
        }
        if (it % 3 == 0) amax *= 1.0f + static_cast<float>(rnd32() % 100);   // the row has larger values in other blocks
        const NvRow r = nv_row(amax);
        uint8_t b[8], rb[8];
        const uint32_t code = nv_quant_block(x, r, b);
        const uint32_t rcode = ref_block(x, amax, rb);
        CHECK(code == rcode);
        for (int j = 0; j < 8; ++j) CHECK(b[j] == rb[j]);
        const float s = mx::e4m3_to_f32(code);
        float bmax = 0.0f;
        for (int j = 0; j < 16; ++j) bmax = std::max(bmax, std::fabs(x[j]));
        const float as_six = mx::e4m3_to_f32(f32_to_e4m3(std::min(bmax * (r.encoder * (1.0f / 6.0f)), 448.0f)));
        (s == as_six ? sixes : fours)++;
        for (int j = 0; j < 16; ++j) {
            const float v = nv_block_value(b, code, j) * r.outer;
            err2 += static_cast<double>(v - x[j]) * (v - x[j]);
            ref2 += static_cast<double>(x[j]) * x[j];
        }
    }
    CHECK(fours > 100 && sixes > 100);
    CHECK(std::sqrt(err2 / ref2) < 0.2);   // 4-bit values: about 10 % relative error of a block
}

void test_mx_quant() {
    for (int it = 0; it < 2000; ++it) {
        float x[32], y[32], amax = 0.0f;
        const float gain = it % 4 == 0 ? 1.0e-3f : (it % 5 == 0 ? 2000.0f : 1.0f);
        for (int j = 0; j < 32; ++j) {
            x[j] = mx::bf16_to_f32(mx::f32_to_bf16(rndf(gain)));
            amax = std::max(amax, std::fabs(x[j]));
        }
        const uint32_t e = mx_quant_block(x, y);
        CHECK(e > 0 && e < 255);
        const float scale = mx::bits_to_f32(e << 23);
        CHECK(scale * 448.0f >= amax);          // the block maximum is in the range
        CHECK(scale * 224.0f < amax);           // and the scale is the least such power of two
        for (int j = 0; j < 32; ++j) {
            CHECK(std::fabs(y[j] - x[j]) <= std::fabs(x[j]) / 16.0f + scale / 512.0f + 1e-30f);
            CHECK(mx::bf16_to_f32(mx::f32_to_bf16(y[j])) == y[j]);
        }
    }
    float x[32] = {}, y[32];
    CHECK(mx_quant_block(x, y) == 0u);
    for (int j = 0; j < 32; ++j) CHECK(y[j] == 0.0f);
    x[3] = mx::bits_to_f32(0x7fc00000u);
    CHECK(mx_quant_block(x, y) == 255u);
    CHECK(y[3] != y[3]);
    for (int j = 0; j < 32; ++j) x[j] = mx::bits_to_f32(0x7f800000u);   // infinity: the largest scale, the largest value
    CHECK(mx_quant_block(x, y) == 254u);
    CHECK(y[0] == 448.0f * mx::bits_to_f32(254u << 23));
}

void test_tiles_and_rule() {
    std::vector<int32_t> offs = {0, 0, 5, 5, 70, 86};
    const float scale[5] = {1, 2, 3, 4, 5};
    std::vector<mx::GemmTile> t;
    CHECK(make_native_tiles(offs, scale, 16, t) == 3);
    CHECK(t.size() == 1 + 5 + 1);
    CHECK(t[0].slot == 1 && t[0].row0 == 0 && t[0].rows == 5 && t[0].scale == 2.0f);
    CHECK(t[5].slot == 3 && t[5].row0 == 5 + 64 && t[5].rows == 1);
    CHECK(t[6].slot == 4 && t[6].rows == 16 && t[6].scale == 5.0f);
    CHECK(make_native_tiles(offs, nullptr, 64, t) == 3);
    CHECK(t.size() == 1 + 2 + 1 && t[1].rows == 64 && t[2].rows == 1 && t[0].scale == 1.0f);
    CHECK_THROWS(make_native_tiles(offs, nullptr, 8, t));
    CHECK_THROWS(make_native_tiles(offs, nullptr, 24, t));
    std::vector<int32_t> bad = {0, 4, 2};
    CHECK_THROWS(make_native_tiles(bad, nullptr, 16, t));
    CHECK(nvn_class(128, 55, 1152) == 0 && nvn_class(128, 55, 2304) == 1);
    CHECK(nvn_class(1024, 95, 2304) == 1 && nvn_class(1024, 95, 1152) == 0);
    CHECK(nvn_class(16384, 128, 1152) == 2 && nvn_class(16384, 128, 2304) == 3);
    CHECK(nvn_class(0, 0, 2304) == 1);
    for (int c = 0; c < kNvnClasses; ++c) CHECK(kNvnRule[c] >= 0 && kNvnRule[c] < kNvnCount);
    CHECK(nvn_rule(128, 55, 2304) == kNvnRule[1] && nvn_rule(16384, 128, 1152) == kNvnRule[2]);
    int rule[4] = {1, 2, 3, 4};
    CHECK(parse_nvn_rule("5,10,18,24", rule) && rule[0] == 5 && rule[1] == 10 && rule[2] == 18 && rule[3] == 24);
    CHECK(!parse_nvn_rule("5,10,18", rule) && rule[2] == 18);
    CHECK(!parse_nvn_rule("5,10,18,24,3", rule));
    CHECK(!parse_nvn_rule("5,10,99,1", rule));
    CHECK(!parse_nvn_rule("5,,10,1", rule));
    CHECK(!parse_nvn_rule("a,1,2,3", rule));
    CHECK(!parse_nvn_rule("", rule) && !parse_nvn_rule(nullptr, rule));
    CHECK(rule[0] == 5 && rule[3] == 24);
    for (int v = 0; v < kNvnCount; ++v) {
        CHECK(kNvn[v].wc == 4 || kNvn[v].wc == 8);
        CHECK(kNvn[v].ct >= 1 && kNvn[v].mt >= 1 && (kNvn[v].staged != 0 || kNvn[v].u >= 1));
        CHECK(kNvn[v].staged >= 0 && kNvn[v].staged <= 3);
        CHECK(nvn_shape_ok(v, 2304, 1152));
        CHECK(nvn_shape_ok(v, 2304, 2304) == (kNvn[v].staged != 3));
        CHECK(!nvn_shape_ok(v, 2304, 100) && !nvn_shape_ok(v, 2304, 0) && !nvn_shape_ok(v, 2304, 4096) && !nvn_shape_ok(v, 0, 1152));
    }
    CHECK(!nvn_shape_ok(-1, 2304, 1152) && !nvn_shape_ok(kNvnCount, 2304, 1152));
    CHECK(!nvn_shape_ok(25, 2303, 1152) && nvn_shape_ok(25, 2304, 384));
    CHECK(kNvn[kNvnFallback].staged == 0);
    CHECK(kNvn[kNvnRule[1]].staged == 1);
}

void test_bound() {
    const NativeBound d = native_bound(16, 55, false);
    CHECK(std::fabs(d.weight_bytes - 55.0 * 4478976.0) < 1.0);
    CHECK(std::fabs(d.bytes_us - 160.4) < 0.1);
    CHECK(d.native_floor_us == d.bytes_us && d.bf16_floor_us == d.bytes_us);
    const NativeBound c = native_bound(2048, 128, false);
    CHECK(std::fabs(c.bytes_us - 373.2) < 0.2);
    CHECK(std::fabs(c.bf16_compute_us - 558.0) < 0.5);
    CHECK(std::fabs(c.native_compute_us - 139.5) < 0.2);
    CHECK(c.bf16_floor_us == c.bf16_compute_us && c.native_floor_us == c.bytes_us);
    CHECK(c.act_bytes_native > c.act_bytes_bf16);
    const NativeBound m = native_bound(2048, 128, true);
    CHECK(std::fabs(m.bytes_us - 684.3) < 0.2);
    CHECK(std::fabs(m.native_compute_us - 279.0) < 0.2);
    CHECK(m.native_floor_us == m.bytes_us && m.bf16_floor_us == m.bytes_us);
}

// The instruction model against a plain sum over matrices, with the operand map written a second time.
void test_mma_model() {
    for (int it = 0; it < 20; ++it) {
        uint32_t A[16][64], B[8][64], SA[16][4], SB[8][4];
        for (auto& r : A)
            for (auto& v : r) v = rnd32() & 15u;
        for (auto& r : B)
            for (auto& v : r) v = rnd32() & 15u;
        for (auto& r : SA)
            for (auto& v : r) v = 0x28u + rnd32() % 0x28u;
        for (auto& r : SB)
            for (auto& v : r) v = 0x28u + rnd32() % 0x28u;
        uint32_t a[32][4] = {}, b[32][2] = {}, sfa[32] = {}, sfb[32] = {};
        float c[32][4];
        for (int l = 0; l < 32; ++l) {
            const int g = l / 4, tid = l % 4;
            for (int i = 0; i < 8; ++i) {
                a[l][0] |= A[g][8 * tid + i] << (4 * i);
                a[l][1] |= A[g + 8][8 * tid + i] << (4 * i);
                a[l][2] |= A[g][32 + 8 * tid + i] << (4 * i);
                a[l][3] |= A[g + 8][32 + 8 * tid + i] << (4 * i);
                b[l][0] |= B[g][8 * tid + i] << (4 * i);
                b[l][1] |= B[g][32 + 8 * tid + i] << (4 * i);
            }
            for (int q = 0; q < 4; ++q) {
                if (tid == 0) sfa[l] |= SA[g][q] << (8 * q);
                if (tid == 1) sfa[l] |= SA[g + 8][q] << (8 * q);
                if (tid == 0) sfb[l] |= SB[g][q] << (8 * q);
                if (tid >= 2) sfa[l] = 0x7f7f7f7fu;   // not used by the instruction
            }
            for (int x = 0; x < 4; ++x) c[l][x] = static_cast<float>(l + x);
        }
        nvf4_mma_model(a, b, sfa, sfb, c);
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 8; ++j) {
                double acc = 0;
                for (int k = 0; k < 64; ++k)
                    acc += static_cast<double>(mx::e2m1_to_f32(A[i][k]) * mx::e4m3_to_f32(SA[i][k / 16])) *
                           static_cast<double>(mx::e2m1_to_f32(B[j][k]) * mx::e4m3_to_f32(SB[j][k / 16]));
                const int l = 4 * (i % 8) + j / 2, x = (i < 8 ? 0 : 2) + (j & 1);
                CHECK(c[l][x] == static_cast<float>(static_cast<double>(l + x) + acc));
            }
    }
}

void test_deviation() {
    const uint16_t one = mx::f32_to_bf16(1.0f), two = mx::f32_to_bf16(2.0f), three = mx::f32_to_bf16(3.0f);
    const uint16_t ref[4] = {one, two, two, one}, got[4] = {one, two, three, one};
    const Deviation d = deviation(ref, got, 4);
    CHECK(std::fabs(d.rel_l2 - std::sqrt(1.0 / 10.0)) < 1e-9);
    CHECK(d.changed == 0.25 && d.max_abs == 1.0);
    CHECK(std::fabs(d.max_in_rms - 1.0 / std::sqrt(2.5)) < 1e-9);
    const Deviation same = deviation(ref, ref, 4);
    CHECK(same.rel_l2 == 0 && same.changed == 0 && same.max_abs == 0);
    const Deviation none = deviation(ref, got, 0);
    CHECK(none.rel_l2 == 0 && none.changed == 0);
    const uint16_t zero[2] = {0, 0}, nz[2] = {one, 0};
    CHECK(deviation(zero, nz, 2).rel_l2 == 0 && deviation(zero, nz, 2).max_in_rms == 0 && deviation(zero, nz, 2).changed == 0.5);
    // combine_host: token t gets the sum of its 8 rows.
    const int T = 2, D = 3;
    std::vector<uint16_t> down(static_cast<size_t>(T) * 8 * D);
    std::vector<int32_t> src2dst(static_cast<size_t>(T) * 8);
    for (int i = 0; i < T * 8; ++i) src2dst[static_cast<size_t>(i)] = T * 8 - 1 - i;
    for (int r = 0; r < T * 8; ++r)
        for (int c = 0; c < D; ++c) down[static_cast<size_t>(r) * D + c] = mx::f32_to_bf16(static_cast<float>(r < 8 ? 1 : 2) * static_cast<float>(c + 1));
    std::vector<uint16_t> out;
    combine_host(down.data(), src2dst.data(), T, D, out);
    CHECK(out.size() == 6);
    CHECK(mx::bf16_to_f32(out[0]) == 16.0f && mx::bf16_to_f32(out[2]) == 48.0f && mx::bf16_to_f32(out[3]) == 8.0f && mx::bf16_to_f32(out[5]) == 24.0f);
}

}  // namespace

int main() {
    test_e2m1();
    test_e4m3();
    test_nv_quant();
    test_mx_quant();
    test_tiles_and_rule();
    test_bound();
    test_mma_model();
    test_deviation();
    return test_result("test_native_path");
}
