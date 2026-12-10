// A small host emulation of CUDA kernels for tests of the kernel logic (index maps, staging, decode, tiles).
// It runs each thread of a CTA as a host thread, with barriers for __syncthreads() and for the warp-wide
// tensor-core instruction. It does not model timing, and its arithmetic inside one instruction is a model:
// FP32 products added in ascending k. The real instruction can round in another way, so this emulation tests
// the structure (which operands reach which output value, in which order of the groups), not the last bit of
// the card.
#pragma once
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __forceinline__ inline

struct uint3 {
    unsigned x, y, z;
};
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct alignas(16) uint4 {
    unsigned x, y, z, w;
};

inline thread_local uint3 threadIdx{0, 0, 0}, blockIdx{0, 0, 0};
inline thread_local dim3 blockDim, gridDim;

namespace mx_emu {

// A barrier for a group of threads. A thread that ends leaves the group.
class Barrier {
public:
    void reset(int members, std::function<void()> on_release = {}) {
        members_ = members;
        waiting_ = 0;
        on_release_ = std::move(on_release);
    }
    void wait() {
        std::unique_lock<std::mutex> lk(m_);
        if (++waiting_ == members_) {
            release();
            return;
        }
        const uint64_t gen = generation_;
        cv_.wait(lk, [&] { return generation_ != gen; });
    }
    void leave() {
        std::unique_lock<std::mutex> lk(m_);
        --members_;
        if (members_ > 0 && waiting_ == members_) release();
    }

private:
    void release() {
        if (on_release_) on_release_();
        waiting_ = 0;
        ++generation_;
        cv_.notify_all();
    }
    std::mutex m_;
    std::condition_variable cv_;
    int members_ = 0, waiting_ = 0;
    uint64_t generation_ = 0;
    std::function<void()> on_release_;
};

inline float bf16(uint32_t pair, int half) {
    const uint32_t u = ((pair >> (16 * half)) & 0xffffu) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// One step of the model sum. One definition, not inlined, so that each user has the same rounding.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline float dot_step(float acc, float a, float b) {
    volatile float p = a * b;
    return acc + p;
}

// Operands and results of one m16n8k16 instruction of a warp (register layout of the PTX instruction
// mma.sync.aligned.m16n8k16.row.col: lane = 4 * group + tid).
struct Warp {
    Barrier bar;
    Barrier wsync;   // __syncwarp(): the 32 lanes of the warp (a lane that ends leaves it)
    uint32_t a[32][4], b[32][2];
    float c[32][4], d[32][4];
    uint64_t instructions = 0;
    void compute() {
        ++instructions;
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 8; ++j) {
                const int lc = (i % 8) * 4 + j / 2, slot = (i < 8 ? 0 : 2) + (j & 1);
                float acc = c[lc][slot];
                for (int k = 0; k < 16; ++k) {
                    const int la = (i % 8) * 4 + (k % 8) / 2, ra = (i < 8 ? 0 : 1) + (k < 8 ? 0 : 2);
                    const int lb = j * 4 + (k % 8) / 2, rb = k < 8 ? 0 : 1;
                    acc = dot_step(acc, bf16(a[la][ra], k & 1), bf16(b[lb][rb], k & 1));
                }
                d[lc][slot] = acc;
            }
        }
    }
};
struct Cta {
    Barrier sync;
    std::vector<Warp> warps;
};
inline thread_local Cta* t_cta = nullptr;
inline thread_local Warp* t_warp = nullptr;
inline thread_local int t_lane = 0;
inline uint64_t g_instructions = 0;   // warp instructions of all launches (written after each CTA)

// The tensor-core instruction of one lane: gives the operands, waits for the 31 other lanes, takes the result.
inline void mma(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                const float* c) {
    Warp& w = *t_warp;
    const int l = t_lane;
    w.a[l][0] = a0;
    w.a[l][1] = a1;
    w.a[l][2] = a2;
    w.a[l][3] = a3;
    w.b[l][0] = b0;
    w.b[l][1] = b1;
    for (int i = 0; i < 4; ++i) w.c[l][i] = c[i];
    w.bar.wait();
    d0 = w.d[l][0];
    d1 = w.d[l][1];
    d2 = w.d[l][2];
    d3 = w.d[l][3];
}

// Runs kernel() for each thread of each CTA of the grid. CTAs run one after the other (so `static` shared
// memory is correct); the threads of one CTA run as host threads. block is a multiple of 32.
template <class F>
void launch(dim3 grid, unsigned block, F&& kernel) {
    if (block == 0 || block % 32 != 0) throw std::invalid_argument("mx_emu::launch: block must be a multiple of 32");
    for (unsigned by = 0; by < grid.y; ++by) {
        for (unsigned bx = 0; bx < grid.x; ++bx) {
            Cta cta;
            cta.sync.reset(static_cast<int>(block));
            cta.warps = std::vector<Warp>(block / 32);
            for (Warp& w : cta.warps) {
                w.bar.reset(32, [&w] { w.compute(); });
                w.wsync.reset(32);
            }
            std::vector<std::thread> threads;
            threads.reserve(block);
            for (unsigned t = 0; t < block; ++t) {
                threads.emplace_back([&, t] {
                    threadIdx = {t, 0, 0};
                    blockIdx = {bx, by, 0};
                    blockDim = dim3(block, 1, 1);
                    gridDim = grid;
                    t_cta = &cta;
                    t_warp = &cta.warps[t / 32];
                    t_lane = static_cast<int>(t % 32);
                    kernel();
                    t_warp->bar.leave();
                    t_warp->wsync.leave();
                    cta.sync.leave();
                });
            }
            for (std::thread& th : threads) th.join();
            for (const Warp& w : cta.warps) g_instructions += w.instructions;
        }
    }
}

// For kernels with no __syncthreads() and no tensor-core instruction: all threads in the calling thread.
template <class F>
void launch_serial(dim3 grid, unsigned block, F&& kernel) {
    for (unsigned by = 0; by < grid.y; ++by)
        for (unsigned bx = 0; bx < grid.x; ++bx)
            for (unsigned t = 0; t < block; ++t) {
                threadIdx = {t, 0, 0};
                blockIdx = {bx, by, 0};
                blockDim = dim3(block, 1, 1);
                gridDim = grid;
                kernel();
            }
}

}  // namespace mx_emu

inline void __syncthreads() { mx_emu::t_cta->sync.wait(); }
// The lanes of the warp of the calling thread wait for each other (only in kernels run by mx_emu::launch). The
// emulated lanes are host threads that do NOT run in step, so a kernel that passes data between lanes through
// shared memory with no __syncwarp() can read stale data here, as on the device.
inline void __syncwarp(unsigned = 0xffffffffu) { mx_emu::t_warp->wsync.wait(); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline unsigned atomicAdd(unsigned* p, unsigned v) {
    static std::mutex m;
    std::lock_guard<std::mutex> lk(m);
    const unsigned old = *p;
    *p += v;
    return old;
}
inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) {
    static std::mutex m;
    std::lock_guard<std::mutex> lk(m);
    const unsigned long long old = *p;
    *p += v;
    return old;
}
