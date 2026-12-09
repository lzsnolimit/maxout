// probe_common.h - shared helpers of the hardware-peak probes (host and device side).
// Each probe defines PROBE_NAME before it includes this file.
// Output contract: one JSON object per line on stdout. Human text goes to stderr only.
#pragma once
#include <cuda_runtime.h>

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifndef PROBE_NAME
#define PROBE_NAME "unnamed"
#endif
// build.sh passes -DPROBE_BUILD_ARCH=<arch> as a bare token (no quotes on the command line).
#ifndef PROBE_BUILD_ARCH
#define PROBE_BUILD_ARCH unknown
#endif
#define PROBE_STR2(x) #x
#define PROBE_STR(x) PROBE_STR2(x)

#define CK(call)                                                                                   \
    do {                                                                                           \
        cudaError_t e__ = (call);                                                                  \
        if (e__ != cudaSuccess) {                                                                  \
            std::printf("{\"probe\":\"%s\",\"result\":\"error\",\"line\":%d,\"msg\":\"%s\"}\n",    \
                        PROBE_NAME, __LINE__, cudaGetErrorString(e__));                            \
            std::fflush(stdout);                                                                   \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

static inline double env_d(const char* name, double def) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::atof(v) : def;
}
static inline long long env_i(const char* name, long long def) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::atoll(v) : def;
}
static inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static inline void sleep_s(double s) {
    std::this_thread::sleep_for(std::chrono::duration<double>(s));
}

// ---------------------------------------------------------------------------------------------
// GPU state from NVML (dlopen, no header necessary). Fallback: nvidia-smi.
// The NVML device index is PROBE_NVML_INDEX (default 0). It is not matched to the CUDA device.
// ---------------------------------------------------------------------------------------------
struct GpuState {
    const char* src = "none";
    int clock_mhz = -1;       // NVML graphics clock (current)
    int temp_c = -1;
    int util_gpu = -1;        // percent, averaged by the driver over its own sample period
    int util_mem = -1;
    int procs = -1;           // compute processes on the device, this process included
    double power_w = -1;
    double power_limit_w = -1;
    double mem_used_mib = -1; // device-wide, from NVML
    double mem_total_mib = -1;
};

struct NvmlMem { unsigned long long total, free, used; };
struct NvmlUtil { unsigned gpu, memory; };

struct NvmlLib {
    bool ok = false;
    void* dev = nullptr;
    int (*temp)(void*, int, unsigned*) = nullptr;
    int (*power)(void*, unsigned*) = nullptr;
    int (*plimit)(void*, unsigned*) = nullptr;
    int (*util)(void*, NvmlUtil*) = nullptr;
    int (*mem)(void*, NvmlMem*) = nullptr;
    int (*clk)(void*, int, unsigned*) = nullptr;
    int (*procs)(void*, unsigned*, void*) = nullptr;
};

static inline NvmlLib& nvml_lib() {
    static NvmlLib n;
    static bool tried = false;
    if (tried) return n;
    tried = true;
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    if (!lib) return n;
    auto init = reinterpret_cast<int (*)()>(dlsym(lib, "nvmlInit_v2"));
    auto byidx = reinterpret_cast<int (*)(unsigned, void**)>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
    if (!init || !byidx || init() != 0) return n;
    if (byidx(static_cast<unsigned>(env_i("PROBE_NVML_INDEX", 0)), &n.dev) != 0) return n;
    n.temp = reinterpret_cast<int (*)(void*, int, unsigned*)>(dlsym(lib, "nvmlDeviceGetTemperature"));
    n.power = reinterpret_cast<int (*)(void*, unsigned*)>(dlsym(lib, "nvmlDeviceGetPowerUsage"));
    n.plimit = reinterpret_cast<int (*)(void*, unsigned*)>(dlsym(lib, "nvmlDeviceGetEnforcedPowerLimit"));
    n.util = reinterpret_cast<int (*)(void*, NvmlUtil*)>(dlsym(lib, "nvmlDeviceGetUtilizationRates"));
    n.mem = reinterpret_cast<int (*)(void*, NvmlMem*)>(dlsym(lib, "nvmlDeviceGetMemoryInfo"));
    n.clk = reinterpret_cast<int (*)(void*, int, unsigned*)>(dlsym(lib, "nvmlDeviceGetClockInfo"));
    n.procs = reinterpret_cast<int (*)(void*, unsigned*, void*)>(
        dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v3"));
    n.ok = true;
    return n;
}

static inline GpuState read_state() {
    GpuState s;
    NvmlLib& n = nvml_lib();
    if (n.ok) {
        s.src = "nvml";
        unsigned u = 0;
        if (n.temp && n.temp(n.dev, 0, &u) == 0) s.temp_c = static_cast<int>(u);
        if (n.power && n.power(n.dev, &u) == 0) s.power_w = u / 1000.0;
        if (n.plimit && n.plimit(n.dev, &u) == 0) s.power_limit_w = u / 1000.0;
        if (n.clk && n.clk(n.dev, 0, &u) == 0) s.clock_mhz = static_cast<int>(u);
        NvmlUtil ut{};
        if (n.util && n.util(n.dev, &ut) == 0) {
            s.util_gpu = static_cast<int>(ut.gpu);
            s.util_mem = static_cast<int>(ut.memory);
        }
        NvmlMem m{};
        if (n.mem && n.mem(n.dev, &m) == 0) {
            s.mem_used_mib = m.used / 1048576.0;
            s.mem_total_mib = m.total / 1048576.0;
        }
        unsigned cnt = 0;  // count 0 + null buffer: NVML returns the necessary count
        if (n.procs) {
            const int rc = n.procs(n.dev, &cnt, nullptr);
            if (rc == 0 || rc == 7) s.procs = static_cast<int>(cnt);
        }
        return s;
    }
    FILE* p = popen("nvidia-smi --query-gpu=temperature.gpu,power.draw,utilization.gpu,"
                    "utilization.memory,memory.used,memory.total --format=csv,noheader,nounits "
                    "2>/dev/null | head -n 1", "r");
    if (p) {
        double t = -1, pw = -1, ug = -1, um = -1, mu = -1, mt = -1;
        if (std::fscanf(p, "%lf, %lf, %lf, %lf, %lf, %lf", &t, &pw, &ug, &um, &mu, &mt) == 6) {
            s.src = "nvidia-smi";
            s.temp_c = static_cast<int>(t);
            s.power_w = pw;
            s.util_gpu = static_cast<int>(ug);
            s.util_mem = static_cast<int>(um);
            s.mem_used_mib = mu;
            s.mem_total_mib = mt;
        }
        pclose(p);
    }
    return s;
}

// ---------------------------------------------------------------------------------------------
// JSON line builder
// ---------------------------------------------------------------------------------------------
struct Stat { double mn = 0, med = 0, mx = 0; };

static inline Stat stat_of(std::vector<double> v) {
    Stat s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.mn = v.front();
    s.mx = v.back();
    const size_t n = v.size();
    s.med = (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    return s;
}

struct J {
    std::string s;
    explicit J(const std::string& result) {
        s = "{\"probe\":\"" PROBE_NAME "\",\"result\":\"" + result + "\"";
    }
    J& key(const char* k) { s += ",\""; s += k; s += "\":"; return *this; }
    J& n(const char* k, double v) {
        char b[64];
        if (std::isfinite(v)) std::snprintf(b, sizeof b, "%.6g", v);
        else std::snprintf(b, sizeof b, "null");
        key(k); s += b; return *this;
    }
    J& i(const char* k, long long v) {
        char b[64];
        std::snprintf(b, sizeof b, "%lld", v);
        key(k); s += b; return *this;
    }
    J& t(const char* k, const std::string& v) { key(k); s += "\"" + v + "\""; return *this; }
    J& raw(const char* k, const std::string& json) { key(k); s += json; return *this; }
    // value statistics: <unit> is the unit of min / median / max
    J& stat(const Stat& st, const char* unit) {
        n("min", st.mn); n("median", st.med); n("max", st.mx); t("unit", unit); return *this;
    }
    void emit() {
        s += "}";
        std::puts(s.c_str());
        std::fflush(stdout);
    }
};

static inline std::string state_json(const GpuState& g) {
    std::string out = "{\"src\":\"";
    out += g.src;
    out += "\"";
    J k("x");
    k.s.clear();
    k.n("nvml_clock_mhz", g.clock_mhz).n("temp_c", g.temp_c).n("power_w", g.power_w)
        .n("power_limit_w", g.power_limit_w).n("util_gpu", g.util_gpu).n("util_mem", g.util_mem)
        .n("mem_used_mib", g.mem_used_mib).n("mem_total_mib", g.mem_total_mib).n("procs", g.procs);
    out += k.s;
    out += "}";
    return out;
}

static inline std::string arr_json(const std::vector<double>& v) {
    std::string out = "[";
    char b[40];
    for (size_t i = 0; i < v.size(); ++i) {
        std::snprintf(b, sizeof b, i ? ",%.5g" : "%.5g", v[i]);
        out += b;
    }
    return out + "]";
}

// ---------------------------------------------------------------------------------------------
// Device helpers: global timer, clock sample, warm-up load
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long gtimer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// One thread counts SM clock cycles (clock64) against the global timer (ns) for at least min_ns.
// out[0] = cycles, out[1] = ns. MHz = 1000 * cycles / ns.
__global__ void clk_sample_kernel(unsigned long long* out, unsigned long long min_ns) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const unsigned long long t0 = gtimer_ns();
    const long long c0 = clock64();
    unsigned long long t1;
    long long c1;
    unsigned x = 1;
    do {
        for (int i = 0; i < 4096; ++i) x = x * 1664525u + 1013904223u;
        t1 = gtimer_ns();
        c1 = clock64();
    } while (t1 - t0 < min_ns);
    out[0] = static_cast<unsigned long long>(c1 - c0);
    out[1] = t1 - t0;
    out[2] = x;
}

// Register-only load on every thread for at least min_ns (clock ramp before a measurement).
__global__ void busy_kernel(float* sink, unsigned long long min_ns) {
    const unsigned long long t0 = gtimer_ns();
    float x = static_cast<float>(threadIdx.x);
    do {
        for (int i = 0; i < 2048; ++i) x = __fmaf_rn(x, 0.999f, 0.001f);
    } while (gtimer_ns() - t0 < min_ns);
    if (threadIdx.x == 0 && blockIdx.x == 0) sink[0] = x;
}

// cudaMalloc takes void**: this helper accepts a typed pointer.
template <class T>
static inline void dmalloc(T** p, size_t bytes) {
    void* v = nullptr;
    CK(cudaMalloc(&v, bytes));
    *p = static_cast<T*>(v);
}

struct Ctx {
    cudaDeviceProp prop{};
    cudaStream_t stream = nullptr;
    unsigned long long* d_clk = nullptr;  // 4 x u64
    float* d_sink = nullptr;              // 16 floats
    int sms = 0;
    double warm_ms = 800.0;               // PROBE_WARM_MS: longer than the clock ramp (pitfall M17)
};

static inline Ctx ctx_init() {
    Ctx c;
    CK(cudaSetDevice(0));
    CK(cudaGetDeviceProperties(&c.prop, 0));
    CK(cudaStreamCreate(&c.stream));
    dmalloc(&c.d_clk, 4 * sizeof(unsigned long long));
    dmalloc(&c.d_sink, 16 * sizeof(float));
    c.sms = c.prop.multiProcessorCount;
    c.warm_ms = env_d("PROBE_WARM_MS", 800.0);
    int rt = 0, drv = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    J("device").t("name", c.prop.name)
        .i("cc_major", c.prop.major).i("cc_minor", c.prop.minor).i("sm_count", c.sms)
        .i("total_mem_bytes", static_cast<long long>(c.prop.totalGlobalMem))
        .i("memgetinfo_free_bytes", static_cast<long long>(fr))
        .i("memgetinfo_total_bytes", static_cast<long long>(tot))
        .i("l2_cache_bytes", c.prop.l2CacheSize)
        .i("smem_per_sm_bytes", static_cast<long long>(c.prop.sharedMemPerMultiprocessor))
        .i("regs_per_sm", c.prop.regsPerMultiprocessor)
        .i("max_threads_per_sm", c.prop.maxThreadsPerMultiProcessor)
        .i("cuda_runtime_version", rt).i("cuda_driver_api_version", drv)
        .t("build_arch", PROBE_STR(PROBE_BUILD_ARCH))
        .raw("state", state_json(read_state())).emit();
    return c;
}

// Keep every SM busy for warm_ms. No host gap follows: the caller enqueues its work at once.
static inline void warm(Ctx& c) {
    if (c.warm_ms <= 0) return;
    busy_kernel<<<c.sms * 2, 256, 0, c.stream>>>(c.d_sink, static_cast<unsigned long long>(c.warm_ms * 1e6));
}

// Enqueue the clock sample (2 ms, one thread). Read it with clk_read() after a synchronize.
static inline void clk_enqueue(Ctx& c) {
    clk_sample_kernel<<<1, 32, 0, c.stream>>>(c.d_clk, 2000000ULL);
}
static inline double clk_read(Ctx& c) {
    unsigned long long h[4] = {0, 0, 0, 0};
    CK(cudaMemcpy(h, c.d_clk, sizeof h, cudaMemcpyDeviceToHost));
    return h[1] ? 1000.0 * static_cast<double>(h[0]) / static_cast<double>(h[1]) : -1.0;
}

struct Meas {
    int reps = 0;
    std::vector<double> ms;  // time of each repeat
    Stat t;                  // min / median / max of ms
    double sm_clock_mhz = -1;  // clock64 against globaltimer, straight after the timed repeats
    GpuState pre, during, post;
};

// warm-up -> 2 untimed launches -> reps timed launches (events between them, no host gap)
// -> clock sample. "pre" is read before the warm-up, "during" while the queue runs (valid only
// when the queue is longer than the NVML call), "post" straight after the synchronize.
template <class F>
static inline Meas measure(Ctx& c, int reps, F&& launch) {
    Meas m;
    m.reps = reps;
    m.pre = read_state();
    std::vector<cudaEvent_t> ev(static_cast<size_t>(reps) + 1);
    for (auto& e : ev) CK(cudaEventCreate(&e));
    warm(c);
    launch();
    launch();
    CK(cudaEventRecord(ev[0], c.stream));
    for (int r = 0; r < reps; ++r) {
        launch();
        CK(cudaEventRecord(ev[r + 1], c.stream));
    }
    clk_enqueue(c);
    m.during = read_state();
    CK(cudaStreamSynchronize(c.stream));
    m.post = read_state();
    CK(cudaGetLastError());
    m.sm_clock_mhz = clk_read(c);
    m.ms.resize(reps);
    for (int r = 0; r < reps; ++r) {
        float f = 0.f;
        CK(cudaEventElapsedTime(&f, ev[r], ev[r + 1]));
        m.ms[r] = f;
    }
    for (auto& e : ev) CK(cudaEventDestroy(e));
    m.t = stat_of(m.ms);
    return m;
}

// rate = work / time for each repeat (work in the unit that the caller wants per second)
static inline Stat rate_stat(const Meas& m, double work_per_rep, double scale) {
    std::vector<double> r;
    for (double ms : m.ms) r.push_back(ms > 0 ? work_per_rep / (ms * 1e-3) * scale : 0.0);
    return stat_of(r);
}

static inline J& add_meas(J& j, const Meas& m) {
    j.i("reps", m.reps).n("t_ms_min", m.t.mn).n("t_ms_median", m.t.med).n("t_ms_max", m.t.mx)
        .n("sm_clock_mhz", m.sm_clock_mhz)
        .raw("pre", state_json(m.pre)).raw("during", state_json(m.during)).raw("post", state_json(m.post));
    return j;
}

static inline J& add_grid(J& j, long long blocks, long long threads) {
    j.i("blocks", blocks).i("threads_per_block", threads).i("warps_per_block", threads / 32)
        .i("warps_total", blocks * (threads / 32));
    return j;
}
