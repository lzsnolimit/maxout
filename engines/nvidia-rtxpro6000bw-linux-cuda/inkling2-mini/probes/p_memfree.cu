// p_memfree.cu - what the free-memory numbers mean, and how much memory is really allocatable
// (pitfall M18).
//   meminfo_start        : cudaMemGetInfo and NVML before any large allocation
//   known_alloc          : allocate and fill exactly 1 GiB; change of cudaMemGetInfo free and of
//                          NVML used. Device-wide view: both change by about 1024 MiB.
//   largest_single_alloc : binary search of the largest single cudaMalloc (64 MiB resolution)
//   total_allocatable    : 1 GiB allocations until one fails, then 64 MiB ones; all filled
//   meminfo_end          : after every free
// Formulas (README "memfree"):
//   delta_memgetinfo_mib = (free_before - free_after) / 2^20
//   delta_nvml_mib       = nvml_used_after - nvml_used_before
//   total_allocatable_gib = (n_1gib * 2^30 + n_64mib * 2^26) / 2^30
#define PROBE_NAME "memfree"
#include "probe_common.h"

static void mem_line(const char* name) {
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    J j(name);
    j.n("memgetinfo_free_mib", fr / 1048576.0).n("memgetinfo_total_mib", tot / 1048576.0)
        .n("memgetinfo_used_mib", (tot - fr) / 1048576.0).raw("state", state_json(read_state()));
    j.emit();
}

static bool try_alloc(void** p, size_t bytes) {
    const cudaError_t e = cudaMalloc(p, bytes);
    if (e != cudaSuccess) {
        cudaGetLastError();  // clear the error state
        *p = nullptr;
        return false;
    }
    return true;
}

int main() {
    Ctx c = ctx_init();
    const size_t MiB = 1ULL << 20, GiB = 1ULL << 30;
    const bool touch = env_i("PROBE_MEM_TOUCH", 1) != 0;
    mem_line("meminfo_start");

    // known allocation
    {
        size_t f0 = 0, f1 = 0, tot = 0;
        CK(cudaMemGetInfo(&f0, &tot));
        const GpuState s0 = read_state();
        void* p = nullptr;
        dmalloc(&p, GiB);
        CK(cudaMemset(p, 0x11, GiB));
        CK(cudaDeviceSynchronize());
        CK(cudaMemGetInfo(&f1, &tot));
        const GpuState s1 = read_state();
        J j("known_alloc");
        j.n("alloc_mib", 1024.0)
            .n("delta_memgetinfo_mib", (static_cast<double>(f0) - static_cast<double>(f1)) / 1048576.0)
            .n("delta_nvml_mib", s1.mem_used_mib - s0.mem_used_mib)
            .n("memgetinfo_free_mib_before", f0 / 1048576.0).n("memgetinfo_free_mib_after", f1 / 1048576.0)
            .n("nvml_used_mib_before", s0.mem_used_mib).n("nvml_used_mib_after", s1.mem_used_mib)
            .t("unit", "MiB");
        j.emit();
        CK(cudaFree(p));
    }

    // largest single allocation
    {
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        size_t lo = 0, hi = tot / (64 * MiB) + 1;  // in units of 64 MiB; lo works, hi fails
        while (hi - lo > 1) {
            const size_t mid = lo + (hi - lo) / 2;
            void* p = nullptr;
            if (try_alloc(&p, mid * 64 * MiB)) {
                lo = mid;
                CK(cudaFree(p));
            } else {
                hi = mid;
            }
        }
        J j("largest_single_alloc");
        j.n("largest_mib", static_cast<double>(lo) * 64.0).n("resolution_mib", 64.0)
            .n("memgetinfo_free_mib_before", fr / 1048576.0)
            .n("free_minus_largest_mib", fr / 1048576.0 - static_cast<double>(lo) * 64.0).t("unit", "MiB");
        j.emit();
    }

    // total allocatable in 1 GiB steps, then 64 MiB steps
    {
        std::vector<void*> blocks;
        size_t n_g = 0, n_m = 0;
        for (;;) {
            void* p = nullptr;
            if (!try_alloc(&p, GiB)) break;
            if (touch) CK(cudaMemset(p, 0x22, GiB));
            blocks.push_back(p);
            ++n_g;
        }
        for (;;) {
            void* p = nullptr;
            if (!try_alloc(&p, 64 * MiB)) break;
            if (touch) CK(cudaMemset(p, 0x33, 64 * MiB));
            blocks.push_back(p);
            ++n_m;
        }
        CK(cudaDeviceSynchronize());
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        const GpuState s = read_state();
        J j("total_allocatable");
        j.i("blocks_1gib", static_cast<long long>(n_g)).i("blocks_64mib", static_cast<long long>(n_m))
            .n("total_allocatable_gib", (static_cast<double>(n_g) * GiB + static_cast<double>(n_m) * 64 * MiB) / GiB)
            .i("filled", touch ? 1 : 0)
            .n("memgetinfo_free_mib_at_full", fr / 1048576.0).n("memgetinfo_total_mib", tot / 1048576.0)
            .n("nvml_used_mib_at_full", s.mem_used_mib).n("nvml_total_mib", s.mem_total_mib)
            .t("unit", "GiB");
        j.emit();
        for (void* p : blocks) CK(cudaFree(p));
    }
    mem_line("meminfo_end");
    (void)c;
    return 0;
}
