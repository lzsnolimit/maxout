// p_hostlink.cu - host <-> device copy rate (the PCIe link and the host memory path).
//   h2d_pinned_<MiB>mib / d2h_pinned_<MiB>mib / h2d_pageable_<MiB>mib / d2h_pageable_<MiB>mib
//   sizes 1, 4, 16, 64, 256, 1024 MiB
// Formula (README "hostlink"): GB/s = bytes / wall seconds of one synchronous cudaMemcpy / 1e9
// The link generation and width come from nvidia-smi (pcie.link.gen.current, pcie.link.width.current).
#define PROBE_NAME "hostlink"
#include "probe_common.h"

int main() {
    Ctx c = ctx_init();
    {
        FILE* p = popen("nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current,"
                        "pcie.link.gen.max,pcie.link.width.max --format=csv,noheader,nounits 2>/dev/null | head -n 1", "r");
        char line[256] = "";
        if (p) {
            if (std::fgets(line, sizeof line, p)) {
                for (char* q = line; *q; ++q) {
                    if (*q == '\n' || *q == '"' || *q == '\\') *q = ' ';
                }
            }
            pclose(p);
        }
        J j("pcie_link");
        j.t("fields", "gen_current, width_current, gen_max, width_max").t("csv", line);
        j.emit();
    }
    const size_t MiB = 1ULL << 20;
    const size_t max_bytes = 1024 * MiB;
    void* d = nullptr;
    void* h_pin = nullptr;
    dmalloc(&d, max_bytes);
    CK(cudaMemset(d, 0x44, max_bytes));
    CK(cudaHostAlloc(&h_pin, max_bytes, cudaHostAllocDefault));
    void* h_page = std::malloc(max_bytes);
    if (!h_page) {
        J("error").t("msg", "host malloc failed").emit();
        return 2;
    }
    std::memset(h_pin, 0x55, max_bytes);
    std::memset(h_page, 0x66, max_bytes);  // touch every page
    const size_t sizes_mib[] = {1, 4, 16, 64, 256, 1024};
    for (int pinned = 1; pinned >= 0; --pinned) {
        void* h = pinned ? h_pin : h_page;
        for (int dir = 0; dir < 2; ++dir) {  // 0 = host to device, 1 = device to host
            for (size_t mib : sizes_mib) {
                const size_t bytes = mib * MiB;
                const int reps = static_cast<int>(std::max<size_t>(5, std::min<size_t>(50, (2048 * MiB) / bytes)));
                const GpuState pre = read_state();
                warm(c);
                CK(cudaStreamSynchronize(c.stream));
                std::vector<double> gbps, ms;
                for (int r = -1; r < reps; ++r) {  // r = -1: not timed
                    const double t0 = now_s();
                    if (dir == 0) CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
                    else CK(cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost));
                    const double dt = now_s() - t0;
                    if (r >= 0 && dt > 0) {
                        gbps.push_back(bytes / dt / 1e9);
                        ms.push_back(dt * 1e3);
                    }
                }
                char name[64];
                std::snprintf(name, sizeof name, "%s_%s_%zumib", dir == 0 ? "h2d" : "d2h",
                              pinned ? "pinned" : "pageable", mib);
                J j(name);
                j.i("bytes", static_cast<long long>(bytes)).i("reps", reps).stat(stat_of(gbps), "GB/s")
                    .n("t_ms_median", stat_of(ms).med)
                    .raw("pre", state_json(pre)).raw("post", state_json(read_state()));
                j.emit();
            }
        }
    }
    std::free(h_page);
    CK(cudaFreeHost(h_pin));
    CK(cudaFree(d));
    return 0;
}
