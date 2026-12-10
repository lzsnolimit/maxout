// Virtual memory functions of the CUDA driver for the global KV region (node N1): reserve an address range,
// make physical blocks, map a block at an address. Host code of a CUDA translation unit.
// The functions are found at run time in libcuda.so.1 (the CUDA runtime loads the same library), so a program
// that links the engine needs no new link dependency. When the library or a function is absent, ok() is false
// and the engine uses one fixed allocation (src/engine/batch_engine.cuh).
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstdint>
#include <string>

namespace mx {

class KvVmm {
public:
    bool init() {
        lib_ = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) return fail("libcuda.so.1 not found");
#define MX_VMM_SYM(name)                                               \
    name##_ = reinterpret_cast<decltype(name##_)>(dlsym(lib_, #name)); \
    if (!name##_) return fail("no symbol " #name);
        MX_VMM_SYM(cuMemAddressReserve)
        MX_VMM_SYM(cuMemAddressFree)
        MX_VMM_SYM(cuMemCreate)
        MX_VMM_SYM(cuMemRelease)
        MX_VMM_SYM(cuMemMap)
        MX_VMM_SYM(cuMemUnmap)
        MX_VMM_SYM(cuMemSetAccess)
        MX_VMM_SYM(cuMemGetAllocationGranularity)
#undef MX_VMM_SYM
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return fail("cudaGetDevice failed");
        prop_ = CUmemAllocationProp{};
        prop_.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop_.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop_.location.id = dev;
        size_t g = 0;
        if (cuMemGetAllocationGranularity_(&g, &prop_, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0)
            return fail("cuMemGetAllocationGranularity failed");
        granularity_ = static_cast<int64_t>(g);
        ok_ = true;
        return true;
    }
    bool ok() const { return ok_; }
    int64_t granularity() const { return granularity_; }
    const std::string& why() const { return why_; }

    bool reserve(int64_t bytes, char** va) {
        CUdeviceptr p = 0;
        if (cuMemAddressReserve_(&p, static_cast<size_t>(bytes), 0, 0, 0) != CUDA_SUCCESS) return fail("cuMemAddressReserve failed");
        *va = reinterpret_cast<char*>(p);
        return true;
    }
    void free_range(char* va, int64_t bytes) { cuMemAddressFree_(reinterpret_cast<CUdeviceptr>(va), static_cast<size_t>(bytes)); }
    bool create(int64_t bytes, CUmemGenericAllocationHandle* h) {
        return cuMemCreate_(h, static_cast<size_t>(bytes), &prop_, 0) == CUDA_SUCCESS || fail("cuMemCreate failed");
    }
    void release(CUmemGenericAllocationHandle h) { cuMemRelease_(h); }
    // Maps the block and gives read and write access.
    bool map(char* va, int64_t bytes, CUmemGenericAllocationHandle h) {
        if (cuMemMap_(reinterpret_cast<CUdeviceptr>(va), static_cast<size_t>(bytes), 0, h, 0) != CUDA_SUCCESS) return fail("cuMemMap failed");
        CUmemAccessDesc d{};
        d.location = prop_.location;
        d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (cuMemSetAccess_(reinterpret_cast<CUdeviceptr>(va), static_cast<size_t>(bytes), &d, 1) != CUDA_SUCCESS) return fail("cuMemSetAccess failed");
        return true;
    }
    bool unmap(char* va, int64_t bytes) {
        return cuMemUnmap_(reinterpret_cast<CUdeviceptr>(va), static_cast<size_t>(bytes)) == CUDA_SUCCESS || fail("cuMemUnmap failed");
    }

private:
    bool fail(const char* w) {
        why_ = w;
        return false;
    }
    void* lib_ = nullptr;
    bool ok_ = false;
    int64_t granularity_ = 0;
    std::string why_;
    CUmemAllocationProp prop_{};
    decltype(&::cuMemAddressReserve) cuMemAddressReserve_ = nullptr;
    decltype(&::cuMemAddressFree) cuMemAddressFree_ = nullptr;
    decltype(&::cuMemCreate) cuMemCreate_ = nullptr;
    decltype(&::cuMemRelease) cuMemRelease_ = nullptr;
    decltype(&::cuMemMap) cuMemMap_ = nullptr;
    decltype(&::cuMemUnmap) cuMemUnmap_ = nullptr;
    decltype(&::cuMemSetAccess) cuMemSetAccess_ = nullptr;
    decltype(&::cuMemGetAllocationGranularity) cuMemGetAllocationGranularity_ = nullptr;
};

}  // namespace mx
