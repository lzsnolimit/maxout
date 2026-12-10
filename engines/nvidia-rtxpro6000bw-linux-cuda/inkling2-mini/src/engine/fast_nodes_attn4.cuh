// Launch code of the far-key attention kernels of version 2 of the attention numerics (node N7).
// Include this file in a CUDA translation unit after kernels/ref_kernels.cuh. Rules: engine/fast_nodes_attn4.hpp.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "engine/fast_nodes_attn4.hpp"
#include "kernels/fast_nodes_attn4.cuh"
#include "kernels/fast_nodes_attn4n.cuh"

namespace mx {

// One launch of a far kernel. A CTA needs more shared memory than the default limit of a kernel, so the limit of
// the kernel is set before its first launch.
template <int SWEEP, int RT, int NBK>
inline void attn4_far(const mxn::FastAttn4Args& p) {
    static bool limit_set = false;
    const int smem = attn4_smem(SWEEP, RT, NBK);
    if (!limit_set) {
        if (cudaFuncSetAttribute(mxn::k_fast_attn4f<SWEEP, RT, NBK>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
            throw std::runtime_error("attn4_far: shared memory limit of the kernel");
        limit_set = true;
    }
    const dim3 grid(static_cast<unsigned>(p.a.KH), static_cast<unsigned>(attn4_blocks(p.rows, RT)));
    mxn::k_fast_attn4f<SWEEP, RT, NBK><<<grid, 96 * RT, static_cast<size_t>(smem)>>>(p);
}

// Launch `part` (0 .. 5, the order of kernels/fast_nodes_attn4.cuh) of one layer application.
// variant: the shape of the far kernels. 4: CTAs of 96 rows, key stages of 96 keys (sweeps 1 and 2) and 48 keys
// (sweep 3). 0: 96 rows, stages of 64 and 32 keys. 1: 96 rows, 32 keys in each sweep. 2: 32 rows. 3: 48 rows.
// The engine takes 2, 3 or 4 from the row count of the chunk (mx::attn4_shape). The output does not depend on
// the variant (measured: docs/idea-log-N7.md). The far key count p.nfar must be a multiple of mx::attn4_grid(variant).
inline void attn4_part(const mxn::FastAttn4Args& p, int part, int variant) {
    const dim3 ngrid(static_cast<unsigned>(p.a.KH), static_cast<unsigned>(attn3_blocks(p.a.pos0, p.rows)));
    switch (part) {
        case 0:
            if (variant == 0) attn4_far<1, 6, 4>(p);
            else if (variant == 4) attn4_far<1, 6, 6>(p);
            else if (variant == 1) attn4_far<1, 6, 2>(p);
            else if (variant == 2) attn4_far<1, 2, 2>(p);
            else attn4_far<1, 3, 2>(p);
            break;
        case 1: mxn::k_fast_attn4n<1><<<ngrid, kA3Threads>>>(p); break;
        case 2:
            if (variant == 0) attn4_far<2, 6, 4>(p);
            else if (variant == 4) attn4_far<2, 6, 6>(p);
            else if (variant == 1) attn4_far<2, 6, 2>(p);
            else if (variant == 2) attn4_far<2, 2, 2>(p);
            else attn4_far<2, 3, 2>(p);
            break;
        case 3: mxn::k_fast_attn4n<2><<<ngrid, kA3Threads>>>(p); break;
        case 4:
            if (variant == 0 || variant == 1) attn4_far<3, 6, 2>(p);
            else if (variant == 4) attn4_far<3, 6, 3>(p);
            else if (variant == 2) attn4_far<3, 2, 1>(p);
            else attn4_far<3, 3, 1>(p);
            break;
        default: mxn::k_fast_attn4n<3><<<ngrid, kA3Threads>>>(p); break;
    }
}
inline constexpr int kA4Variants = 5;
inline constexpr int kA4Launches = 6;

// The six launches of one layer application. Returns the number of launches.
inline int attn4_run(const mxn::FastAttn4Args& p, int variant) {
    for (int part = 0; part < kA4Launches; ++part) attn4_part(p, part, variant);
    return kA4Launches;
}

}  // namespace mx
