// Launch code of the attention kernel of the local layers for version 2 of the attention numerics (node N8).
// Include this file in a CUDA translation unit after kernels/ref_kernels.cuh. Rules: engine/fast_nodes_attn5.hpp.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "engine/fast_nodes_attn5.hpp"
#include "kernels/fast_nodes_attn5.cuh"

namespace mx {

// One launch of the kernel. A CTA can need more shared memory than the default limit of a kernel, so the limit
// of the kernel is set before its first launch.
template <int RT, int NBA, int NBV>
inline void attn5_launch(const mxn::FastAttn5Args& p) {
    static bool limit_set = false;
    const int smem = attn5_smem(RT, NBA, NBV);
    if (!limit_set) {
        if (cudaFuncSetAttribute(mxn::k_fast_attn5<RT, NBA, NBV>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
            throw std::runtime_error("attn5_launch: shared memory limit of the kernel");
        limit_set = true;
    }
    const dim3 grid(static_cast<unsigned>(p.a.KH), static_cast<unsigned>(attn5_blocks(p.a.pos0, p.rows, RT)));
    mxn::k_fast_attn5<RT, NBA, NBV><<<grid, 96 * RT, static_cast<size_t>(smem)>>>(p);
}

// One layer application of a local layer on the kernel shape `shape` (0 .. 3: mx::attn5_rt, mx::attn5_nba,
// mx::attn5_nbv). The output does not depend on the shape. Returns the number of launches (1).
inline int attn5_run(const mxn::FastAttn5Args& p, int shape) {
    if (shape == 0) attn5_launch<6, 6, 2>(p);
    else if (shape == 3) attn5_launch<6, 6, 3>(p);
    else if (shape == 1) attn5_launch<3, 2, 1>(p);
    else attn5_launch<2, 2, 1>(p);
    return 1;
}

}  // namespace mx
