// mma_variants.h - one tensor-core (mma.sync) instruction form per build, selected by -DTC_VARIANT=<n>.
// build.sh compiles one binary per variant, so a form that this toolkit or this target refuses
// does not block the other forms.
//
// Sources of the instruction strings (read 2026-12-09, not compiled on the author's machine):
//   [P] PTX ISA manual, "Warp-level matrix instructions: mma" (syntax, examples, target notes).
//   [K] CUTLASS include/cute/arch/mma_sm120.hpp (strings that a public library compiles for sm_120a).
//   [R] this repository, engines/nvidia-rtx4060ti-win-cuda/.../ink4060_phase4_kernels.cu line 7922
//       (compiled into a fatbin for sm_120a; never run on a card).
// [P] writes ".kind::" after ".row.col"; [K] and [R] write it before the shape. MMA_FORM selects:
//   MMA_FORM=1 (default): order of [K]/[R], scale data in braces  "{%14}, {%15, %16}"
//   MMA_FORM=2          : order of [P],     scale data bare        "%14, {%15, %16}"
// Target notes of [P]: .e2m1 and .kind / .block_scale need sm_120a (sm_120f from PTX ISA 8.8).
// Plain "-arch=sm_120" is expected to fail for variants 5..9; build.sh tries sm_120a, sm_120f, sm_120.
#pragma once
#include <cstdint>

#define TCV_BF16 1         // m16n8k16 bf16 x bf16 -> f32            (sm_80+)
#define TCV_F16 2          // m16n8k16 f16 x f16 -> f32              (sm_80+)
#define TCV_S8 3           // m16n8k32 s8 x s8 -> s32                (sm_80+)
#define TCV_E4M3 4         // m16n8k32 e4m3 x e4m3 -> f32, no .kind  (sm_89+ form)
#define TCV_F8F6F4_E4M3 5  // kind::f8f6f4 m16n8k32 e4m3             (sm_120a)
#define TCV_F8F6F4_E2M1 6  // kind::f8f6f4 m16n8k32 e2m1, one 4-bit value in each 8-bit container (sm_120a)
#define TCV_MXF8_E4M3 7    // kind::mxf8f6f4 block_scale 1X m16n8k32 e4m3 + ue8m0 scale per 32 = MXFP8 (sm_120a)
#define TCV_NVF4_4X 8      // kind::mxf4nvf4 block_scale 4X m16n8k64 e2m1 + ue4m3 scale per 16 = NVFP4 (sm_120a)
#define TCV_MXF4_2X 9      // kind::mxf4nvf4 block_scale 2X m16n8k64 e2m1 + ue8m0 scale per 32 = MXFP4 (sm_120a)

#ifndef TC_VARIANT
#define TC_VARIANT TCV_BF16
#endif
#ifndef MMA_FORM
#define MMA_FORM 1
#endif

// TC_K: the k of the shape. One instruction = 16 x 8 x TC_K multiply-accumulates.
// TC_FRAG_*: operand bit patterns (finite values with mixed signs; see README "operand values").
#if TC_VARIANT == TCV_BF16
#define TC_NAME "bf16"
#define TC_K 16
#define TC_SCALED 0
#define TC_INS "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
#define TC_FRAG_A 0x3F80BF80u  // bf16 pair (-1.0, 1.0)
#define TC_FRAG_B 0x3F003F80u  // bf16 pair (1.0, 0.5)
#define TC_FRAG_S 0u
#elif TC_VARIANT == TCV_F16
#define TC_NAME "f16"
#define TC_K 16
#define TC_SCALED 0
#define TC_INS "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
#define TC_FRAG_A 0x3C00BC00u  // f16 pair (-1.0, 1.0)
#define TC_FRAG_B 0x38003C00u  // f16 pair (1.0, 0.5)
#define TC_FRAG_S 0u
#elif TC_VARIANT == TCV_S8
#define TC_NAME "s8"
#define TC_K 32
#define TC_SCALED 0
#define TC_INS "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
#define TC_FRAG_A 0x01FF02FEu
#define TC_FRAG_B 0x03010201u
#define TC_FRAG_S 0u
#elif TC_VARIANT == TCV_E4M3
#define TC_NAME "e4m3"
#define TC_K 32
#define TC_SCALED 0
#define TC_INS "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"
#define TC_FRAG_A 0x38B838B8u  // e4m3 (-1.0, 1.0, -1.0, 1.0)
#define TC_FRAG_B 0x30383038u  // e4m3 (1.0, 0.5, 1.0, 0.5)
#define TC_FRAG_S 0u
#elif TC_VARIANT == TCV_F8F6F4_E4M3
#define TC_NAME "f8f6f4_e4m3"
#define TC_K 32
#define TC_SCALED 0
#if MMA_FORM == 1
#define TC_INS "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32"
#else
#define TC_INS "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e4m3.f32"
#endif
#define TC_FRAG_A 0x38B838B8u
#define TC_FRAG_B 0x30383038u
#define TC_FRAG_S 0u
#elif TC_VARIANT == TCV_F8F6F4_E2M1
#define TC_NAME "f8f6f4_e2m1"
#define TC_K 32
#define TC_SCALED 0
#if MMA_FORM == 1
#define TC_INS "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e2m1.e2m1.f32"
#else
#define TC_INS "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e2m1.e2m1.f32"
#endif
#define TC_FRAG_A 0x0A020A02u  // bit position of the 4-bit value in its container: not verified
#define TC_FRAG_B 0x01020102u
#define TC_FRAG_S 0u
#elif TC_VARIANT == TCV_MXF8_E4M3
#define TC_NAME "mxf8_e4m3_ue8m0"
#define TC_K 32
#define TC_SCALED 1
#if MMA_FORM == 1
#define TC_INS "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0"
#else
#define TC_INS "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0"
#endif
#define TC_FRAG_A 0x38B838B8u
#define TC_FRAG_B 0x30383038u
#define TC_FRAG_S 0x7F7F7F7Fu  // ue8m0 2^(127-127) = 1.0
#elif TC_VARIANT == TCV_NVF4_4X
#define TC_NAME "nvf4_e2m1_ue4m3"
#define TC_K 64
#define TC_SCALED 1
#if MMA_FORM == 1
#define TC_INS "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"
#else
#define TC_INS "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3"
#endif
#define TC_FRAG_A 0xA2A2A2A2u  // e2m1 nibbles (1.0, -1.0, ...)
#define TC_FRAG_B 0x12121212u  // e2m1 nibbles (1.0, 0.5, ...)
#define TC_FRAG_S 0x38383838u  // ue4m3 1.0 in each of the 4 scale bytes
#elif TC_VARIANT == TCV_MXF4_2X
#define TC_NAME "mxf4_e2m1_ue8m0"
#define TC_K 64
#define TC_SCALED 1
#if MMA_FORM == 1
#define TC_INS "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0"
#else
#define TC_INS "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0"
#endif
#define TC_FRAG_A 0xA2A2A2A2u
#define TC_FRAG_B 0x12121212u
#define TC_FRAG_S 0x7F7F7F7Fu
#else
#error "unknown TC_VARIANT"
#endif

#if TC_VARIANT == TCV_S8
typedef int acc_t;
#define ACC_O "=r"
#define ACC_I "r"
#else
typedef float acc_t;
#define ACC_O "=f"
#define ACC_I "f"
#endif

#if MMA_FORM == 1
#define TC_SFA "{%14}"
#define TC_SFB "{%17}"
#else
#define TC_SFA "%14"
#define TC_SFB "%17"
#endif

// multiply-accumulates of one instruction, and FLOP count (1 multiply + 1 add each)
#define TC_MAC_PER_MMA (16.0 * 8.0 * TC_K)
#define TC_FLOP_PER_MMA (2.0 * TC_MAC_PER_MMA)

// c = a x b + c on registers only. All 32 lanes of the warp must execute it.
__device__ __forceinline__ void mma1(acc_t& c0, acc_t& c1, acc_t& c2, acc_t& c3,
                                     unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                     unsigned b0, unsigned b1, unsigned sfa, unsigned sfb) {
#if TC_SCALED == 0
    (void)sfa;
    (void)sfb;
    asm volatile(TC_INS " {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                 : ACC_O(c0), ACC_O(c1), ACC_O(c2), ACC_O(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   ACC_I(c0), ACC_I(c1), ACC_I(c2), ACC_I(c3));
#else
    // selectors {byte-id, thread-id}: {0, 0} for A and B. For a rate measurement the choice of
    // the scale element has no effect on the work.
    const uint16_t bid = 0;
    const uint16_t tid = 0;
    asm volatile(TC_INS " {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
                 TC_SFA ", {%15, %16}, " TC_SFB ", {%18, %19};\n"
                 : ACC_O(c0), ACC_O(c1), ACC_O(c2), ACC_O(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   ACC_I(c0), ACC_I(c1), ACC_I(c2), ACC_I(c3),
                   "r"(sfa), "h"(bid), "h"(tid), "r"(sfb), "h"(bid), "h"(tid));
#endif
}
