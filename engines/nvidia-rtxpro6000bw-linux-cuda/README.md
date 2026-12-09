# NVIDIA RTX PRO 6000 Blackwell Server Edition 96 GB (Linux, `sm_120`, CUDA)

Measured hardware handbook for one **NVIDIA RTX PRO 6000 Blackwell Server Edition** (97,887 MiB, 188 SMs, compute capability 12.0) on Linux. All values below were measured on 2026-12-09 on a Colab G4 VM (AMD EPYC 9B45, 48 logical CPUs, 176 GiB RAM, driver 580.82.07, CUDA toolkit 13.0.88) with the programs in [`inkling2-mini/probes/`](inkling2-mini/probes/README.md). One run of the probe set; each value is the median of the repeats inside that run. Labels: [M] measured, [C] computed, [E] estimate, [H] hypothesis.

## Models on this hardware

| Model engine | State |
| :--- | :--- |
| [`inkling2-mini`](inkling2-mini/CONTRACT.md) | Contract, hardware peaks, baselines of the generic engines and node table are done. The engine itself is not written yet. |

## 1. Measured peaks

| Resource | Peak | Probe and conditions | Second method |
| :--- | :--- | :--- | :--- |
| SM count, clock | 188 SMs; 2,430 MHz in every state [M] | `p_tc_*` device line; `p_clock` | `nvidia-smi` shows 2,422..2,430 MHz under load |
| Device memory, read | 1,535..1,538 GB/s [M] | `p_mem_bw`, 8 GiB buffer, loads of 16 or 32 B per thread, 1,504 or more blocks | PyTorch sum of a large FP32 tensor: 1,530 GB/s [M]. Agreement 0.5 % |
| Device memory, read with narrow loads | 4 B per thread: 270 GB/s with 376 blocks x 64 threads, 1,455 GB/s with 1,024 threads per block [M] | `p_mem_bw` | none |
| Device memory, gather of 8 pieces per thread (packed 4-bit values and scales) | 1,065 GB/s; 4 pieces: 1,506 GB/s [M] | `p_mem_bw gather_*` | none |
| Device memory, write; copy | 1,500 GB/s; 723 GB/s of payload [M] | `p_mem_bw` | PyTorch fill 1,527 GB/s; copy 730 GB/s [M] |
| L2 cache | 128 MiB by the device property [M]. Read rate 30,000..37,800 GB/s for buffers of 8..32 MiB, 6,000..7,000 GB/s for 64..128 MiB, 1,860 GB/s at 256 MiB [M] | `p_mem_bw l2_*` | none |
| Tensor core, BF16 and FP16 (`m16n8k16`, FP32 accumulate) | 467.6 TFLOPS with 8 or more warps per SM (2.487 per SM) [M] | `p_tc_bf16`, registers only; repeated at the end of the run: 467.6 | cuBLASLt 8192 x 8192 x 8192: 447.3; PyTorch: 407.7 [M]. The library values contain memory traffic |
| Tensor core, FP8 E4M3 (`m16n8k32`), with and without block scale (MXFP8) | 935.2 TFLOPS [M] | `p_tc_e4m3`, `p_tc_f8f6f4_e4m3`, `p_tc_mxf8` | cuBLASLt FP8: 892.3 [M] |
| Tensor core, FP4 E2M1 block-scaled (`m16n8k64`, NVFP4 and MXFP4) | 1,870 TFLOPS [M] | `p_tc_nvf4`, `p_tc_mxf4` | cuBLASLt FP4: 1,586 [M] |
| Tensor core, FP4 E2M1 without block scale (`kind::f8f6f4`, `m16n8k32`) | 935.2 TFLOPS [M] | `p_tc_f8f6f4_e2m1` | none |
| Tensor core, INT8 | 935.2 TFLOPS [M] | `p_tc_s8` | none |
| FP32 FMA | 106.8 TFLOPS with 8 or more warps per SM [M] | `p_arith fma_*` | none |
| 4-bit unpack | 12.6e12 values/s with shift and mask; 4.6e12 with a table [M] | `p_arith nib_*` | none |
| Kernel launch | 0.45 us (empty kernel as a node of a recorded graph), 0.83 us (small real kernel in a graph), 1.8..2.1 us (direct launch) [M] | `p_dispatch` | none |
| Synchronise round trip | 8.0 us median (5.9..12.8) [M] | `p_dispatch` | none |
| Memory that one process can allocate | 94.38 GiB (largest single block 96,640 MiB; the free-memory call agrees with a known allocation to 1 MiB) [M] | `p_memfree` | the generic engine reports 94.24 of 94.97 GiB free at start [M] |
| Host link | 56.9 GB/s pinned in each direction at 64 MiB and more; 20.7 GB/s pageable at 1 MiB [M] | `p_hostlink` | none |
| Storage of the VM (overlay disk) | read 3.4 GB/s; write 0.33 GB/s with sync (1.7 GB/s before sync) [M] | `p_storage.py`, 4 GiB file | none |
| Power and temperature | 248 W and 55 C after 180 s of tensor-core load; limit 600 W; the clock did not change [M] | `p_clock sustain` | a mixed load can draw more [H] |

## 2. Behaviour found

- **No clock ramp and no low-utilisation slow-down** [M]: work after 0.1 to 5 s of idle, and a 1 ms kernel every 2 to 100 ms, ran at 2,428..2,430 MHz. This is different from the RTX 4060 Ti of this repository.
- **Warp count per SM** [M]: 1, 2, 3 and 4 warps per SM give 23, 47, 70 and 93 % of the tensor-core peak; 5 warps give 63 %; 8 or more warps give the peak. Use 8 or more warps per SM, in a multiple of 4. Status: hypothesis from one run.
- **Overlap of tensor-core work with memory loads or integer work** [M, one run]: with 32 warps per SM and the other work in other warps, the two kinds of work overlap fully (time of both = 1.00 x the longer one). With 8 warps per SM and both kinds in the same warp, the time is 1.2 x the sum. A floor that needs both resources is the maximum of the two only for a kernel with enough warps.
- **Native FP8 and FP4 instructions need `-gencode arch=compute_120a,code=sm_120a`** [M]: with CUDA 13.0, `-arch=sm_120a` assembles for target `sm_120`, and `ptxas` refuses `.kind::mxf4nvf4`, `.kind::mxf8f6f4` and `.block_scale`.
- **Both operands of the FP8 and FP4 instructions are in the narrow format.** A kernel that uses them must also hold the activations in FP8 or FP4. This changes the arithmetic against BF16 activations.
- **Driver and toolkit**: the driver of this VM (580.82.07) supports CUDA 13.0. Code built with a newer toolkit fails when the driver must compile PTX ("the provided PTX was compiled with an unsupported toolchain").

## 3. Not measured

- Peak with operand values other than the fixed test values (the rate is assumed to be independent of the values [H]).
- Read bandwidth with several processes; behaviour near a full memory.
- A second run on another day or another VM of the same type.
