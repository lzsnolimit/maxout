# Hardware-peak probes: RTX PRO 6000 Blackwell 96 GB (`sm_120`), Linux

Status 2026-12-09: **written, not compiled with nvcc, not run on a card.** No number in this file is a measured peak of this card. Labels: [M] measured, [C] computed, [E] estimate, [H] hypothesis.

The probes follow `hardware-limit-optimization/references/hardware-peaks.md`: one small synthetic probe for each resource that can bound a node, the conditions with each number, and a second method for trust (rule 10).

## Use

```bash
./build.sh                 # compiles each probe; prints toolkit and driver; bin/build.log, bin/build.jsonl
./run_all.sh               # runs each probe with a hard timeout; refuses when the GPU is in use
./run_all.sh --quick       # short clock runs, fewer repeats, 1 GiB storage file
./run_all.sh --only 'p_tc' # only the probes whose name matches the regular expression
./run_all.sh --force       # runs on a GPU in use; the results are disturbed
```

Results: `results/<UTC timestamp>/<probe>.jsonl` (one JSON object per line), `run_status.jsonl` (exit code, seconds, GPU load before and after each probe), `summary.md` (one table). Copy the directory off the VM before the session ends.

"GPU in use" means: a compute process is listed, or more than `PROBE_BUSY_MEM_MIB` (1024) MiB is in use, or the utilisation is above `PROBE_BUSY_UTIL` (5) %. In a container `nvidia-smi` cannot list the processes of other containers; for this reason the memory and the utilisation are also checked.

Full run time: about 15 to 20 minutes [E]. Largest device-memory use: `p_memfree` fills the whole card for a short time; `p_mem_bw` uses 9 GiB. `p_hostlink` uses 2 GiB of host memory. `p_storage.py` writes a 4 GiB file and deletes it.

## Files

| File | Binary or command | Measures |
|---|---|---|
| `probe_common.h` | (header) | JSON lines, NVML state by `dlopen`, timing with events, warm-up load, SM clock sample |
| `mma_variants.h` | (header) | one tensor-core instruction form for each `-DTC_VARIANT` |
| `p_mem_bw.cu` | `p_mem_bw` | device-memory read, write, copy; L2 size sweep; scattered expert-like reads |
| `p_tc_peak.cu` | `p_tc_<variant>` | tensor-core peak of one instruction form, registers only |
| `p_arith.cu` | `p_arith` | FP32 FMA peak; nibble-unpack rate |
| `p_overlap.cu` | `p_overlap_bf16`, `p_overlap_nvf4` | tensor instructions with memory loads or with integer unpack |
| `p_dispatch.cu` | `p_dispatch` | launch cost: direct, CUDA graph, synchronize round trip |
| `p_clock.cu` | `p_clock ramp\|duty\|sustain` | clock after idle, at a low duty cycle, under 3 minutes of load |
| `p_memfree.cu` | `p_memfree` | meaning of the free-memory numbers; largest and total allocation |
| `p_hostlink.cu` | `p_hostlink` | pinned and pageable host <-> device copy |
| `p_storage.py` | `python3 p_storage.py <dir>` | sequential write and read of a 4 GiB file |
| `lib_torch.py` | `python3 lib_torch.py` | second method: bandwidth and BF16 / FP16 GEMM through PyTorch |
| `lib_cublaslt.cu` | `lib_cublaslt` | second method: BF16, FP8 and FP4 matmul through cuBLASLt |
| `summarize.py` | `python3 summarize.py <results dir>` | the summary table |

## Conditions in each result line

- `pre`, `during`, `post`: NVML state (graphics clock MHz, temperature, power, power limit, utilisation, device-wide memory used, number of compute processes). `pre` is read before the warm-up. `during` is read while the queued work runs; it is valid only when the queue is longer than the NVML call. `post` is read straight after the synchronize. Inside one process `pre` shows the load of the probe's own last measurement: use `run_status.jsonl` to see if another user disturbed a probe.
- `sm_clock_mhz`: one thread counts `clock64()` cycles against the `%globaltimer` register for 2 ms, in a kernel queued straight after the timed repeats. Formula: `MHz = 1000 * cycles / ns`. [H] `clock64()` counts SM clock cycles on this card (it did on the RTX 4060 Ti of this repository). The NVML clock in `during` is the second method.
- `blocks`, `threads_per_block`, `warps_per_block`, `warps_total`, `reps`, `t_ms_min/median/max`, and `min`, `median`, `max` in the unit of `unit`.
- Warm-up: before each measurement every SM runs a register-only load for `PROBE_WARM_MS` (800) ms, and the timed launches follow with no host gap (pitfall M17). If `p_clock ramp` shows a ramp longer than 800 ms, set `PROBE_WARM_MS` higher and run again.
- The first line of each binary is `result: "device"` (name, compute capability, SM count, memory, L2 size from the device properties, shared memory and registers per SM, maximum threads per SM, runtime and driver API version, build `-arch`).

## What each probe measures, with its formula

GB = 1e9 bytes. TFLOPS = 1e12 floating-point operations per second; one multiply-accumulate = 2 operations.

### `p_mem_bw` (probe `mem_bw`)

| Result name | Meaning | Formula |
|---|---|---|
| `read_w<W>_b<blocks>_t<threads>` | read-only stream of a 4 GiB buffer (`PROBE_BUF_GIB`), W = 4, 8, 16, 32 bytes per thread per iteration; blocks = SM count x 2, 8, 32; threads = 64, 256, 1024 | `GB/s = n_elems * W / s / 1e9`, `n_elems = floor(buffer_bytes / W)` |
| `write_w16` | stream write, 16 bytes per thread | `GB/s = n16 * 16 / s / 1e9` |
| `copy_w16` | stream copy | `median` = payload `n16 * 16 / s / 1e9`; `bus_gbps_median = 2 * payload` (one read + one write) |
| `l2_<MiB>mib` | the first 1..1024 MiB of the buffer, read `passes` times in one launch | `GB/s = passes * n16 * 16 / s / 1e9` |
| `l2_summary` | the curve; `l2_rate_gbps_best`; the largest size that keeps 80 % of the best rate | read the L2 size from the knee of the curve; compare with `l2_cache_bytes` |
| `gather_<N>piece(s)` | scattered reads: 512 "experts" (`PROBE_GATHER_EXPERTS`) chosen without repeat from an 8 GiB code buffer; each lane loads a 16-byte piece of nibble-packed codes and the 2 scale bytes of these 32 values (1 byte per 16 values) from a second array. N = separate row streams that one load instruction of a warp touches (1, 4 or 8) | `bytes = experts * rows * (K/2 + K/16)`; rows = 2304, K = 2048 by default |
| `gather_codes_only_*` | the same without the scale array | `bytes = experts * rows * K/2` |

W = 32 is two 16-byte loads side by side: PTX has no load wider than 128 bits. Element `i` is read by thread `i mod total_threads`, so one warp reads `32 * W` bytes in a row. The expert shape (rows, K) is a parameter, not a fact of the model: set `PROBE_GATHER_ROWS` and `PROBE_GATHER_K` to the real expert shape when it is known.

### `p_tc_<variant>` (probe `tc_peak`)

| Result name | Meaning |
|---|---|
| `<variant>_w<N>` | N warps per SM on every SM, N = 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32 (one block per SM), 48 and 64 (two blocks per SM) |
| `<variant>_blocks<B>_w8` | B blocks of 8 warps: 1, 2, SM/4, SM/2, SM (scaling over the SMs) |
| `peak_<variant>` | the best median of the warp sweep and its warp count |

Formula:

```
mma_total = blocks * warps_per_block * iters * 4 chains
MAC       = mma_total * 16 * 8 * K          (shape m16n8kK: M * N * K multiply-accumulates)
FLOP      = 2 * MAC
TFLOPS    = FLOP / seconds / 1e12
cycles_per_mma_per_sm = sm_clock_hz * min(blocks, SM count) / (mma_total / seconds)
```

`flop_per_mma` is in each line: 4,096 for K = 16, 8,192 for K = 32, 16,384 for K = 64 [C]. To find a factor-2 error, compute `mma_per_s_median * 16 * 8 * K * 2` by hand and compare with `median`. The FP4 and FP8 forms count every multiply-accumulate as 2 operations, the same as BF16, so "TFLOPS" of different types compare element for element.

| Binary | `variant` | Instruction (form 1) | K | Needs |
|---|---|---|---|---|
| `p_tc_bf16` | `bf16` | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` | 16 | sm_80+ |
| `p_tc_f16` | `f16` | `...m16n8k16.row.col.f32.f16.f16.f32` | 16 | sm_80+ |
| `p_tc_s8` | `s8` | `...m16n8k32.row.col.s32.s8.s8.s32` | 32 | sm_80+ |
| `p_tc_e4m3` | `e4m3` | `...m16n8k32.row.col.f32.e4m3.e4m3.f32` | 32 | sm_89+ |
| `p_tc_f8f6f4_e4m3` | `f8f6f4_e4m3` | `...kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32` | 32 | sm_120a |
| `p_tc_f8f6f4_e2m1` | `f8f6f4_e2m1` | `...kind::f8f6f4.m16n8k32.row.col.f32.e2m1.e2m1.f32` (one 4-bit value in each 8-bit container) | 32 | sm_120a |
| `p_tc_mxf8` | `mxf8_e4m3_ue8m0` | `...kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0` (MXFP8: one E8M0 scale per 32 values) | 32 | sm_120a |
| `p_tc_nvf4` | `nvf4_e2m1_ue4m3` | `...kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` (NVFP4: packed nibbles, one UE4M3 scale per 16 values) | 64 | sm_120a |
| `p_tc_mxf4` | `mxf4_e2m1_ue8m0` | `...kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0` (MXFP4: one E8M0 scale per 32 values) | 64 | sm_120a |

Operand values: finite, mixed signs (for example BF16 pairs (-1, 1) x (1, 0.5)); the accumulators stay finite for the run length. All lanes hold the same operand registers. [H] The rate does not depend on the operand values.

Occupancy: one block per SM is the scheduler's usual placement, but the SM of a block cannot be read: `sms_used_assumed` is [H]. A point with `fits_max_threads_per_sm: 0` is above the device limit of threads per SM; it runs in waves and is not a real "N warps per SM" point (on earlier architectures the limit is 1,536 threads = 48 warps [E for this card; the `device` line prints it]). The 48 and 64 points also need at most `65536 / (2 * threads_per_block)` registers per thread; the register count of `tc_kernel` is in `bin/build.log` (`-Xptxas -v`).

### `p_arith` (probe `arith`)

| Result name | Formula |
|---|---|
| `fma_w<N>` (N = 1..64 warps per SM), `peak_fma` | `TFLOPS = blocks * threads * iters * 8 chains * 2 / s / 1e12` |
| `nib_mask_w<N>`, `peak_nib_mask` | shift + mask + add of the 8 nibbles of a 32-bit word: `nibbles = blocks * threads * iters * 8`; unit 1e12 nibbles/s; `packed_gbps = nibbles/s / 2 / 1e9` |
| `nib_lut_w<N>`, `peak_nib_lut` | the same + E2M1 magnitude from a 64-bit in-register table + sign |

The machine instructions for each nibble are the compiler's choice. The result is the rate of this source pattern, not a cycle count per instruction.

### `p_overlap_<bf16|nvf4>` (probe `overlap`)

Result `ov_<mem|int>_<samewarp|otherwarp>_w<8|32>_r<1|4>`: the same kernel body runs with the tensor work alone (`t_tc_ms`), the other work alone (`t_other_ms`) and both (`t_both_ms`), with the same iteration count.

```
overlap       = (t_tc + t_other - t_both) / min(t_tc, t_other)   1 = full overlap, 0 = the times add
both_over_max = t_both / max(t_tc, t_other)                      1 = the floor is max(compute, other)
both_over_sum = t_both / (t_tc + t_other)                        1 = the floor is the sum
mma_total     = blocks * tc_warps_per_block * iters * 2 * r
other_units   = blocks * other_warps_per_block * 32 * ceil(iters / other_every_iters) * (16 bytes | 8 nibbles)
```

`samewarp`: every warp does both kinds in one loop. `otherwarp`: even warps do the tensor work, odd warps the other work (`tc_warps = other_warps = warps / 2`). `other_every_iters` is chosen by the probe so that the two alone-times are of the same order. One run is a hypothesis (hardware-peaks rule 5): test again at the occupancy of the node that depends on it.

### `p_dispatch` (probe `dispatch`)

`us_per_launch = wall time (first launch call .. end of synchronize) * 1e6 / N`, N = 1000 (`PROBE_LAUNCHES`); min / median / max over 20 rounds; `enqueue_us_median` = the launch calls only.

| Result name | Meaning |
|---|---|
| `direct_empty`, `direct_tiny` | N direct launches, then one synchronize. `tiny` = 9 blocks x 256 threads, one multiply-add per element |
| `graph_empty`, `graph_tiny` | the same N launches as one pre-recorded CUDA graph |
| `graph1_empty` | a 1-node graph launched N times (cost of one `cudaGraphLaunch`) |
| `sync_roundtrip_empty`, `sync_roundtrip_tiny` | one launch + `cudaStreamSynchronize`, each round trip timed; `p99_us` |
| `sync_idle` | `cudaStreamSynchronize` on an idle stream |

### `p_clock` (probe `clock`)

| Result name | Meaning |
|---|---|
| `ramp_idle_0.1s`, `ramp_idle_0.5s`, `ramp_idle_2s`, `ramp_idle_5s` | 500 fixed-work kernels (about 2 ms each at the warm clock) back to back after the idle time. `first_kernel_mhz`, `final_mhz`, `ms_to_97pct_clock`, `lost_ms = sum(max(0, kernel_ms - final_kernel_ms))`, `mhz_series` against `start_ms_series` |
| `duty_2ms` .. `duty_100ms` | one 1 ms kernel every 2, 5, 10, 20, 50, 100 ms for `PROBE_DUTY_S` (4) s. `mhz_first`, `mhz_last`, `slowdown_last_over_first` |
| `sustain_sample` | one line per about 1 s of BF16 tensor load on 32 warps per SM: SM clock, TFLOPS, NVML state during the load |
| `sustain_summary` | `PROBE_SUSTAIN_S` (180) s: clock min / median / max, `tflops_first_10s`, `tflops_last_30s`, `temp_c_max`, `power_w_median`, `power_w_max`, `power_limit_w` |

Clock formula: `MHz = 1000 * (clock64 end - clock64 start) / (globaltimer ns)`, read inside each kernel by thread 0 of block 0. Sustained rate: `TFLOPS = blocks * warps * iters * 2 chains * 4096 / kernel seconds / 1e12`.

### `p_memfree` (probe `memfree`)

| Result name | Meaning |
|---|---|
| `meminfo_start`, `meminfo_end` | `cudaMemGetInfo` free and total; NVML used and total |
| `known_alloc` | 1 GiB allocated and filled: `delta_memgetinfo_mib = (free_before - free_after) / 2^20`, `delta_nvml_mib = used_after - used_before`. Both near 1024 = a device-wide view |
| `largest_single_alloc` | binary search, 64 MiB resolution; `free_minus_largest_mib` |
| `total_allocatable` | 1 GiB blocks until one fails, then 64 MiB blocks, all filled: `total_allocatable_gib = (n_1gib * 2^30 + n_64mib * 2^26) / 2^30` |

Run it on a clean device (first in `run_all.sh`). To see what another process holds, run it again while the engine is loaded.

### `p_hostlink` (probe `hostlink`)

`<h2d|d2h>_<pinned|pageable>_<1|4|16|64|256|1024>mib`: `GB/s = bytes / wall seconds of one synchronous cudaMemcpy / 1e9`. `pcie_link`: generation and width from `nvidia-smi`.

### `p_storage.py` (probe `storage`)

`seq_write` (`GB/s = file bytes / s / 1e9`, fsync in the time; `gbps_before_fsync` without it), `seq_read_cold` (after a cache drop; `cache_dropped` says if the drop worked), `seq_read_warm`, `disk` (device, file system, free space of the directory). Default directory: the results directory. Give the model directory as the argument to test the disk that holds the weights.

### `lib_torch.py` (probe `torch`), second method

| Result name | Formula |
|---|---|
| `read_sum_f32`, `read_count_nonzero_u8` | `GB/s = tensor bytes * inner / s / 1e9` (4 GiB tensor) |
| `copy_f32` | payload; `bus_gbps_median = 2 * payload` |
| `write_fill_f32` | `GB/s = tensor bytes * inner / s / 1e9` |
| `gemm_<bf16|f16>_m<M>_k<K>`, `peak_gemm_<type>` | `C[M, K] = A[M, K] @ W[K, K]`: `TFLOPS = 2 * M * K * K * inner / s / 1e12`; M = 1, 8, 16, 64, 128, 1024, 8192; K = 2048, 4096, 8192 |

### `lib_cublaslt` (probe `cublaslt`), second method

`lt_<bf16|fp8|fp4>_m<M>_k<K>`: `D[M, N] = transpose(A[K, M]) * B[K, N]`, N = K, `TFLOPS = 2 * M * N * K * inner / s / 1e12`; M = 16, 64, 128, 1024, 8192. `peak_lt_<type>`. A refused case prints `unsupported_<case>` with the status code. M = 1 and M = 8 are not run: the narrow-type kernels need dimensions that keep 16-byte alignment (cuBLAS manual).

A library result is a lower bound of the hardware peak. If a library result is above a custom probe, the custom probe or its count is wrong (rule 3).

## Hardware table: which result fills which row

| Row of the hardware table | Result | Field |
|---|---|---|
| Device-memory read, per width and grid | `p_mem_bw` `read_w*_b*_t*` | `median` (take the best and say at which shape) |
| Device-memory write / copy | `write_w16`, `copy_w16` | `median`; `bus_gbps_median` |
| L2 size and L2 rate | `l2_summary` | `largest_size_mib_at_80pct_of_best`, `l2_rate_gbps_best` |
| Scattered packed-weight reads | `gather_8pieces`, `gather_4pieces`, `gather_1piece` | `median` |
| BF16 / FP16 / INT8 tensor peak | `peak_bf16`, `peak_f16`, `peak_s8` | `tflops_median_best`, `at_warps_per_sm` |
| FP8 tensor peak | `peak_e4m3`, `peak_f8f6f4_e4m3`, `peak_mxf8_e4m3_ue8m0` | the same |
| FP4 tensor peak | `peak_nvf4_e2m1_ue4m3`, `peak_mxf4_e2m1_ue8m0`, `peak_f8f6f4_e2m1` | the same |
| SM cycles per tensor instruction | `<variant>_w<N>` | `cycles_per_mma_per_sm`, `sm_clock_mhz` |
| FP32 FMA peak | `peak_fma` | `tflops_median_best` |
| Integer unpack rate | `peak_nib_mask`, `peak_nib_lut` | `tnib_per_s_median_best`, `packed_gbps` |
| Overlap model | `ov_*` | `overlap`, `both_over_max` |
| Launch cost | `direct_*`, `graph_*`, `sync_roundtrip_*` | `median` (us) |
| Clock ramp after idle | `ramp_idle_*` | `first_kernel_mhz`, `final_mhz`, `ms_to_97pct_clock`, `lost_ms` |
| Low-utilisation behaviour | `duty_*` | `mhz_last`, `slowdown_last_over_first` |
| Sustained state | `sustain_summary` | `tflops_last_30s`, `median` (MHz), `temp_c_max`, `power_w_max`, `power_limit_w` |
| Memory really free | `known_alloc`, `largest_single_alloc`, `total_allocatable` | `delta_*_mib`, `largest_mib`, `total_allocatable_gib` |
| Host link | `h2d_*`, `d2h_*`, `pcie_link` | `median` |
| Storage | `seq_write`, `seq_read_cold` | `median` |
| Second method, bandwidth | `lib_torch` `read_sum_f32`, `copy_f32` | `median` |
| Second method, tensor peak | `peak_gemm_bf16`, `peak_gemm_f16`, `peak_lt_bf16`, `peak_lt_fp8`, `peak_lt_fp4` | `tflops_median_best` |
| Drift inside the batch | `p_tc_bf16` against `p_tc_bf16_again` | `peak_bf16` of both files |

## How to read the results

1. Read `run_status.jsonl` first. Discard a probe whose status is not `ok`, or whose "before" state shows load or memory of another user (rule 6), and run it again.
2. Check the clock of each line. Compare numbers only inside one batch. A difference of about the ratio of two clock states is a clock state first (pitfall M17): compare `sm_clock_mhz` of the two lines and `cycles_per_mma_per_sm`.
3. A peak is trusted when two methods agree inside the tolerance of the skill: custom probe against library probe, and `p_tc_bf16` against `p_tc_bf16_again`. Until then label it `[M, one method]`.
4. Take the peak with its occupancy (`at_warps_per_sm`). A peak that needs an occupancy that real kernels cannot reach is not the floor of those kernels (rule 4).
5. If a real kernel runs faster than a peak, check the operation count of both (rule 3). Each line holds the raw counts for this.

## FP8 and FP4 tensor-core instructions on sm_120: what was found, and how

Found by reading, on 2026-12-09. Nothing below was compiled or run by the author.

1. The PTX manual ("Warp-level matrix instructions: mma") lists for `mma.sync`: `.kind::f8f6f4` (m16n8k32; A and B types e4m3, e5m2, e3m2, e2m3, e2m1; not block scaled), `.kind::mxf8f6f4.block_scale` with `.scale_vec::1X` and `.ue8m0` (m16n8k32), `.kind::mxf4.block_scale` with `.scale_vec::2X` and `.ue8m0` (m16n8k64), and `.kind::mxf4nvf4.block_scale` with `.scale_vec::2X` or `::4X` and `.ue8m0` or `.ue4m3` (m16n8k64). Its target notes say: ".e3m2, .e2m3 and .e2m1 ... requires sm_120a and is supported on sm_120f from PTX ISA version 8.8" and the same for `.kind`, `.block_scale`, `.scale_vec_size`. `.e4m3` / `.e5m2` without `.kind` need sm_89 or higher. So native FP8 and FP4 block-scaled MMA exist for this card class and are reachable from CUDA C++ through inline PTX. [H until compiled] The build needs `-arch=sm_120a` (or `sm_120f`); plain `sm_120` is expected to fail. CUTLASS turns these paths on from CUDA 12.8.
2. CUTLASS `include/cute/arch/mma_sm120.hpp` holds the same instructions as inline `asm volatile` strings with register constraints `"r"` (A, B, scale data), `"f"` (C, D) and `"h"` (the 16-bit selectors). `mma_variants.h` copies that operand layout.
3. This repository already holds the NVFP4 string (`engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/kernels/ink4060_phase4_kernels.cu`, line 7922, `mma_nvfp4_m16n8k64_sm120`). Its README says: compiled into a fatbin for `sm_120a`, never run on a card.
4. The two sources do not write the qualifiers in the same order. The PTX manual puts `.kind::...` after `.row.col` and writes the scale data without braces; CUTLASS and this repository put `.kind::...` before the shape and write `{%14}`. `MMA_FORM=1` is the CUTLASS order (default), `MMA_FORM=2` is the manual order. `build.sh` tries form 1, then form 2, for each variant on each `-arch`, and writes the form that compiled to `bin/build.jsonl`.
5. `kind::mxf4nvf4` with `scale_vec::4X` and `ue4m3` is the format of the NVFP4 expert weights (packed 4-bit E2M1, one scale byte per 16 values along K). `kind::mxf8f6f4` with `scale_vec::1X` and `ue8m0` is MXFP8 (E4M3, one E8M0 scale per 32 values). Both the A and the B operand must be in the narrow format: an engine that uses these instructions must also hold the activations in FP4 or FP8, which changes the arithmetic against a BF16 activation path. That is a question for the quality rule of the contract, not for these probes.
6. cuBLASLt (manual, "Narrow Precision Data Types Usage"): FP8 (`CUDA_R_8F_E4M3`) matmul needs the "TN" form (A transposed) on compute capability 12.x; FP4 (`CUDA_R_4F_E2M1`) needs the scale mode `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`, TN, compute type 32F, scale type 32F. The manual does not say if the FP4 kernels exist for compute capability 12.0: `lib_cublaslt` reports `unsupported_...` with the status code if not.
7. PyTorch has no FP8 or FP4 matrix product: `lib_torch.py` covers BF16 and FP16 only.

## What is not verified

No CUDA compiler exists on the machine where these files were written. Checks done: `bash -n` on both shell scripts; `python3 -m py_compile` on the three Python files; a syntax and type check of each `.cu` file, device side and host side, with the clang CUDA front end against a stub of the CUDA headers (all `TC_VARIANT` values and both `MMA_FORM` values, `-Wall -Wextra`, no message); `build.sh` and `run_all.sh` run with a fake compiler, a fake `nvidia-smi` and fake probe binaries (arch fall-back, form fall-back, busy refusal, `--force`, `--only`, timeout, summary). That check does not read the real CUDA headers, does not assemble PTX and is not nvcc.

Lines where the author is least sure:

| File, lines | Risk |
|---|---|
| `mma_variants.h` 74-124 (`TC_INS` strings of variants 5..9) | qualifier order and spelling; two forms are given; ptxas decides |
| `mma_variants.h` 144-148, 170-176 | scale operands `{%14}` against `%14`; the `"h"` constraint for the selectors |
| `mma_variants.h` 86-88 (`f8f6f4` with `e2m1`) | accepted by the manual; the place of the 4 bits in the 8-bit container is not known (the rate does not need it) |
| `mma_variants.h` 122-124 | form 1 uses `kind::mxf4nvf4` + `scale_vec::2X`, form 2 uses `kind::mxf4`: not the same instruction name, the same format |
| `probe_common.h` 232 | `mov.u64 %0, %%globaltimer;` (resolution of the timer on this card not known) |
| `probe_common.h` 241-248 | `clock64()` as an SM cycle counter [H] |
| `probe_common.h` 95-106, 134 | NVML symbols loaded by name; `nvmlDeviceGetComputeRunningProcesses_v3` with a null buffer (return code 7 = size too small); NVML index 0 taken as CUDA device 0 |
| `p_dispatch.cu` 66 | `cudaGraphInstantiate(&exec, graph, 0)`: the 3-argument signature of CUDA 12 and later |
| `p_mem_bw.cu` 42, 101 | kernel templates launched inside a lambda in a function template; `__ldg` overloads for `uint4`, `unsigned long long`, `unsigned short` |
| `p_mem_bw.cu` 38-44 | the `passes` loop must not be folded by the compiler; an absurd `l2_*` rate (far above the read rate of a small buffer on any card) means it was folded |
| `lib_cublaslt.cu` 41, 61-76, 128-130 | cuBLASLt attribute names, FP4 types, size and layout of the scale tiles (all scale bytes are the same value, so only the size matters) |
| `build.sh` 49-51, 65 | `-arch=sm_120a` / `sm_120f` names; `-Xptxas -v`; link order of `-lcublasLt` |
| `run_all.sh` 58, `lib_torch.py` 36 | `nvidia-smi` field names `clocks.current.sm`, `clocks.current.graphics` (a failure gives `na`, the run continues) |

Other limits:

- The placement of one block on each SM is [H]. If the block-count sweep (`<variant>_blocks<B>_w8`) is not linear in B up to the SM count, the placement is not what the probe assumes.
- SM partitions (4 static partitions per SM on the RTX 4060 Ti) are [H] for this card. The warp sweep 1..8 in steps of 1 shows it: a rate that follows `ceil(N / 4)` is a sign of 4 partitions.
- `sustain` loads the tensor cores only. A mixed load (memory + tensor) can draw more power; if the engine later shows a lower clock under load than `sustain_summary`, measure again with the engine.
- `pre` / `post` utilisation numbers come from the driver's own average; they show a disturbance only between probes (`run_status.jsonl`), not inside one.
- The gather probe models the access pattern (16-byte code pieces + scale bytes from a second array, 1 to 8 row streams per warp load), not the real expert layout of the checkpoint.
- Rates of `p_storage.py` on a VM disk change with the provider's burst limits; one run is one sample.
- Second run in the same batch (`p_tc_bf16_again`) is a drift check, not an independent method.
