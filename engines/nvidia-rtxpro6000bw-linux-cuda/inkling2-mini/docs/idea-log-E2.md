# Idea log E2: expert GEMM of a prefill chunk

Date: 2026-12-11. Device: RTX PRO 6000 Blackwell, 188 SMs, sm_120, CUDA 13.0. Base: commit 38e9418.

Scope: `kernels/fast_gemm_rowsp.cuh` (new), `src/engine/e2_plan.hpp` (new), `src/engine/e2_path.cuh` (new),
`cmake/e2.cmake` (new), `tests/cpp/test_e2_emu.cpp` and `tests/cpp/test_e2_card.cpp` (new), hook blocks with the
mark "E2 hook" in `src/engine/fast_path.cuh` (3), `src/engine/ref_engine.cu` (1 line) and `CMakeLists.txt` (1 line).
Switch: `MX_E2=0` gives the present path; default on. `MX_REF=1` is the reference path.

Labels: [M] measured (source named), [C] computed from measured values or counted from source, [E] estimate,
[H] hypothesis, [F] fact read from source.

STATE: BUILT, NOT MEASURED. No card job ran in this node. Each time of the new kernel below is a prediction. The
card script of the node (kept with the node result, outside the repository) gives the bits and the times.

## 1. Where the time of the node goes (before this node)

One layer application at a chunk of 2,048 rows: 16,384 GEMM rows, 128 experts; gate/up N = 2,304, K = 2,304; down
N = 2,304, K = 1,152. In situ: 53.7 + 28.2 = 81.9 ms for a chunk [M, idea-log-P1 section 22].

| Question | Answer |
|---|---|
| Launches of a layer | ONE gate/up launch and ONE down launch for all experts (tile list with the expert of each row tile), plus SwiGLU and the combine launch: 4 for each layer, 192 for each chunk [F, M]. This is the launch structure of the rival. |
| Rate of the kernel that runs | NVFP4 (44 applications): `k_nvr` r4w8c2k64ps: 1,040.4 us gate/up and 530.5 us down = 35.8 % and 35.1 % of the BF16 tensor-core peak; 44 % at 8,192 chunk rows. MXFP8 (4 applications): `k_gemm2` big2yk128: 1,271 and 695 us = 29 % and 27 % [M, idea-log-P1]. The 16-row kernels do not run at this chunk size. |
| Decode of the 4-bit weights | Table reads 20.8 % (2,048 chunk rows) and 25.0 % (8,192) of the gate/up kernel; loads of the stored bytes and scale codes 23.1 % and 14.4 %; the rest is 172 % and 141 % of the tensor-core floor [M, idea-log-P1 section 17 item 4]. About 30 of the 69 ms of the NVFP4 applications are the weight role [C/E]. |
| Part tiles | At most 1 to 3 ms for a chunk [C from the in-situ and the isolated numbers]. A part tile is the first read of the weights of its expert: tile packing removes nothing. The weight role that is paid MORE than one time for each expert is about 200 of about 304 tile decodes [E, routing of chunks of 256 rows scaled by 8]: bound about 24 ms for a kernel that decodes one time for each expert. No form with 128 registers or less is known (ptxas: 164 to 255 registers for each form with row tiles of 128 rows [M]). |
| Row plan | On the host: 6 synchronous copies for each layer. About 3.4 ms for a chunk in the router node (id copy, sort, 3 map copies) and 1 to 2 ms for the tile lists [C/E]. A device-side plan can remove at most about 5 ms; not built (below the stop value as a single change). |

Floor: 26.8 ms (FLOP at 467.6 TFLOPS; the 29.4 GB of stored weights are 19.2 ms at 1,536 GB/s and can overlap);
46 ms when the bytes do not overlap; 192 launches are 0.4 ms [C].

## 2. What the rival does [F, its GEMM library, files read on 2026-12-11]

- Rows in blocks of one expert, one launch for each layer, packed weights decoded inside the GEMM: as this engine.
- Tile for BF16 activations and 4-bit weights with 96 tokens or more for each expert: one CTA for each SM, block of
  64 to 144 rows x 256 columns x K step 64, warp tile (rows of the block) x 32 columns, up to 96 accumulators for
  each thread (`tune/sm120.py`).
- Decode: the PTX instruction `cvt.rn.bf16x2.e2m1x2` (two BF16 values from one stored byte in one instruction) and
  the block scales on partial sums (`datatype/dequant_native.cuh`, `arith/mainloop_arith.cuh`). This order of
  operations is not that of the reference path of this engine: section 7.
- A register table with the PTX instruction `prmt.b32` (byte permute) for another weight format
  (`datatype/dequant_fused.cuh`). This technique keeps the bits; it is idea 1.

## 3. Idea table

No isolated time exists. "Prediction" = from the measured numbers of `k_nvr`.

| # | Idea | Isolated before -> after | Output identical | Resource cost | Verdict and reason |
|---|---|---|---|---|---|
| 1 | Decode of the NVFP4 operand registers with byte permutes: for each block and lane ONE load of 16 bytes (the table row of the block scale code: low and high bytes of the 8 magnitudes; 8 addresses for each warp load) and 7 `prmt.b32` in place of 4 reads of 2 bytes (32 addresses for each warp read) and about 21 plain instructions; about 15 instructions in place of about 25 [C from source]. Kernel `k_nvp` in the two forms of the engine rule (r4w8c2k64ps, r2w8c2ps) | not measured. Prediction for gate/up at 2,048 chunk rows: 1,040 -> about 930 us (range 885 to 1,033), down 530 -> about 472; 7.5 ms for a chunk (range 0.5 to 10.3) [E, section 4] | by construction and host emulation: each operand register has the 2 BF16 values of `k_nvr` (5.2 million checks; all 256 stored bytes x 256 scale codes x 5 outer scales x 4 lane places); the device is not checked | 512 KiB of device memory for each NVFP4 matrix set, 20.5 MiB for the 40 sets; one table launch pair and one 4-byte copy for each set at its first call | built, default on; the card decides (kill test in section 6) |
| 2 | With the K step of 128 (form r2w8c2ps) a lane keeps only its 2 bytes of each block (3 byte permutes for each 16-byte piece) | registers 134 -> 112 [M, ptxas]; time not measured | as idea 1 (same test) | 0 | built: without it the form has 134 registers and one CTA for each SM |
| 3 | Sign of a value from bit 3 of the stored nibble (one more byte permute and one XOR) in place of table rows with 16 entries | - | only when the table entry of a negative value is the entry of its magnitude with bit 15 changed: checked on the device for each entry of each scale code in use when the table is made; a table that fails is not used | 0 | built. The two NaN codes of E4M3 do not pass on the host (the product with a NaN has no sign rule); the checkpoint has the codes 79..126 [M, idea-log-P1 section 9] |
| 4 | Device-side row plan (sort and tile lists on the device, a fixed grid) | bound about 5 ms for a chunk, probably 2.5 to 4 [C/E] | same kernels, other row order inside an expert must be kept | 0 | not built: below the stop value; it is in the router node |
| 5 | Row tiles of 128 rows (one decode for 128 rows, the rival's tile) | bound about 24 ms for a chunk at one decode for each expert [E]; measured forms of `k_nvr` with row tiles of 128 rows: +16 to +80 % [M, idea-log-P1 idea 29] | yes | 164 to 255 registers: one CTA for each SM | not built: no form with 128 registers or less. Reopen when idea 1 is measured: with a cheap decode the balance of this trade changes, and the rival runs one CTA for each SM with 96 accumulators |
| 6 | Byte-permute decode for the MXFP8 layers (4 applications) and for the 16-row kernels of the rounds | MXFP8: at most about 1.6 ms for a chunk [E]. Rounds: not in the scope of this node | yes | - | not built |

Stop reason: one idea built; the next ideas need its measured time.

## 4. Prediction of idea 1, on measured numbers of the nearest kernel

Nearest kernel: `k_nvr` r4w8c2k64ps (variant 36), 128 registers, 2 CTAs for each SM, 35.8 % of the peak [M].

- Bound: no table read at all: -20.8 % at 2,048 chunk rows, -25.0 % at 8,192 [M, batch c2, form without p and s].
  Scaled to the form with p and s: about -216 us of 1,040 [C/E].
- A register table in this kernel, measured [M, idea 35 of idea-log-P1, variant r4w8c2k64psg, 128 registers]: 2 loads
  of 16 bytes and about 50 plain instructions (select and shift) in place of the 4 reads: 1,040.4 -> 1,242.6 us. So
  2 loads of 16 bytes and about 42 plain instructions cost 418 us against the kernel with no table read.
- Idea 1 against the kernel with no table read: 1 load of 16 bytes and about 6 instructions more. With x = cost of
  one plain instruction and y = cost of one 16-byte row load: 42 x + 2 y = 418. Idea 1 costs 6 x + y = 60 us (y = 0),
  103 us (y = 54 us = one present table read), 209 us (x = 0). Gain = 216 - cost = 7 to 156 us for a gate/up layer,
  middle value 113 us (-11 %); down in proportion (58 us).
- For a chunk of 2,048 rows: 44 x (113 + 58) us = 7.5 ms; range 0.5 to 10.3 ms [E]. The gain is 5 ms or more when a
  16-byte row load costs at most 2.6 x a present table read.
- Not in the model: a byte permute is counted as one plain instruction [H]; the machine code was not read (the
  compile container has no disassembler).
- Registers [M, ptxas of CUDA 13.0.88, container build]: `k_nvp<4,8,2,64>` 122, `k_nvp<2,8,2,128>` 112 (the present
  forms: 128 and 128); no stack frame, no spill. Both keep 2 CTAs for each SM.

## 5. Why the bits stay

1. Tiles, grid, staging of the activations, loads of the stored bytes and scale codes, instruction groups
   (`nvr_groups`), accumulators and output statements are those of `k_nvr<RT, 8, 2, KC, 5>`.
2. A lane has the stored bytes tid and 4 + tid of each block of 8 bytes (16 values). `k_nvr` makes
   b0 = (T[c][n0], T[c][n1]) and b1 = (T[c][n2], T[c][n3]) with the 4 nibbles n0..n3 of these 2 bytes and the table
   of single values T of the expert (row of the block scale code c).
3. `k_nvp`: row R[c] = low bytes and high bytes of T[c][0..7]. A byte permute with the selectors n & 7 gives the low
   bytes and the high bytes of T[c][n & 7]; one more gives 0x80 for each nibble with bit 3; the XOR changes bit 15.
   So each value is T[c][n & 7] ^ (n & 8 ? 0x8000 : 0).
4. T[c][m + 8] == T[c][m] ^ 0x8000 is checked on the device for each m and each code c that the weights of the
   expert use (`k_e2_codes`, `k_make_mag8`). A matrix set with one entry that fails keeps the present kernel
   (counters `tables_bad`, `skip_table`).
5. Only selectors 0..7 reach `prmt.b32` (the copy meaning of the generic form).

Host proof: `tests/cpp/test_e2_emu.cpp` (operands for each stored byte, scale code, lane place; the kernels against
`k_nvr` and the reference kernels in 10 cases with part tiles, K of 1 to 36 K steps, N that is not a multiple of 8;
the table check with a NaN code in use and not in use). Card proof: `tests/cpp/test_e2_card.cpp` (not run yet).

## 6. Kill test (card)

- Isolated (`test_e2_card`, old / new / old, cold weights): at 2,048 chunk rows the new call is 5 % or more faster
  than the faster old pass for gate/up AND down, on the uniform route and on the skewed route.
- In situ (`mx_ref --profile`, MX_E2 off / on / off): the two expert nodes together are 5.0 ms or more faster for a
  chunk of 2,048 rows.
- If one of the two fails: `MX_E2` default off, or the node is removed.

## 7. Ideas outside the quality rule (reported, not built)

- The rival's decode: `cvt.rn.bf16x2.e2m1x2` (and the E4M3 form for the 8-bit layers) with the block scales and the
  outer scale on partial sums. It removes the table and most of the decode instructions: bound about -20 to -25 %
  of the NVFP4 expert kernels (about 14 to 17 ms for a chunk) [C from the ablation], more with the rival's tile. It
  changes the order of operations (the reference path rounds value x block scale x outer scale to BF16 before the
  tensor core): a new numeric definition with its own reference path and gates.

## 8. Limits

- No card run: no device bits, no time, no in-situ number.
- The first call for each NVFP4 matrix set makes its table (two small launches and one 4-byte copy to the host, a
  synchronisation): 40 times in the first chunk after the start of the engine. `E2Path::table` can run at load time.
- `MX_E2` acts on calls of prefill chunks only (`n1.round_rows == 0`), with the outer scale inside the weight
  (weight definitions `hf` and `bf16`), for the two `k_nvr` variants of the default map of `MX_FAST_NVR`. Each
  other call runs the present kernel and is counted (`skip_round`, `skip_wdef`, `skip_variant`).
