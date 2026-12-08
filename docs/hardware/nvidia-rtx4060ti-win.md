# NVIDIA GeForce RTX 4060 Ti 16 GB (Ada Lovelace `sm_89`, Windows 11 WDDM) Hardware Notes

Summary of empirically verified hardware characteristics shaping `engines/inkling2-mini--rtx4060ti-win-cuda`:

- **GPU**: RTX 4060 Ti 16 GB (`sm_89`, Ada Lovelace), 288 GB/s nominal GDDR6 (~255 GB/s effective), 32 MiB L2 cache, 16 GiB discrete VRAM.
- **OS Constraint (Windows 11 WDDM)**:
  - Host-side kernel launch latency is high under WDDM unless full decode/draft/verify loops are captured into **CUDA Graphs** (`cudaGraphExec_t`, shape-keyed per batch row count `M <= 16`).
  - Desktop/DWM consumes ~0.6-1.0 GiB VRAM; auto-VRAM KV pool sizing must query free VRAM at startup and leave headroom (`~12.55 GiB` weights + DSpark + `0 MiB` permanent Vision VRAM -> `201K-312K` full-VRAM KV tokens depending on `k4v4` / `k4v4-g3`).
- **Format & Cache Hierarchy**:
  - Loop-core MoE (`L6..17`, executed `3x/token`) kept 100% lossless in native `NVFP4` (`236 GB/s` effective with table-decode m16 kernels); outer MoE in `NF3_G32_E4M3` (`198 GB/s`); dense Q/K/V/O + unembed in `Q6_G32`.
  - 3-tier `VRAM <-> 25% RAM <-> 200 GiB SSD` KV prefix cache eliminates cold prefill on multi-turn & restart (`99%+` reuse).
- **Detailed measurements**: See [`engines/inkling2-mini--rtx4060ti-win-cuda/docs/BASELINES.md`](../../engines/inkling2-mini--rtx4060ti-win-cuda/docs/BASELINES.md).
