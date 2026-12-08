# quant/ik4060

Canonical offline CPU-only quantizer and container format specification (`ik4060_format.hpp`, `quantize_ik4060.cpp`) shared by both Inkling-2-Mini engines:
- `engines/apple-m4pro-macos-metal/inkling2-mini`
- `engines/nvidia-rtx4060ti-win-cuda/inkling2-mini`

## Format & Precision Allocation (`12g-tight`)
- **Loop-Core MoE (`L6..17`, executed `3x/token`)**: Lossless native `NVFP4` (`SQNR = inf`, `cos = 1.000000`).
- **Outer MoE (`L0..5, L18..23`, `1x/token`)**: `NF3_G32_E4M3` (3.25 bpw).
- **Dense Attention + Unembed**: `Q6_G32`.
- **DSpark Block-8 Drafter**: `Q8_G32`.
- **Embed + Vision + Norms**: Lossless BF16/FP32.
- **Supply-Chain Integrity**: Pure C++ from `safetensors` (zero Python/Pickle/Jinja2), strict anti-trailing-payload container audit.

## Build

```bash
cmake -S quant/ik4060 -B build/quant-ik4060 -DCMAKE_BUILD_TYPE=Release
cmake --build build/quant-ik4060 -j
```
