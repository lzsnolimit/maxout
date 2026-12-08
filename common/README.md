# pinpoint/common

`common/` holds **only** truly universal, pure-CPU C++20 utilities shared across engines.

## Anti-Bloat Contract (Hard Rules)

1. **Zero GPU or OS-graphics headers**: No `Metal`, `cuda_runtime.h`, `ImageIO`, `CoreGraphics`, `windowscodecs`, or platform socket headers.
2. **C++20 STL only**: Zero `#include` of any engine, model, KV-pool, or scheduler type.
3. **Rule of Two + Zero Leakage**: Code enters `common/` only when at least two engines use it identically with zero model/hardware `#ifdef`s and zero virtual engine callbacks.
4. **Hard LoC Ceiling**: Keep total `common/` source strictly `< 2,500` LoC. Anything larger is a hidden generic framework and belongs inside individual engines.
5. **Never unify on the GPU hot path**: Copying 50 lines between two engines is always better than adding a leaky abstraction or cross-OS `#ifdef` that slows down or breaks another target.

## Current Contents (`<pinpoint/...>`, ~1,490 LoC total)
- `pinpoint/path_utils.hpp`: Cross-platform UTF-8 path helpers.
- `pinpoint/unicode_tables.hpp`: Static Unicode category tables for pure-C++ BPE/tiktoken tokenizers.
- `pinpoint/sampling.hpp` + `sampling.cpp`: Greedy, top-k/top-p/min-p, penalties, and mathematically exact Leviathan speculative rejection sampling.
- `pinpoint/spec_draft.hpp`: Zero-GPU-cost incremental Suffix/N-gram drafter.
- `pinpoint/json_lite.hpp`: Zero-dependency lightweight JSON parser/serializer.
