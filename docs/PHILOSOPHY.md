# Maxout Philosophy

## Core Principle: One Exact `(Model x Hardware x OS)` Per Engine

General-purpose inference frameworks (`llama.cpp`, `vLLM`, `mlx-lm`, `Ollama`) optimize for broad model and platform coverage. Supporting hundreds of models and dozens of GPUs inevitably introduces abstraction layers, generic tile sizes, fallback dispatchers, and cross-OS `#ifdef` tax that leave 30%-60% of silicon performance unused.

**Maxout takes the opposite approach:**
1. **Single-target specialization**: Every directory under `engines/<hardware>/<model>/` is a self-contained C++20 engine hand-tuned to push ONE exact model on ONE exact chip and OS toward its measured physical floor (compute TFLOPS or memory bandwidth).
2. **Single `main` branch, zero per-target branches**: Targets never live on divergent long-lived git branches. Editing an Apple Silicon Metal engine can never break a Windows CUDA engine.
3. **Zero quality loss (Rule A)**: Every engine optimization must preserve exact numerical and behavioral fidelity against a toggleable clean reference path (`REF=1` kill-switch). Speculative decoding must be mathematically lossless (bit-exact greedy / exact rejection sampling + exact KV and recurrent state rollback).
4. **Hardware truth before code**: Every hardware directory (`engines/<hardware>/README.md`) owns the measured silicon playbook for that chip -- real compute peak, real DRAM ceiling, SRAM/cache occupancy cliffs, compiler traps, and confirmed dead ends -- mirrored in machine-readable `eval/hardware.json`.
5. **Standardized Speed + Quality + Quantization**: Every engine is measured by the same `eval/` scripts and tracked in `scorecards/<hardware>/<model>/latest.json` and `history.jsonl` so every optimization is backed by objective, reproducible numbers.
