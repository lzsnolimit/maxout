# Inkling-2-Mini Architecture Specification (`ink4060`)

Verified against `nokeepai/Inkling-2-Mini-Unbound/config.json`, `model.safetensors.index.json`, and the upstream Inkling-2-Mini model specification.

## 1. Dimensions & Hyperparameters
- `hidden_size (C)` = `2304`
- `num_hidden_layers` = `24` (physical layers `0..23`), `visits` = `48` (`0..47`)
- Loop core: `core_start = 6`, `core_end = 18` (`layers 6..17`, 12 layers), `num_passes = 3` (total visits: `6 + 12*3 + 6 = 48`), `gate_rank = 64`
- Attention: `24` query heads, `8` KV heads (GQA 3:1), `head_dim = 128`, `d_rel = 16`, `rel_extent = 1024`, `sliding_window_size = 1024`
  - Global layers (`4` physical / `8` virtual visits): `[5, 11, 17, 23]`
  - Local SWA-1024 layers (`20` physical / `40` virtual visits): all others
  - `qk_l2_clip_threshold = 22.627416997969522`, `rel_l2_clip_threshold = 8.0`, `use_value_norm_no_gamma = true`, `log_scaling_n_floor = 8192`, `log_scaling_alpha = 0.1`
- `sconv_kernel_size = 4` (`attn_sconv`, `mlp_sconv`, plus attention `k_sconv` / `v_sconv` which are static on local layers and dynamic `static_w + weight_proj` on global layers)
- `n_layers_per_attn_res_block = 6` (`attn_res_normalize_values = true`), query scale `1/48` for `C = 2304`
- MoE: `128` routed experts/layer, `Top-8` (`route_scale = 8.0`, `use_gate_bias = true`), `intermediate_size = 1152`, `n_shared_experts = 0`
  - Softcaps: `mlp_gate_softcap = 4.0`, `mlp_up_softcap = 25.0`
- Vocab: `unpadded_vocab_size = 200058` (padded `201024`), `eos_token_id = 200006`, `final_logit_softcapping = 30.0`, `rms_norm_eps = 1e-6`

## 2. DSpark Block-8 Drafter (`mtp.safetensors`)
- `3` layers (`L0, L2` SWA-1024; `L1` Global KV), `hidden_size = 2304`, `intermediate_size = 9216`, `24 Q / 8 KV`, `head_dim = 128`, `rope_theta = 1e6`
- `block_size = 8`, `markov_rank = 256`, `markov_head_type = rnn_hidden`
- `target_layer_ids = [5, 23, 41, 48]` (zero-based visits `5, 23, 41` + post-final-norm `48`)

## 3. Target `IK4060-12G` Quantization Budget (RTX 4060 Ti 16 GB WDDM)
- Skip `model.visual.*` (~0.64 GB) in v1 text/code build.
- Embeddings (`200058 x 2304`) + LM Head: Q6/Q8 or Q4/Q6 packed (~0.45-0.75 GB)
- Dense trunk (Attention Q/K/V/O/Rel/Sink, ShortConv, AttnRes, Loop Controllers, Router, Norms): BF16/FP16 (~1.9-2.1 GB)
- Loop-Core Experts (`layers 6..17`, executed 3x per token): 4-bit group quant (`Q4_0`/block-32 or NVFP4) (~4.7 GB)
- Outer Experts (`layers 0..5, 18..23`, executed 1x per token): 3-bit / 3.5-bit quant (~3.6-4.0 GB)
- Embedded DSpark (`mtp.safetensors`): Q6/Q8 (~0.45 GB)
- Total weights + drafter: **~11.5-12.0 GB** -> fits 100% in 16 GB WDDM VRAM with ~2.0-2.5 GiB headroom for Paged `k8v4` KV pool + CUDA Graph workspaces.
