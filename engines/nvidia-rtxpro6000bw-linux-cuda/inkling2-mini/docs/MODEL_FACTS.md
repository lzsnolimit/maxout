# Model facts: thinkingmachines/Inkling-2-Mini at commit fcd43a42

Source: `config.json`, `hf_quant_config.json` and the safetensors headers of the public repository, read on 2026-12-09 (headers only). Labels: [M] read from the files, [C] computed from [M], [H] hypothesis.

## Dimensions [M]

- Hidden size 2304; 24 weight layers; vocabulary 201,024 (200,058 without padding); maximum context 1,048,576.
- Attention: 24 query heads, 8 key/value heads, head dimension 128. Local layers (sliding window 1024): 0-4, 6-10, 12-16, 18-22. Global layers: 5, 11, 17, 23.
- Loop: layers 6-17 run 3 passes. Layer applications per token: 6 + 12 x 3 + 6 = 48 [C]. Of these, 8 are global and 40 are local [C].
- MoE in each layer: 128 experts, 8 active per token, intermediate size 1152, no shared expert.
- Draft model (`mtp.safetensors`): 3 layers, dense MLP 9216, block size 8, Markov head of rank 256; it reads the hidden state after applications 5, 23, 41 and 48. All BF16, 635,795,744 B.
- Vision tower: 23 layers, width 1024; 636,512,256 B, BF16.

## Storage [M]

| Group | Format | Bytes |
|---|---|---|
| Experts, layers 0-19 | NVFP4: two 4-bit E2M1 values per byte, one E4M3 scale per 16 values along the input axis, one FP32 amax per expert, one FP32 denominator per tensor (4.5 bits per weight [C]) | 11,466,199,200 (573,309,960 per layer; 4,478,984 per expert [C]) |
| Experts, layers 20-23 | MXFP8: E4M3 values, one UE8M0 scale per 32 values along the input axis (8.25 bits per weight [C]) | 4,204,265,472 (1,051,066,368 per layer; 8,211,456 per expert [C]) |
| Attention and other dense weights of the 24 layers | BF16 | 1,293,944,832 (about 54.5 MB per layer) |
| Loop controllers (layers 6-17), routers | BF16 | 56,623,104 + 14,168,064 |
| Embedding; unembedding (separate tensors) | BF16 | 926,318,592 each |
| Total payload of the main file | | 19,525,870,752 |

Expert tensors of one layer: `w13` (gate and up, 2304 x 2304 values per expert) and `w2` (down, 2304 x 1152 values per expert).

## Work per decoded token [C]

One stream, no draft model, each application reads its dense weights:

- dense weights over 48 applications: 2,787,201,024 B;
- experts: 44 NVFP4 applications x 8 x 4,478,984 B + 4 MXFP8 applications x 8 x 8,211,456 B = 1,839,368,982 B;
- unembedding: 926,318,592 B;
- total: about 5.55 GB.

With N streams in one round the dense weights and the unembedding are read one time for all rows. The expert bytes grow with the number of different experts that the rows select in each application (at most min(8N, 128) per application).

Arithmetic: 2 x 5.4e9 effective active parameters = about 10.8 GFLOP per token [C, from the model card value].

## KV cache at BF16 [C]

- One layer application stores K and V: 2 x 8 x 128 x 2 B = 4,096 B per position.
- Global applications: 8, if each loop pass has its own cache: 32,768 B per token. If the passes share one cache: 16,384 B per token [H: the files do not say which; the 4060 engine of this repository stores 8 global visits].
- Local applications: 40 x 1024 positions x 4,096 B = 160 MiB per stream (window ring).

## Not known from the files

Nibble order of the NVFP4 values; the exact formula of the second-level scale from amax and the denominator; whether the KV cache is shared across loop passes. The reference code and a numeric test answer these.
