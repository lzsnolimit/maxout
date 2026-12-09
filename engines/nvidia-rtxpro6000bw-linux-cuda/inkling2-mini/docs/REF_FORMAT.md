# Logit dump format `mx-logit-dump-1`

One file holds the next-token prediction of each position of one token sequence (teacher forcing: the input of position `p` is `tokens[0..p]`). The file is a NumPy `.npz` archive (`numpy.load`; stored or compressed members are both valid). `tools/mx_ref --dump-logits` writes it, `tools/ref_vllm_dump.py` writes it from the vLLM engine, and `tools/compare_logits.py` reads two of them.

## Members

| Member | Type and shape | Content |
|---|---|---|
| `tokens` | int32 `[T]` | The input token ids. |
| `topk_idx` | int32 `[T, K]` | Token ids of the K largest logits of each position, in descending logit. Equal logits are in ascending token id. `topk_idx[p, 0]` is the greedy token after position `p`. |
| `topk_logit` | float32 `[T, K]` | The values of these tokens: raw logits after the final soft cap (`30 * tanh(x / 30)`), or log-probabilities (see `meta.logits`). |
| `lse` | float32 `[T]` | `log(sum(exp(logit)))` over the vocabulary of 200,058 tokens, so that `topk_logit - lse` is the log-probability. A producer that has only log-probabilities stores them in `topk_logit` and stores 0 here. |
| `last_logits` | float32 `[V]`, optional | All raw logits of the last position (V = 200,058). |
| `meta` | uint8 `[n]` | UTF-8 JSON text. Keys below. |
| `hidden_last`, `hidden_pos` | float32 `[C, 50, 2304]`, int32 `[C]`, optional | Debug data of `mx_ref --dump-hidden`: for the last row of each prefill chunk (position `hidden_pos`), the embedding, the running block after each of the 48 layer applications, and the final normalised hidden state. |
| `sub_last` | float32 `[C, 48, 5, 2304]`, optional | Debug data of `mx_ref --dump-hidden`, for the same rows as `hidden_last`: 5 points inside each of the 48 layer applications. Order of the 5 points: the q input of the attention, the attention output after the output projection, the same after the short convolution, the input of the experts, the summed output of the experts. |

The vocabulary is the unpadded one (200,058 ids). The 966 padding rows of the unembedding matrix are not part of the logits.

## `meta` keys

| Key | Content |
|---|---|
| `format` | `"mx-logit-dump-1"` |
| `producer` | Program and version. |
| `path` | The numeric path that made the values, in words. It must say which activation format the experts used (BF16, or FP4 and FP8). |
| `logits` | `"soft-capped FP32"` (raw logits) or `"log-probability"`. |
| `vocab`, `topk` | 200058 and K. |
| other keys | Free (for example `chunk`, `gemm`, `generated_token`). |

## Comparison rules (`tools/compare_logits.py`)

- The two files must have the same `tokens` (with `--prefix`: the same common prefix).
- All distances use log-probabilities (`topk_logit - lse`). When the two files hold raw logits, the raw logit difference is reported too.
- The differences use the tokens that are in the top-K lists of the two files. The KL divergence is that of the lumped distributions: these common tokens one by one and all other tokens as one class. It is a lower bound of the full KL. With `last_logits` in the two files, the last position also gets the full KL.
- Top-1 agreement: the same `topk_idx[p, 0]`. Top-5 agreement: the mean share of common tokens in the first 5 entries; "same set" is the share of positions with the same 5 tokens.
- First different greedy token: the first position with a different `topk_idx[p, 0]` (-1 when there is none).
