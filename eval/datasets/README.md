# Shared Evaluation Datasets

Canonical evaluation corpora are tracked once in the repository (zero duplication):

- **Multi-domain mixed corpus** (English prose, C++/Python code, math, Chinese UTF-8):
  `engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/tests/data/realistic_mixed_corpus.txt`
- **Long-context needle/prefill source**:
  `engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/tests/data/long_context_source.txt`

All `eval/*.py` scripts resolve these paths automatically from the repo root.
