# Shared Evaluation Datasets

Canonical evaluation corpora are tracked once in the repository (zero duplication):

- **Multi-domain mixed corpus** (English prose, C++/Python code, math, Chinese UTF-8):
  `engines/inkling2-mini--rtx4060ti-win-cuda/tests/data/realistic_mixed_corpus.txt`
- **Long-context needle/prefill source**:
  `engines/inkling2-mini--rtx4060ti-win-cuda/tests/data/long_context_source.txt`

All `eval/*.py` scripts resolve these paths automatically from the repo root.
