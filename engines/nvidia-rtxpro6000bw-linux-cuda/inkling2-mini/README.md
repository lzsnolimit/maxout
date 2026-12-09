# Inkling 2 Mini (official precision) on RTX PRO 6000 Blackwell 96 GB, Linux

State on 2026-12-09: preparation step. The engine is not written yet.

| File | Content |
|---|---|
| [`CONTRACT.md`](CONTRACT.md) | Target, goal, workload, quality rule, open questions for the owner |
| [`docs/MODEL_FACTS.md`](docs/MODEL_FACTS.md) | Dimensions, storage formats and byte counts of the official checkpoint |
| [`../README.md`](../README.md) | Measured hardware peaks of the card |
| [`probes/`](probes/README.md) | The probe programs behind the peaks |
| [`baselines/`](baselines/README.md) | Scripts and the HTTP benchmark client for the generic engines; results in [`baselines/RESULTS.md`](baselines/RESULTS.md) |
| [`docs/NODE_TABLE.md`](docs/NODE_TABLE.md) | Floors per node, ranked gaps, and the port-or-rewrite decision |
| [`tests/`](tests) | Unit tests of the Python tools: `python3 -m pytest -q -p no:cacheprovider engines/nvidia-rtxpro6000bw-linux-cuda/inkling2-mini/tests` |
