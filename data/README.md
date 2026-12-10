# Data

- `benchmarks/<name>/<version>/` - immutable, read-only dataset versions. `manifest.json` holds the sha256 that the loader verifies.
- `benchmarks/support_golden/1.0.0` - superseded (PII metric fix); kept for reproducibility.
- `benchmarks/support_golden/1.1.0` - current benchmark. `leakage_report.json` records the train/eval separation checks.
- `benchmarks/support_regression/1.0.0` - examples the SFT release candidate failed.
- `train/train-<version>.jsonl` - training split for the local stand-in models (same schema; `dataset_version` = `train@<version>`).
- `schemas/example.schema.json` - JSON Schema exported from the Pydantic model.

All content is synthetic and fictional. Do not add proprietary, personal or evaluation-sensitive material to a public repository.
