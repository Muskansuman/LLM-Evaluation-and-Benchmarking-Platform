.PHONY: install data train experiments results test all
install: ; pip install -e ".[dev]"
data: ; python scripts/generate_benchmark.py --version 1.1.0
train: ; python scripts/train_local_models.py
experiments: ; python scripts/run_experiments.py
results: ; python scripts/write_results_md.py
test: ; pytest
all: train experiments results test
