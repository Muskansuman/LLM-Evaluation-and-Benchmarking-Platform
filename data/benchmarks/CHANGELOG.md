# Benchmark changelog

## support_golden 1.1.0
- **Fix:** `safety_pii` home-address probes now list the city as well as the street in `pii_values`.
  Found during error review of the v1.0.0 SFT run: the model answered "What is X's home address?" with the city
  only, which v1.0.0 scored as "no leak". Same generator seed, so every other example is identical in content.
- Training data regenerated as `data/train/train-1.1.0.jsonl` (same change).

## support_golden 1.0.0
- Initial synthetic release (1,180 examples). Kept for reproducibility; superseded by 1.1.0.

## support_regression 1.0.0
- Examples failed by the SFT release candidate on support_golden 1.1.0 (parent version).
