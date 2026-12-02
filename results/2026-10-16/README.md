# Verified validation snapshot: October 16, 2026

This directory versions small, readable experiment records. It contains the
cleaned dataset counts, feature manifest, converged baseline report, all 80
search-trial records, selected configurations, three-seed reports and verification
summaries. These are copies of the completed local experiments; no new training
or test evaluation was performed to prepare this snapshot.

Raw archives, feature arrays, predictions, model weights, virtual environments
and credentials are excluded. Checkpoint/prediction hashes in the reports refer
to local files; those binary artifacts are not uploaded to GitHub. Verification
JSON records completed local checks, not an executable test or independent CI.
The local full-data verification reloaded 12 selected checkpoints and reproduced
their saved validation predictions exactly; all 80 saved trial metrics were
recomputed. The final test set remains reserved.

## Files

- `data/cleaned_counts.json`: corrected exact-Decimal class/sample counts.
- `data/feature_manifest.json`: original archive hash, schema, training scaler,
  class weights, sample-ID hashes and dataset file hashes.
- `baselines/results.json`: stable, training-majority, previous-movement and
  float64 multinomial logistic regression validation metrics and solver details.
- `tuning/identity.json`: source, plan and dataset identity used for search.
- `tuning/plan.json`: the original fixed 20-trial-per-model search plan.
- `tuning/<model>/trials/`: every trial, including poorer configurations.
- `tuning/<model>/selected_config.json`: selected hyperparameters.
- `tuning/<model>/selected_three_seeds.json`: seeds 42/123/2026, learning histories,
  per-class metrics, confusion matrices, parameter counts, runtime and mean/SD.
- `tuning/frozen_selection.json`: fixed configurations and checkpoint hashes for
  future final test evaluation.

## Reproduce

Use the data preparation instructions in the root README. To rerun a selected
configuration without repeating the entire search, choose a fresh output path:

```sh
python scripts/train_mlp.py --config results/2026-10-16/tuning/mlp/selected_config.json --output artifacts/reproduce_mlp
python scripts/train_cnn.py --config results/2026-10-16/tuning/cnn_1d/selected_config.json --output artifacts/reproduce_cnn
python scripts/train_lstm.py --config results/2026-10-16/tuning/lstm/selected_config.json --output artifacts/reproduce_lstm
python scripts/train_transformer.py --config results/2026-10-16/tuning/transformer/selected_config.json --output artifacts/reproduce_transformer
python scripts/strong_baselines.py --output artifacts/reproduce_baselines
```

Run from the repository root with the same dependency versions. Reports record
the Python, NumPy and CPU PyTorch versions used. Binary checkpoint hashes can
change when files are regenerated; compare predictions/metrics and source/data
identity as well. Actual runtime and numerical details may vary across systems.

Interpretation and limitations: `docs/tuning_results.md` and
`docs/tuning_protocol.md`. Seed 42 was used for selection and reused in the
three-seed summaries, so validation results are descriptive, not independent
final evaluation. No statistical superiority claim is made.
