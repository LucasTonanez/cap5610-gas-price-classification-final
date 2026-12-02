# Tuned validation results

## Scope

Same 142,818 training samples and 31,984 validation samples for every model.
Twenty predeclared trials per architecture used seed 42, then the selected
configuration was rerun with seeds 42, 123 and 2026. No test metrics were
evaluated. Full protocol: `tuning_protocol.md`.

## Main comparison

Neural values are mean +/- sample standard deviation over three seeds.
Baselines are deterministic single fits/rules. Macro-F1 is the primary metric.

| Method | Macro-F1 | Accuracy | Balanced accuracy |
| --- | ---: | ---: | ---: |
| stable | 0.30508 | 0.84370 | 0.33333 |
| previous_movement | 0.37012 | 0.78586 | 0.37029 |
| multinomial_logistic | 0.63519 | 0.81428 | 0.73065 |
| MLP | 0.66242 +/- 0.00692 | 0.83420 +/- 0.00497 | 0.74930 +/- 0.00377 |
| 1D CNN | 0.66051 +/- 0.00720 | 0.82842 +/- 0.00611 | 0.75564 +/- 0.00265 |
| LSTM | 0.65924 +/- 0.00201 | 0.83160 +/- 0.00005 | 0.74141 +/- 0.00289 |
| Transformer | 0.66579 +/- 0.00643 | 0.83558 +/- 0.00302 | 0.74923 +/- 0.00647 |

Transformer has the highest mean validation macro-F1. Model differences are
small relative to seed variation; this does not establish statistical significance
or a final generalization winner. Seed 42 was used for selection and is included
in the reruns, so these validation summaries are not independent evaluation.
The stable baseline has higher ordinary accuracy while missing every up/down
example. The converged logistic baseline is documented in `strong_baseline_results.md`.

## Selected settings

Trial numbers below start at 1. All trials share 20 maximum epochs, batch 512,
four CPU threads, patience 4, improvement 0.0001 and a soft 180-second cap.

| Model | Trial | Loss | Learning rate | Weight decay | Dropout | Architecture |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| MLP | 13 | cross_entropy | 0.003 | 0.001 | 0.3 | hidden [128, 64] |
| 1D CNN | 13 | cross_entropy | 0.003 | 0.001 | 0.3 | channels [16, 32]; kernel 3; head [64] |
| LSTM | 16 | focal | 0.001 | 0.0 | 0.2 | hidden 96; head [64] |
| Transformer | 20 | focal | 0.003 | 0.0001 | 0.2 | width 32; heads 4; layers 2; FF 64 |

Focal loss uses gamma 2 and training-derived class weights. MLP/CNN select
weighted cross-entropy; LSTM/Transformer select weighted focal loss. This is a
validation selection result, not a universal claim about which loss is better.

## Search and training costs

Each loss gets ten matched trials; the following are best **single-seed search**
scores, not three-seed averages. All models use the same paired optimizer schedule.

| Model | Best CE | Best focal | Search seconds | Selected epochs (42/123/2026) | Selected parameters |
| --- | ---: | ---: | ---: | --- | ---: |
| MLP | 0.66513 | 0.66493 | 89.66 | 2/3/1 | 28675 |
| 1D CNN | 0.66720 | 0.65898 | 228.91 | 4/5/8 | 32931 |
| LSTM | 0.65901 | 0.66038 | 992.76 | 1/1/1 | 49475 |
| Transformer | 0.66650 | 0.67207 | 1282.41 | 2/2/1 | 21699 |

Search stopping reasons: {"early_stopping": 80}.
Actual runtime varies by architecture and system load; this is not a dedicated
hardware speed benchmark. The time cap is checked after an epoch.

## Per-class validation F1

Mean per-class F1 across selected-model seeds; full precision, recall, support
and confusion matrices for each seed remain in the saved reports.

| Model | Down | Stable | Up |
| --- | ---: | ---: | ---: |
| MLP | 0.50582 | 0.90881 | 0.57262 |
| 1D CNN | 0.49500 | 0.90450 | 0.58204 |
| LSTM | 0.48654 | 0.90788 | 0.58330 |
| Transformer | 0.50052 | 0.90951 | 0.58735 |

## Validation evidence

- All 35 unit tests passed, including focal math/gradients, exact cent boundaries,
  linear learning/reload, equal budgets, selection ties and safe resume.
- The updated default CE path exactly reproduced original full-data MLP seed-42
  predictions and metrics.
- All 80 trial configurations, artifact hashes and saved validation metrics checked.
- All 12 selected checkpoints reloaded and exactly reproduced their full-validation
  predictions and metrics. Every seed-42 rerun matched its selected search trial.
- Three-seed means/sample SDs were independently recomputed from saved runs.
- Source, plan and dataset hashes match. Baseline checkpoint and all saved baseline
  metrics were also independently verified; logistic solver met gradient tolerance.

## Frozen outputs and next step

Selected settings/checkpoint hashes: `artifacts/tuning_v1/frozen_selection.json`.
Detailed verification: `artifacts/tuning_v1/verification.json`.
Search and selected-model reports: `artifacts/tuning_v1/<model>/`.
Converged baselines: `artifacts/strong_baselines_v3/`.

These fixed settings and all three seeds were later scored once on the test set
(November 29, 2026) with no further changes; see
`../results/2026-11-29/test_results.json`. This tuning stage did not open test data. Source, documentation and
a dated JSON snapshot are included in the GitHub publication; large binary
artifacts stay local. See `../results/2026-10-16/README.md`.
