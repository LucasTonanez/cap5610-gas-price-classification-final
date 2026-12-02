# CAP 5610 Course Project Adaptation

## Instructor approval

**Status: Approved**, based on the instructor response supplied by Lucas.
Mengxin Zheng accepted the project direction, a temporal 1D CNN for the CNN
requirement, and each station--fuel sequence as a sample.

The instructor requires leakage-safe splits, identical input sequences,
comparable training budgets, and multiple random seeds. Use three seeds
(42, 123, 2026) per model and report mean and standard deviation. The team proposal assigns MLP/CNN to Francisco Arisso and LSTM/Transformer
to Lucas Tonanez. Compare all four methods with the same evaluation protocol.

## Prediction task

Predict whether the **next reported gasoline-price update** for one
station--fuel pair will be down, stable, or up. The interval between reports is
irregular, so this is not a prediction of tomorrow's price or a fixed 24-hour
forecast.

For current price `p_t` and the next reported price `p_next`, use the fixed
EUR 0.01 threshold:

- `down` when `p_next - p_t < -0.01`
- `stable` when `-0.01 <= p_next - p_t <= 0.01`
- `up` when `p_next - p_t > 0.01`

## Sample construction

- Include gasoline grades E10, E85, SP95, and SP98.
- Exclude diesel and GPLc.
- Split raw events before constructing samples:
  - Training: 2025-01-01 through 2025-08-31
  - Validation: 2025-09-01 through 2025-10-31
  - Test: 2025-11-01 through 2025-12-31
- Group events by the exact `(station_id, fuel_grade)` pair.
- Sort each group chronologically within each split.
- Use 14 events as input and the 15th event as the target.
- Advance by 15 events, giving non-overlapping samples.
- Do not let histories cross split boundaries.
- Fit preprocessing and calculate class weights from training data only.
  Use validation to select hyperparameters and stopping points; reserve test
  for final reporting after all choices are fixed.
- Reuse identical sample IDs, input information, split assignments and seed
  lists across all four models. Give each model the same tuning-trial limit
  and a comparable compute budget; record actual training time and hardware.

Run `python scripts/count_french_sequences.py` to reproduce the counts.

Verified exact-Decimal counts after excluding ambiguous same-time prices,
reproduced by the counter and shared feature builder on October 16, 2026:

| Partition | Samples | Down | Stable | Up |
| --- | ---: | ---: | ---: | ---: |
| Training | 142,818 | 15,424 | 114,028 | 13,366 |
| Validation | 31,984 | 2,442 | 26,985 | 2,557 |
| Test | 31,362 | 3,261 | 24,377 | 3,724 |

The same run found 5,302,458 total price records, 3,505,389 selected
gasoline records, zero exact duplicate selected events, 14,420 stations, and
23,531 selected station--fuel pairs.

Exact +/- EUR 0.01 changes are stable. The pipeline excludes all distinct prices
at an ambiguous station/fuel/timestamp (two price events in this archive).
Earlier floating-point class counts and the first Decimal-only audit are
superseded by the table above. Sample totals are unchanged. See
`docs/feature_pipeline.md`, `data/counts_2025_cleaned.json` and the generated
feature manifest for provenance and input definitions.

Official archive documentation:
https://www.prix-carburants.gouv.fr/index.php/rubrique/opendata/

2025 download: https://donnees.roulez-eco.fr/opendata/annee/2025

## Planned attributes and implemented feature schema

The models will receive the same information, represented appropriately for
each architecture. Every attribute below is known at the forecast origin. No
future price, future update time, or target-derived statistic is included.

### Dynamic event channels

These nine named channels are supplied at each of the 14 input events:

1. `price_eur`
2. `price_change_eur`
3. `price_change_pct`
4. `hours_since_previous_update`
5. `hour_sin`
6. `hour_cos`
7. `day_of_week_sin`
8. `day_of_week_cos`
9. `is_weekend`

### History summary attributes

These attributes are calculated only from the 14 input events:

10. `mean_price_3_events`
11. `mean_price_7_events`
12. `mean_price_14_events`
13. `std_price_3_events`
14. `std_price_7_events`
15. `std_price_14_events`
16. `min_price_7_events`
17. `max_price_7_events`
18. `price_range_7_events`
19. `min_price_14_events`
20. `max_price_14_events`
21. `price_range_14_events`
22. `price_trend_slope_3_events`
23. `price_trend_slope_7_events`
24. `price_trend_slope_14_events`
25. `current_minus_mean_3_events`
26. `current_minus_mean_7_events`
27. `current_minus_mean_14_events`
28. `mean_update_gap_hours`
29. `std_update_gap_hours`
30. `min_update_gap_hours`
31. `max_update_gap_hours`
32. `updates_in_previous_24_hours`
33. `updates_in_previous_7_days`
34. `up_moves_in_history`
35. `stable_moves_in_history`
36. `down_moves_in_history`

### Static and categorical context

These attributes come from station metadata or the current gasoline grade:

37. `station_latitude` (excluded: metadata validity time unavailable)
38. `station_longitude` (excluded: metadata validity time unavailable)
39. `station_is_motorway` (excluded: metadata validity time unavailable)
40. `fuel_is_e10`
41. `fuel_is_e85`
42. `fuel_is_sp95`
43. `fuel_is_sp98`

The original plan contained 43 named attributes; the implemented schema retains
40 after excluding the three station metadata fields. All four models receive
the same 9 event channels and 31 context values, exceeding the 20-attribute
requirement. Flattening the 14 event positions plus context gives 157 input
numbers for MLP, not 157 distinct attribute types.

## Evaluation

Class imbalance must be visible in the main results. Report:

- macro-F1 as the primary metric;
- per-class precision, recall, F1, and support;
- balanced accuracy and a confusion matrix;
- ordinary accuracy as a secondary metric;
- a majority/stable baseline; and
- optionally, previous-movement and multinomial logistic-regression baselines.

Class weighting or focal loss may be tuned on validation data. Oversampled or
synthetic examples must not be counted toward the course sample requirement.

## Reproducibility and contribution record

Save the archive SHA-256, counter output, retained feature list, split/sample
IDs, configurations, seeds, library versions and per-run metrics. Report
limitations: irregular event horizon, strong stable-class imbalance, and
evaluation on later observations rather than necessarily unseen stations.

The feature implementation sets the first raw change/percent/gap to zero,
uses only within-history gaps, excludes station metadata, and computes all
time-window counts from the 14 inputs only. Do not use audit identifiers or
target-event price/timestamp as input. Full definitions and common MLP/sequence
representations are in `docs/feature_pipeline.md`.

Cite the dataset, libraries and any borrowed implementations, and disclose AI
assistance as described in the README. Final test results for all four models
and the baselines are in `results/2026-11-29/test_results.json`.
