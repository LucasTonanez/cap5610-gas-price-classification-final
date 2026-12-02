# Shared features and baseline protocol

## Task and data quality

Predict the direction of the next reported price update; the horizon is not
fixed. Labels are down=0, stable=1, up=2, using an inclusive +/- EUR 0.01 stable
band. Parse prices as Decimal before comparing, never binary floating point.

Within each station/fuel pair, remove exact duplicate events. If one timestamp
has multiple distinct prices, exclude ALL those prices: their order is unknown.
The counter and feature builder share this cleaning function. Split raw events
chronologically, then construct disjoint 14-input/1-target blocks within each
station/fuel/split. No raw event appears in multiple blocks, including as a target.

Archive: https://donnees.roulez-eco.fr/opendata/annee/2025

SHA-256: `383379223bd43f9d28626e203b53fc01bb248e8f85dfe88e2bdd9830231345ad`

## What models receive

- `dynamic`: 14 by 9 channels per example, oldest to newest.
- `context`: 31 values per example (27 summaries and four gasoline indicators).
- MLP view: flatten the sequence and concatenate context, 157 input numbers.
- CNN/LSTM/Transformer view: the same sequence and context; fuse context with
  the temporal representation before classification.
- `y` is the target class, not an input. Sample ID, station ID, fuel name,
  forecast timestamp and target timestamp are audit fields, not extra features.

There are **40 distinct named attributes**, not 157 distinct attributes.
The manifest lists names in tensor order. Coordinates/road type from the
annual station snapshot are excluded: no metadata-validity times are available.

## Exact definitions

Event channels: price in EUR/litre; change in EUR; change percent (times 100);
hours since preceding observed event; sine/cosine of fractional hour (period
24); sine/cosine of weekday (Monday=0, period 7); weekend indicator.

The first input event's change, percent change and gap are zero because its
predecessor is outside the isolated history. Later channels use only earlier
events in the same history. This fixed boundary rule applies to every sample.
Use timestamps as reported in the archive, without assuming an unrecorded timezone.

Context: trailing means and population SDs over 3/7/14 input events; min/max/range
over 7/14; price slopes over 3/7/14 using event index as x (EUR per event, not per
hour); current price minus each mean; mean/population SD/min/max of the 13 actual
within-history gaps; input events within 24 hours and seven days of the forecast
origin, inclusive; 13 moves classified using the same deadband; four grade flags.

Time-window counts cover ONLY the 14 inputs, not all station activity in that
calendar interval. Target price and target time never enter a feature calculation.
Missing/malformed prices or nonpositive prices fail the build rather than silently
changing the sample population. No future-derived imputation or regional aggregate
is used.

## Scaling and reproducibility

For each dynamic channel, calculate mean and population SD across training
samples/timesteps; for context, across training samples. Zero SD becomes 1.
Apply these saved training statistics to all splits, including binary columns.
No clipping based on held-out values. Save balanced class weights N/(3*N_class)
from training labels only. All four models must load the same built files.

The manifest saves archive/config hashes, input names, scaler values, class
mapping, class weights, sample-ID hashes, output-file hashes and runtime versions.
IDs encode split/station/fuel/block index and remain stable for a fixed archive
and configuration. Changed cleaning/configurations require a new build directory.

## Baselines and metrics

Majority class is selected from TRAINING labels only. Stable always predicts 1.
These can be identical predictors. No fitting or tuning uses validation labels.
The initial evaluator reports validation accuracy, macro-F1 (all three classes),
balanced accuracy (mean recall of supported classes), per-class P/R/F1/support,
and confusion matrices (actual rows, predicted columns). Zero denominators use 0.
These fixed baselines are deterministic, so repeated seeds are unnecessary.

Test metrics are opt-in and reserved until neural-model choices are fixed. The
dataset build may audit test label counts but must not use them to select models.

The three required neural seeds remain 42/123/2026, with comparable tuning and
training budgets and identical input information. Initial MLP, CNN, LSTM and Transformer validation experiments are documented
separately; the final one-time test results are in
`results/2026-11-29/test_results.json`.

## Full-archive validation (October 16, 2026)

The builder and independent counter agree on all split/class totals:

| Split | Samples | Down | Stable | Up |
| --- | ---: | ---: | ---: | ---: |
| Train | 142,818 | 15,424 | 114,028 | 13,366 |
| Validation | 31,984 | 2,442 | 26,985 | 2,557 |
| Test | 31,362 | 3,261 | 24,377 | 3,724 |

Two ambiguous same-time events were excluded, zero exact duplicates removed.
Sample totals stayed unchanged. All arrays are finite; all IDs are unique
within their split. The sample-size requirements are satisfied.

Training majority is stable. Both fixed baselines give identical validation
results: accuracy 0.8437031, macro-F1 0.3050755, balanced accuracy 0.3333333.
They detect no up/down examples. Final test results for every method are in
`results/2026-11-29/test_results.json`.
Full local report: `artifacts/baseline_validation.json`.
