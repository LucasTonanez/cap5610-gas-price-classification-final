# Initial four-model validation comparison

142,818 training samples; 31,984 validation samples. Same input information,
dataset manifest, train-derived class weights and seeds 42/123/2026.
One fixed configuration per architecture, common optimizer and training caps.

| Model | Macro-F1 mean +/- sample SD | Accuracy mean +/- sample SD | Balanced accuracy mean +/- sample SD | Parameters |
| --- | ---: | ---: | ---: | ---: |
| Stable baseline | 0.30508 | 0.84370 | 0.33333 | 0 |
| mlp | 0.65273 +/- 0.00369 | 0.82519 +/- 0.00091 | 0.74805 +/- 0.00338 | 28675 |
| cnn_1d | 0.65077 +/- 0.00472 | 0.81969 +/- 0.00297 | 0.74546 +/- 0.00516 | 32931 |
| lstm | 0.65469 +/- 0.00319 | 0.82738 +/- 0.00661 | 0.74124 +/- 0.00725 | 25539 |
| transformer | 0.66271 +/- 0.00418 | 0.83392 +/- 0.00601 | 0.74721 +/- 0.00243 | 21699 |

Transformer has the highest mean validation macro-F1 in these pilots. This is
a validation comparison, not evidence of final test superiority or a statistical
significance claim. The stable baseline has higher ordinary accuracy because
stable is common, but misses every down/up example. Macro-F1 is the primary metric.

| Model | Selected epochs (42 / 123 / 2026) | Epochs run | Seconds per seed |
| --- | --- | --- | --- |
| mlp | 2 / 3 / 1 | 6 / 7 / 5 | 1.98 / 2.14 / 1.62 |
| cnn_1d | 4 / 1 / 1 | 8 / 5 / 5 | 5.89 / 3.69 / 3.66 |
| lstm | 9 / 1 / 1 | 13 / 5 / 5 | 57.41 / 20.66 / 20.02 |
| transformer | 3 / 2 / 1 | 7 / 6 / 5 | 50.93 / 44.06 / 36.09 |

All runs stopped through validation early stopping. The 180-second limit is
a soft cap checked after an epoch; actual runtime differs across architectures.
The complete suite passed 29 tests. Transformer checkpoints reproduce saved
full-validation predictions and metrics exactly after reload; provenance hashes
were checked. No test metrics have been evaluated.

Before final test evaluation, freeze all settings and the comparison protocol.
Report all seeds, per-class metrics and confusion matrices, not only the best seed.
Model ownership, proposal/presentation and final report remain team tasks.

Local detailed reports: `artifacts/<model>_v1/results.json` (CNN uses `cnn_v1`).
Combined local report: `artifacts/validation_comparison_all_models.json`.
