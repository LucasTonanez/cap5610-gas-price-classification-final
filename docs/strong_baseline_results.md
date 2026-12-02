# Stronger baseline validation results

All baselines use 31,984 validation examples; logistic regression fits only the
142,818 training examples. No test metrics are evaluated.

| Baseline | Macro-F1 | Accuracy | Balanced accuracy |
| --- | ---: | ---: | ---: |
| stable | 0.30508 | 0.84370 | 0.33333 |
| majority | 0.30508 | 0.84370 | 0.33333 |
| previous_movement | 0.37012 | 0.78586 | 0.37029 |
| multinomial_logistic | 0.63519 | 0.81428 | 0.73065 |

Previous-movement predictions use exact input-history prices, aligned to every
validation sample ID. The archive hash matches the feature manifest. The fixed
logistic model uses all 157 shared inputs and training-derived class weights.

The first float32 run reached its 200-iteration cap; a longer float32 run
stopped without meeting gradient tolerance. We therefore switched only the
baseline solver to float64 and allowed 1,000 iterations. No regularization or
feature settings were selected using validation scores. The converged run is
the reported baseline, even though its validation score is slightly lower.
Historical runs remain in `strong_baselines_v1` and `strong_baselines_v2`.

Final solver: 605 iterations; maximum absolute gradient
9.29e-07, below tolerance 1e-06.
Training objective: 1.098612 -> 0.767517.

Current outputs: `artifacts/strong_baselines_v3/`. The checkpoint is float64;
cast evaluation inputs to float64 when reloading it. All saved baseline metrics
and logistic predictions are verified by recomputation/checkpoint reload.

See `tuning_protocol.md` for definitions and commands.
