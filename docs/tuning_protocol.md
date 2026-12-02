# Shared tuning and stronger baselines

## Fixed protocol

The plan is saved before search in `configs/tuning.json`: exactly 20 distinct
configurations per model. Each uses the identical shared dataset and seed 42.
Ten architecture/optimizer settings are paired with weighted cross-entropy and
weighted focal loss (gamma 2). Within each pair, every other setting is identical.
All models receive the same learning-rate/dropout/weight-decay schedule.
Architecture candidates differ by model, as intended.

Every trial uses all 142,818 training samples and all 31,984 validation samples,
20 maximum epochs, batch size 512, four CPU threads, early-stopping patience 4,
minimum macro-F1 improvement 0.0001 and a soft 180-second cap after each epoch.
There is no test-set access. More expensive models may complete fewer epochs;
actual time, epochs and parameter counts are saved. These are equal caps and
trial counts, not equal actual runtimes or parameter counts.

Choose the highest validation macro-F1; an exact tie favors the earlier trial.
Run each selected configuration with seeds 42/123/2026 and report mean/sample SD.
Seed 42 is reused from selection, so these validation statistics are descriptive,
not an independent estimate or confidence interval. Test evaluation stays reserved
until all settings and comparisons are frozen. Searching increases validation
selection bias; do not claim a final generalization winner from these numbers.

Focal loss per example is `weight[class] * (1-p[class])^2 * -log(p[class])`,
then averaged over a batch. The probability comes from unweighted softmax;
class weights come only from training counts. Gamma zero reduces to the existing
weighted cross-entropy implementation. Existing pilot outputs are preserved.

## Stronger baselines

- Previous movement: predict the direction of the last two **input** prices,
  using the same inclusive +/- EUR 0.01 stable band. Reparse exact Decimal values
  from the verified original archive; align predictions by validation sample ID.
  The target event never enters the heuristic.
- Multinomial logistic regression: a single linear softmax layer over the same
  157 scaled values, trained only on training examples. Full-batch float64 LBFGS (up to 1,000 iterations) optimizes
  training-weighted mean cross-entropy plus `0.0001/2 * sum(weight^2)`;
  the intercept is unpenalized. Fixed regularization, no validation tuning.
  Zero initialization makes this convex baseline deterministic. Report objective,
  gradient, iterations and whether the iteration limit was reached.
- Stable and training-majority baselines remain included.

The logistic loss normalizes by training sample weights; the neural batch loss
uses an arithmetic batch mean of weighted per-example losses. Both use exactly
the same class-weight ratios; L2 strength is baseline-specific.

## Run and resume

From the project folder, using an environment with the training requirements:

```sh
python -m unittest discover -s tests -v
python scripts/strong_baselines.py
python scripts/tune_models.py
```

Baseline default output: `artifacts/strong_baselines_v1/` (refuses overwrite).
The converged local follow-up is `artifacts/strong_baselines_v3/`; see
`docs/strong_baseline_results.md`. Use `--output` for a fresh run directory.
Search output: `artifacts/tuning_v1/<model>/`, with trial logs, histories,
checkpoint hashes, predictions, selected configuration and three-seed reruns.
The plan and source/data hashes are copied into the run. Resume uses the same
command and refuses changed source, plan, dataset or altered trial artifacts.
Use a new output folder for intentional changes. Resume covers completed search
trials and fully completed three-seed runs. An interruption inside a selected
three-seed run is not automatically resumable: the shared trainer refuses its
partially populated output directory. Preserve those files and choose a fresh
output for recovery. All selected runs in the dated snapshot completed.
Individual models/stages:

```sh
python scripts/tune_models.py --models mlp --stage search
python scripts/tune_models.py --stage final
```

Tests check exact cent boundaries, linear learning and reload, focal values and
gradients, equal budgets, selection/ties, resume without repeated trials and
rejection of changed plans. Shared-loader tests check training-only weights and
that test data are never loaded. No external dependency was added.
