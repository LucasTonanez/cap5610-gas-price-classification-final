# Initial MLP experiment

This records the initial pilot. For completed tuning and current results, see
`tuning_results.md` and `../results/2026-10-16/README.md`.

## Architecture and objective

Flatten the shared 14x9 history and append 31 context values: 157 inputs.
Network: 157 -> 128 -> 64 -> 3 logits, ReLU and dropout 0.1 after hidden layers.
No softmax before CrossEntropyLoss. All inputs already use the saved training
scaler. No station IDs or target timestamps enter the network.

Train with class-weighted cross-entropy: mean(weight[y] * -log p[y]), with
weights N/(3*N_class) computed from TRAINING labels. AdamW learning rate 0.001,
weight decay 0.0001, batch size 512. Train is shuffled; validation is not used
for parameter updates. Test is never opened by this trainer.

## Budget and model selection

One initial fixed configuration, not a hyperparameter search. Run seeds
42/123/2026. At most 20 epochs per seed; early stopping patience 4, minimum
macro-F1 improvement 0.0001. Retain selected validation checkpoint; exact ties
favor the earlier epoch. Soft time cap 180 seconds per seed is checked after
an epoch; actual time is recorded. CPU uses four threads and deterministic
PyTorch algorithms.

These are provisional pilot settings. Before the final four-model comparison,
agree on equal tuning-trial budgets and comparable compute limits, use the same
hardware and report parameter counts, epochs and actual runtime. Do not pick a
winner using the test set or select only the luckiest seed.

## Reproduce

Use Python 3.10+ and NumPy/PyTorch; this run uses CPU PyTorch 2.6.0 from the
official wheel index: https://pytorch.org/get-started/previous-versions/#v260

```sh
python -m pip install -r requirements-training.txt
python -m unittest discover -s tests -v
python scripts/train_mlp.py --output artifacts/mlp_v1
```

Use a new output directory for another experiment. Source hashes, dataset
manifest hash, settings, seeds, runtime versions, parameter count, per-epoch
loss/validation metrics and validation predictions are saved. Fixed majority
baseline is recomputed from train labels for comparison.

Reported mean and sample standard deviation summarize all three seeds. Per-class
metrics/confusion matrices are in each run. Baselines are deterministic and need
no seed repetition. Model checkpoints and large predictions remain ignored by
Git. Neural results are validation estimates, not final generalization claims.

## Initial validation results

All three seeds ran on the complete training split (142,818 examples) with
31,984 validation examples. No test predictions or test metrics were produced.

| Metric | Stable baseline | MLP mean +/- sample SD |
| --- | ---: | ---: |
| Macro-F1 | 0.30508 | 0.65273 +/- 0.00369 |
| Accuracy | 0.84370 | 0.82519 +/- 0.00091 |
| Balanced accuracy | 0.33333 | 0.74805 +/- 0.00338 |

The MLP improves the primary metric despite lower ordinary accuracy. This is
an initial validation result, not a final test result or four-model comparison.
The selected epochs for seeds 42/123/2026 were 2/3/1; early stopping ended runs
after 6/7/5 epochs. Network size: 28,675 trainable parameters.

Saved results: `artifacts/mlp_v1/results.json`; each seed also has its checkpoint,
validation predictions and complete per-epoch history. Seventeen tests cover
data preparation, metrics, actual learning, seed reproducibility and checkpoint
reloads. The checkpoints are also checked against saved full-validation predictions.
