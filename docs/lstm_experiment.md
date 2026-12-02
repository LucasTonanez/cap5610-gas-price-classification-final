# LSTM experiment

This records the initial pilot. For completed tuning and current results, see
`tuning_results.md` and `../results/2026-10-16/README.md`.

## Architecture

Same 157 input numbers as MLP/CNN: reshape 126 sequence values into 14x9,
oldest to newest, and keep the same 31 context values. A single unidirectional
LSTM with hidden size 64 reads the observed history, including update-gap
channels. Its final hidden state (64 values) joins the 31 context values.
Dropout 0.1, dense 95 -> 64 -> 3 logits, ReLU/dropout after the hidden layer.
No softmax before cross-entropy. There is no target-event input.

This models event order; update gaps are explicit inputs, not an assumption
that updates are evenly spaced. The target remains the next reported update.

## Protocol

Uses the existing training loop without changes: training-only class weights,
weighted mean cross-entropy, AdamW lr 0.001, weight decay 0.0001, batch size 512,
four CPU threads and deterministic algorithms. One fixed configuration; seeds
42/123/2026; at most 20 epochs; early stopping patience 4 on validation macro-F1
with minimum improvement 0.0001. Soft cap 180 seconds per seed, checked after an
epoch. Budgets and tuning-trial count match the previous pilots. Record actual
epochs/runtime and parameter count. Test metrics remain reserved.

## Run

```sh
python -m pip install -r requirements-training.txt
python -m unittest discover -s tests -v
python scripts/train_lstm.py --output artifacts/lstm_v1
```

Existing run directories are never overwritten. Each seed saves a checkpoint,
validation predictions, learning history and metrics. `results.json` records
settings, provenance hashes, runtime versions and means/sample SDs across seeds.
Use identical shared dataset files; never tune on the test set or report only
the best seed. At this pilot stage, the four-model comparison was pending; it is now documented
in `tuning_results.md`.

Tests cover the sequence ordering, unchanged context, learning from a sequence-only
signal, repeated-seed reproducibility, saved-weight reloads and matched budgets.
Existing shared-loader tests cover train/validation-only access and class weights.

## Initial validation results

Full training: 142,818 samples; validation: 31,984; three seeds. No test metrics.

| Metric | Stable baseline | MLP mean | CNN mean | LSTM mean +/- sample SD |
| --- | ---: | ---: | ---: | ---: |
| Macro-F1 | 0.30508 | 0.65273 | 0.65077 | 0.65469 +/- 0.00319 |
| Accuracy | 0.84370 | 0.82519 | 0.81969 | 0.82738 +/- 0.00661 |
| Balanced accuracy | 0.33333 | 0.74805 | 0.74546 | 0.74124 +/- 0.00725 |

All three neural models improve macro-F1 over the constant stable baseline.
Differences among models are small relative to across-seed variation; these
validation pilots do not establish a clear final winner.

Selected epochs for seeds 42/123/2026: 9/1/1; early stopping after 13/5/5 epochs.
The full suite passed 25 tests. Saved checkpoints are verified against saved
full-validation predictions and metrics. Run details were written locally to
`artifacts/lstm_v1/results.json` by `scripts/train_lstm.py` (not included in the
repository); tuned and final results are in `tuning_results.md` and `../results/`. Transformer was implemented after this pilot; see `transformer_experiment.md`.
