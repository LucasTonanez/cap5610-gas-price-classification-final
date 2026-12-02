# Transformer experiment

This records the initial pilot. For completed tuning and current results, see
`tuning_results.md` and `../results/2026-10-16/README.md`.

## Architecture

Restore the same 157 inputs into 14 observed events x 9 channels and 31 context
values. Project each event to 32 dimensions; add fixed sinusoidal positions.
Two independently initialized encoder layers use 4 attention heads, feedforward
width 64, ReLU and dropout 0.1. Join the final observed token with context, then
apply a 63 -> 64 -> 3 dense head with ReLU/dropout. Output logits enter cross-entropy. The model has 21,699 trainable parameters.

Attention sees all 14 already-observed events; no future target is an input.
No causal mask is needed for this single forecast after the complete history.
Positions express event order; the shared elapsed-time channel expresses
irregular gaps. No new features or samples are introduced.

## Protocol

Shared trainer: AdamW, learning rate 0.001, weight decay 0.0001, batch size 512,
training-derived class weights, seeds 42/123/2026 and four CPU threads.
One fixed configuration, maximum 20 epochs, patience 4 on validation macro-F1,
minimum improvement 0.0001, soft 180-second cap checked after each epoch.
These settings match the other models. Actual runtimes and epoch counts may differ.
Test data are never opened by the trainer.

```sh
python scripts/train_transformer.py --output artifacts/transformer_v1
```

The output refuses overwrite and saves checkpoints, predictions, per-epoch
history, metrics and provenance hashes. Tests cover sequence order, position
variation, independent layer initialization, unchanged context, learning from
sequence-only signals, reproducibility, checkpoint reload and matching budgets.

## Initial validation results

- macro_f1: 0.66271 +/- 0.00418 (sample SD).
- accuracy: 0.83392 +/- 0.00601 (sample SD).
- balanced_accuracy: 0.74721 +/- 0.00243 (sample SD).

Selected epochs for seeds 42/123/2026: 3/2/1.
Early stopping after 7/6/5 epochs.

All 29 tests passed. Each checkpoint was reloaded and reproduced the saved
full-validation predictions and metrics exactly. Data, configuration, source
and checkpoint hashes were verified. Test performance remains reserved.
See `validation_comparison.md` for all four models.
