# Temporal 1D CNN experiment

This records the initial pilot. For completed tuning and current results, see
`tuning_results.md` and `../results/2026-10-16/README.md`.

## Inputs and architecture

Same inputs, scaler, labels, split IDs and class weights as the MLP. Restore
the first 126 flattened values into a 14-event x 9-channel sequence, transpose
to PyTorch's (batch,channels,time) layout, then apply temporal convolutions.
The 31 context values bypass the convolutions and join the temporal output.

Architecture: Conv1d(9,16,kernel=3,padding=1), ReLU, dropout 0.1, then
Conv1d(16,32,kernel=3,padding=1), ReLU, dropout 0.1. Flatten 32x14 outputs;
concatenate 31 context values; dense 479 -> 64 -> 3 logits, with ReLU/dropout
after the hidden layer. No softmax before cross-entropy. This preserves
observed event order and gives local filters shared weights across time.

Convolutions may combine all observed history positions; every input precedes
the prediction origin. No target price/time or additional information is used.
The instructor explicitly approved a temporal 1D CNN.

## Shared experimental protocol

One fixed initial configuration, seeds 42/123/2026, weighted cross-entropy,
AdamW lr 0.001, weight decay 0.0001, batch size 512, four CPU threads and
deterministic algorithms. Same training loop as MLP; only model construction
differs. At most 20 epochs, patience 4 on validation macro-F1, minimum
improvement 0.0001, 180-second soft cap checked after an epoch. Save actual
runtime and parameter count; no extra tuning trials.

These matching caps make the pilots comparable; early stopping yields different
actual epoch/runtime totals. This is not yet a completed four-model comparison.
The test set stays reserved. MLP checkpoints/results from its earlier run remain
untouched as historical results; the shared trainer extension retains its default
MLP behavior.

## Run

```sh
python -m pip install -r requirements-training.txt
python -m unittest discover -s tests -v
python scripts/train_cnn.py --output artifacts/cnn_v1
```

Each seed saves a checkpoint, validation predictions, epoch history and metrics.
`results.json` records mean/sample SD, dataset/config/source hashes and runtime
versions. Existing output directories are never overwritten.

Tests verify the actual convolution axis and context preservation, learning
from a sequence-only signal, deterministic repeated seeds, checkpoint reloads,
and matching MLP/CNN budgets. The existing loader tests also ensure test arrays
are not read and that weights come from training labels only.

## Initial validation results

All three seeds trained on 142,818 examples and selected checkpoints on the
same 31,984 validation examples used for the MLP. No test metrics were produced.

| Metric | Stable baseline | MLP mean +/- sample SD | CNN mean +/- sample SD |
| --- | ---: | ---: | ---: |
| Macro-F1 | 0.30508 | 0.65273 +/- 0.00369 | 0.65077 +/- 0.00472 |
| Accuracy | 0.84370 | 0.82519 +/- 0.00091 | 0.81969 +/- 0.00297 |
| Balanced accuracy | 0.33333 | 0.74805 +/- 0.00338 | 0.74546 +/- 0.00516 |

CNN selected epochs: 4/1/1 for seeds 42/123/2026, stopping after 8/5/5 epochs.
Network size: 32,931 parameters (MLP: 28,675). Both neural models beat the stable
baseline on macro-F1. Their difference is small relative to across-seed
variation; these pilots do not establish a clear winner. The four-model tuned validation comparison is now in `tuning_results.md`;
final test evaluation remains pending.

The full suite passed 21 tests. The extended trainer also exactly reproduced
the earlier MLP seed-42 validation predictions/metrics. Saved CNN checkpoints
reproduced all saved validation predictions and metrics.

Run details were written locally to `artifacts/cnn_v1/results.json` by
`scripts/train_cnn.py` (not included in the repository); tuned and final results
are in `tuning_results.md` and `../results/`.
