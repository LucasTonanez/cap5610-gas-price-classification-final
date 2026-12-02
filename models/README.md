# Model plan

| Model | Representation | Owner |
| --- | --- | --- |
| MLP | Flattened event sequence plus shared context | Francisco Arisso |
| Temporal 1D CNN | Convolutions across event order plus shared context | Francisco Arisso |
| LSTM | Ordered events and elapsed-time channels plus shared context | Lucas Tonanez |
| Transformer | Ordered events with position/time information plus shared context | Lucas Tonanez |

All four models are implemented in `models/mlp.py`, `models/cnn_1d.py`,
`models/lstm.py` and `models/transformer.py`. Use the same input information,
sample IDs, splits and evaluation for all models. Different architecture-specific
representations must not introduce extra information for just one model.

Before training, agree on tuning trials, compute limits and early-stopping
rules. Use seeds 42, 123 and 2026; save each run and report mean/std macro-F1.
Use training-derived class weights if needed and select settings on validation
only. Compare with majority/stable baselines and preserve the final test set.

Initial four-model budget: one fixed configuration, at most 20 epochs and 180 seconds
per seed, patience 4 on validation macro-F1. The time limit is checked after
an epoch (a soft cap). These are fixed-configuration validation pilots with common budgets, hardware
and one configuration per architecture. See `docs/validation_comparison.md`.
Final test evaluation remains reserved. Model ownership follows the team proposal. The 20-trial search protocol is
documented in `docs/tuning_protocol.md`.
