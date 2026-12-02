# CAP 5610: Gasoline Price Classification

Predict whether the **next reported gasoline-price update** for one French
station--fuel pair will go down, stay stable, or go up. This is an irregular
event-based forecast, not a next-day price prediction.

The instructor approved the topic, station--fuel sequences as samples, and a
temporal 1D CNN. Compare **MLP, 1D CNN, LSTM, and Transformer** using identical
inputs, comparable training budgets, and multiple random seeds.

Team: Francisco Arisso (MLP, 1D CNN) and Lucas Tonanez (LSTM, Transformer);
data pipeline, baselines, tuning protocol and evaluation were built together.

## Current status

**Complete.** The shared pipeline, four neural models and four baselines are
implemented; all 80 tuning trials and the three-seed reruns finished on
October 16, 2026; the frozen models were scored **once** on the test set on
November 29, 2026 (`scripts/evaluate_test.py`).

Final test results (macro-F1; networks are mean +/- sample SD over seeds 42, 123, 2026):

| Method | Validation | Test | Test balanced acc. |
| --- | ---: | ---: | ---: |
| Transformer | 0.666 +/- 0.006 | **0.604 +/- 0.004** | 0.632 |
| MLP | 0.662 +/- 0.007 | 0.596 +/- 0.005 | 0.614 |
| LSTM | 0.659 +/- 0.002 | 0.592 +/- 0.003 | 0.619 |
| 1D CNN | 0.661 +/- 0.007 | 0.591 +/- 0.004 | 0.626 |
| Multinomial logistic | 0.635 | 0.576 | 0.600 |
| Repeat last move | 0.370 | 0.361 | 0.365 |
| Always stable | 0.305 | 0.292 | 0.333 |

Full test metrics (per class, confusion matrices, every seed):
[`results/2026-11-29/test_results.json`](results/2026-11-29/test_results.json).
See also [tuned results](docs/tuning_results.md), [reproduction protocol](docs/tuning_protocol.md)
and [versioned experiment records](results/2026-10-16/README.md).

## Quick start (full reproduction)

```sh
python -m venv .venv
. .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-training.txt  # NumPy + PyTorch 2.6.0 (CPU)
python -m unittest discover -s tests -v             # 35 tests
# download https://donnees.roulez-eco.fr/opendata/annee/2025 and save as data/2025.zip
python scripts/build_features.py --archive data/2025.zip   # -> data/processed_v1/
python scripts/strong_baselines.py --output artifacts/strong_baselines_v3
python scripts/tune_models.py                       # 80 trials + 3-seed reruns -> artifacts/tuning_v1/
python scripts/evaluate_test.py                     # one-time test scoring -> artifacts/test_v1/
```

The dataset, generated arrays and model weights are **not** included in the
submission ZIP or in Git; the commands above regenerate them (CPU only, about
50 minutes for the full search on four threads). Every script refuses to
overwrite an existing output folder.

## Dataset and sample definition

- Official French 2025 fuel-price archive; E10, E85, SP95 and SP98 only.
- Group by station and fuel; remove exact duplicates and all events with
  conflicting prices at the same timestamp, then sort by time.
- Split raw events first: Jan--Aug train, Sep--Oct validation, Nov--Dec test.
- Use 14 input events followed by one target, advancing by 15 events.
- No overlapping samples or histories crossing split boundaries.
- Down: change < -EUR 0.01; stable: within +/- EUR 0.01 inclusive; up: > EUR 0.01.
- 40 named attributes are implemented: 9 event channels and 31 context values.
  Three planned station-metadata fields are excluded because their historical
  availability cannot be established from this annual snapshot.

Verified cleaned counts:

| Split | Samples | Down | Stable | Up |
| --- | ---: | ---: | ---: | ---: |
| Training | 142,818 | 15,424 | 114,028 | 13,366 |
| Validation | 31,984 | 2,442 | 26,985 | 2,557 |
| Test | 31,362 | 3,261 | 24,377 | 3,724 |

The archive SHA-256 and complete feature manifest are recorded in the dated
results snapshot. Three excluded metadata fields and the two conflicting price
records are explained in `docs/feature_pipeline.md`.

## Environment

Python 3.10+ is required. Use an isolated Python environment and install
`requirements-training.txt` for the full suite and models. The verified local
runs used Python 3.10.12, NumPy 1.26.4 and PyTorch 2.6.0+cpu with four CPU threads.
For closer reproduction, use these versions; the requirements permit other
compatible NumPy versions. No API key is required.

## Count samples

Requires Python 3.10+; the counter uses only the standard library.

```sh
python scripts/count_french_sequences.py
```

The command downloads the archive into temporary storage and prints JSON.
On Windows, download the archive first and pass it with `--archive data/2025.zip`.
Alternatively, use an existing archive and save the results:

```sh
python scripts/count_french_sequences.py --archive data/2025.zip > data/counts_2025.json
python -m unittest discover -s tests -v
```

Do not commit raw archives, generated datasets, credentials or model weights.

## Build shared inputs and validation baselines

The feature builder needs NumPy; the complete test suite also needs PyTorch.
Install the project dependencies, then run from this folder:

```sh
python -m pip install -r requirements-training.txt
python -m unittest discover -s tests -v
python scripts/build_features.py --archive data/2025.zip
python scripts/evaluate_baselines.py
```

The build writes scaled `train.npz`, `validation.npz`, `test.npz` and a manifest
to `data/processed_v1/`. Each file contains `dynamic` (N,14,9), `context` (N,31),
`y`, sample IDs and audit metadata. For an MLP, use `flat_inputs(dynamic, context)`
from `scripts/build_features.py`, giving (N,157); other architectures consume
the same sequence plus context. Never feed audit IDs or target timestamps to
models. The scaler and class weights are fitted on training data only.

Baseline results go to `artifacts/baseline_validation.json`. Test evaluation is
disabled by default here; final test scoring uses `scripts/evaluate_test.py`. Both commands
refuse to overwrite existing outputs; use a new output path for another build.

## Train the initial MLP

In a Python environment with PyTorch installed:

```sh
python -m pip install -r requirements-training.txt
python -m unittest discover -s tests -v
python scripts/train_mlp.py
```

This uses shared train/validation files only, and runs seeds 42, 123 and 2026.
Outputs go to `artifacts/mlp_v1/`: one checkpoint and validation-prediction file
per seed, learning histories, settings/provenance, and `results.json` with
mean/sample-SD metrics. Existing runs are never overwritten. Test metrics are
not exposed by this trainer. See `docs/mlp_experiment.md` for budget and limits.

## Train the temporal 1D CNN

```sh
python scripts/train_cnn.py --output artifacts/cnn_v1
```

Uses the same validated inputs and seeded training loop as MLP. The sequence is
reshaped to (N,9,14) for temporal convolutions, then fused with the same context
values. Budgets, class weights, optimizer and checkpoint metric match MLP.
Results/checkpoints are local under `artifacts/cnn_v1/`; test is not evaluated.
See `docs/cnn_experiment.md` for architecture and results.

## Train the LSTM

```sh
python scripts/train_lstm.py --output artifacts/lstm_v1
```

The LSTM restores the same ordered sequence, reads it with a recurrent layer,
and joins the final hidden state with the same context. It uses the same shared
training/validation protocol. See `docs/lstm_experiment.md` for details.

## Train the Transformer

```sh
python scripts/train_transformer.py --output artifacts/transformer_v1
```

Uses sinusoidal event-position encoding and two small attention encoder layers,
then joins the last observed token with the shared context. Inputs, seeds and
training limits match the other models. See `docs/transformer_experiment.md`
and `docs/validation_comparison.md` for results and limitations.

## Stronger baselines and shared tuning

```sh
python scripts/strong_baselines.py --output artifacts/strong_baselines_v3
python scripts/tune_models.py
```

The fixed plan runs 20 validation-only trials per model, compares weighted
cross-entropy with focal loss, and repeats each selected configuration with three
seeds. Completed searches can resume with the same command. See
`docs/tuning_protocol.md` for budgets, provenance and limitations.
All 80 trials and the selected three-seed reruns are complete locally; see
`docs/tuning_results.md` and `docs/strong_baseline_results.md`.

Note: everything under `artifacts/` (checkpoints, predictions and per-run
reports mentioned in `docs/`) is generated locally by these commands and is not
included in the repository. The small JSON summaries that back every reported
number are versioned under `results/`.

## Final test evaluation (run once)

```sh
python scripts/evaluate_test.py
```

Loads the 12 frozen checkpoints from `artifacts/tuning_v1/*/selected_three_seeds/`
and the logistic baseline from `artifacts/strong_baselines_v3/`, checks every
checkpoint hash, and confirms each model **exactly reproduces its saved validation
predictions** before opening `test.npz`. It then scores all models and baselines
(the previous-move rule is recomputed from the raw archive) and writes
`artifacts/test_v1/results.json` plus per-seed test predictions. Nothing is trained,
tuned or thresholded on test data, and the script refuses to run if
`artifacts/test_v1/` already exists. A copy of the results is versioned at
`results/2026-11-29/test_results.json`.

## Layout

```text
configs/project.json              shared task and evaluation settings
data/README.md                    source and local-data instructions
docs/course_project_design.md     approved design; 40 implemented attributes
models/README.md                  model comparison and ownership plan
scripts/count_french_sequences.py reproducible sample counter
scripts/build_features.py         shared feature construction and scaling
scripts/evaluate_baselines.py     validation baseline metrics
scripts/train_mlp.py              seeded MLP training and early stopping
models/mlp.py                     MLP architecture
scripts/train_cnn.py              temporal CNN with shared training protocol
models/cnn_1d.py                  temporal convolutions plus context head
scripts/train_lstm.py             LSTM with shared training protocol
models/lstm.py                   LSTM plus context head
scripts/train_transformer.py      Transformer with shared training protocol
models/transformer.py             positional encoding, attention and context head
tests/test_count_french_sequences.py  counting and boundary checks
tests/test_feature_pipeline.py    leakage, representation and metric checks
tests/test_mlp.py                 learning, reproducibility and checkpoint checks
tests/test_cnn.py                 temporal axis, budgets and learning checks
tests/test_lstm.py                event ordering, budgets and learning checks
tests/test_transformer.py         positions, budgets, learning and reload checks
scripts/strong_baselines.py       previous movement and logistic regression
scripts/tune_models.py            equal-budget 20-trial-per-model search
scripts/evaluate_test.py          one-time frozen-model test evaluation
configs/tuning.json               fixed paired CE/focal search plan
tests/test_tuning_baselines.py    focal math, boundaries, solver and resume checks
results/2026-10-16/               versioned metrics, provenance and configurations
results/2026-11-29/               final one-time test results
```

Primary metric: macro-F1; also report per-class precision/recall/F1/support,
balanced accuracy, confusion matrices, and majority/stable baselines. Preprocessing
is fit on training only; validation is used for tuning; test was used once, after
all choices were frozen. Run each model with seeds 42, 123 and 2026, reporting
mean and standard deviation.

Source: https://www.prix-carburants.gouv.fr/index.php/rubrique/opendata/

## AI disclosure

AI coding assistants (OpenAI Codex, Anthropic Claude) helped with implementation,
testing and documentation. All experiments were designed, run and verified by the
team, and every reported number comes from our saved results.
