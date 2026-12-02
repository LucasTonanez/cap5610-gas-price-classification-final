"""One-time final TEST evaluation of frozen tuned models and fixed baselines.

Nothing is trained or selected here. Every checkpoint is hash-checked and must
exactly reproduce its saved validation predictions before test data is opened.
Refuses to run if the output already exists, so the test set is scored once.
"""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import platform
import sys
import zipfile

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.mlp import MLP
from build_features import CLASSES, flat_inputs, iter_blocks, sha256_file
from count_french_sequences import largest_member
from evaluate_baselines import classification_metrics
from strong_baselines import previous_movement
from train_mlp import load_train_validation, predict
from train_cnn import create_cnn
from train_lstm import create_lstm
from train_transformer import create_transformer

FACTORIES = {"mlp": None, "cnn_1d": create_cnn, "lstm": create_lstm,
             "transformer": create_transformer}
METRICS = ("macro_f1", "accuracy", "balanced_accuracy")


def load_split(data_dir, manifest, split):
    path = Path(data_dir) / f"{split}.npz"
    if sha256_file(path) != manifest["splits"][split]["file_sha256"]:
        raise ValueError(f"Data hash mismatch: {split}")
    with np.load(path, allow_pickle=False) as data:
        inputs = flat_inputs(data["dynamic"], data["context"])
        labels = data["y"].astype(np.int64)
        ids = data["sample_id"].tolist()
    expected = manifest["splits"][split]
    if inputs.shape != (expected["samples"], manifest["mlp_input_width"]):
        raise ValueError("Unexpected input dimensions.")
    if hashlib.sha256("\n".join(ids).encode()).hexdigest() != expected["sample_ids_sha256"]:
        raise ValueError("Sample ID mismatch.")
    if not np.all(np.isfinite(inputs)) or not np.all(np.isin(labels, [0, 1, 2])):
        raise ValueError("Invalid arrays.")
    return torch.from_numpy(inputs.astype(np.float32)), labels, ids


def build_model(name, width, config):
    if FACTORIES[name] is None:
        return MLP(width, tuple(config["hidden_sizes"]), config["dropout"])
    return FACTORIES[name](width, config)


def summarize(values):
    return {"mean": float(np.mean(values)), "sample_std": float(np.std(values, ddof=1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed_v1"))
    parser.add_argument("--archive", type=Path, default=Path("data/2025.zip"))
    parser.add_argument("--tuning", type=Path, default=Path("artifacts/tuning_v1"))
    parser.add_argument("--baselines", type=Path, default=Path("artifacts/strong_baselines_v3"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/test_v1"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Test results already exist; the test set is scored once.")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    manifest, arrays, _ = load_train_validation(args.data)
    x_val, y_val = arrays["validation"][0], arrays["validation"][1].numpy()
    width = manifest["mlp_input_width"]

    # ---- Stage 1: load and verify every frozen model on VALIDATION only.
    loaded = {}
    for name in FACTORIES:
        folder = args.tuning / name / "selected_three_seeds"
        report = json.loads((folder / "results.json").read_text())
        for run in report["runs"]:
            seed = run["seed"]
            ckpt = folder / f"seed_{seed}.pt"
            if sha256_file(ckpt) != run["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint hash mismatch: {name} seed {seed}")
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
            model = build_model(name, width, saved["config"])
            model.load_state_dict(saved["state_dict"])
            val_pred = predict(model, x_val, 512)
            expected = np.load(folder / f"validation_predictions_seed_{seed}.npy")
            if not np.array_equal(val_pred, expected):
                raise ValueError(f"Validation predictions not reproduced: {name} seed {seed}")
            loaded.setdefault(name, []).append((seed, model, run))
        print(f"{name}: 3 checkpoints verified on validation", flush=True)
    logistic_saved = torch.load(args.baselines / "logistic.pt", map_location="cpu", weights_only=True)
    logistic = nn.Linear(width, 3).double()
    logistic.load_state_dict(logistic_saved["state_dict"])
    if not np.array_equal(predict(logistic, x_val.double(), 512),
                          np.load(args.baselines / "multinomial_logistic_validation_predictions.npy")):
        raise ValueError("Logistic validation predictions not reproduced.")
    print("logistic baseline verified on validation", flush=True)

    # ---- Stage 2: open TEST once and score everything.
    x_test, y_test, test_ids = load_split(args.data, manifest, "test")
    if sha256_file(args.archive) != manifest["archive_sha256"]:
        raise ValueError("Archive hash mismatch.")
    by_id = {}
    threshold = Decimal(manifest["config"]["threshold_eur"])
    with zipfile.ZipFile(args.archive) as zipped:
        with zipped.open(largest_member(zipped)) as stream:
            for split, sample_id, _s, _f, history, _t in iter_blocks(stream, manifest["config"]):
                if split == "test":
                    by_id[sample_id] = previous_movement(history, threshold)
    if set(by_id) != set(test_ids):
        raise ValueError("Raw-history and processed test sample IDs differ.")
    majority = int(np.bincount(arrays["train"][1].numpy(), minlength=3).argmax())
    baseline_preds = {
        "stable": np.full(len(y_test), CLASSES.index("stable")),
        "majority": np.full(len(y_test), majority),
        "previous_movement": np.asarray([by_id[i] for i in test_ids], dtype=np.int64),
        "multinomial_logistic": predict(logistic, x_test.double(), 512)}
    args.output.mkdir(parents=True)
    result = {"split": "test", "test_evaluated": True, "classes": list(CLASSES),
              "test_samples": int(len(y_test)),
              "test_class_counts": np.bincount(y_test, minlength=3).tolist(),
              "manifest_sha256": sha256_file(args.data / "manifest.json"),
              "note": "Frozen Oct-16 selections; no training, tuning or thresholding on test.",
              "environment": {"python": platform.python_version(), "torch": torch.__version__,
                              "device": "cpu"},
              "baselines": {}, "models": {}}
    for name, pred in baseline_preds.items():
        np.save(args.output / f"baseline_{name}_test_predictions.npy", pred)
        result["baselines"][name] = classification_metrics(y_test, pred)
    for name, runs in loaded.items():
        entry = {"runs": []}
        for seed, model, run in runs:
            pred = predict(model, x_test, 512)
            np.save(args.output / f"{name}_seed_{seed}_test_predictions.npy", pred)
            entry["runs"].append({"seed": seed, "checkpoint_sha256": run["checkpoint_sha256"],
                                  "validation_macro_f1": run["validation"]["macro_f1"],
                                  "test": classification_metrics(y_test, pred)})
        entry["summary"] = {m: summarize([r["test"][m] for r in entry["runs"]]) for m in METRICS}
        entry["per_class_f1_mean"] = {c: float(np.mean([r["test"]["per_class"][c]["f1"] for r in entry["runs"]]))
                                      for c in CLASSES}
        result["models"][name] = entry
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"baselines": {k: round(v["macro_f1"], 5) for k, v in result["baselines"].items()},
                      "models": {k: {m: round(v["summary"][m]["mean"], 5) for m in METRICS}
                                 for k, v in result["models"].items()}}, indent=2))


if __name__ == "__main__":
    main()
