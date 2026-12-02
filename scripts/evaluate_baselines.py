"""Evaluate fixed majority/stable baselines on validation; test is opt-in."""

import argparse
import json
from pathlib import Path

import numpy as np

from build_features import CLASSES, sha256_file


def classification_metrics(y_true, y_pred):
    actual, predicted = np.asarray(y_true), np.asarray(y_pred)
    if (actual.ndim != 1 or actual.shape != predicted.shape or not len(actual)
            or not np.all(np.isin(actual, [0, 1, 2]))
            or not np.all(np.isin(predicted, [0, 1, 2]))):
        raise ValueError("Expected nonempty matching vectors with class IDs 0, 1, 2.")
    # Confusion matrix in one pass: pair (actual a, predicted p) maps to cell a*3+p,
    # so counting those codes and reshaping to 3x3 gives rows = actual, cols = predicted.
    matrix = np.bincount(actual.astype(int) * 3 + predicted.astype(int), minlength=9).reshape(3, 3)
    # Row sums = true examples per class (support); column sums = predictions per
    # class; the diagonal = correct predictions (true positives) per class.
    support = matrix.sum(axis=1)
    positives = matrix.sum(axis=0)
    tp = matrix.diagonal()
    precision = np.divide(tp, positives, out=np.zeros(3, dtype=float), where=positives != 0)
    recall = np.divide(tp, support, out=np.zeros(3, dtype=float), where=support != 0)
    f1 = np.divide(2 * tp, support + positives, out=np.zeros(3, dtype=float),
                   where=support + positives != 0)
    return {
        "accuracy": float(tp.sum() / support.sum()),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "confusion_matrix_actual_rows_predicted_columns": matrix.tolist(),
        "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                              "f1": float(f1[i]), "support": int(support[i])}
                      for i, name in enumerate(CLASSES)},
        "zero_division_policy": "Precision/recall/F1 use zero when denominator is zero.",
    }


def evaluate(data_dir, include_test=False):
    data_dir = Path(data_dir)
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["classes"] != list(CLASSES):
        raise ValueError("Unexpected class order.")
    def labels(split):
        path = data_dir / f"{split}.npz"
        if sha256_file(path) != manifest["splits"][split]["file_sha256"]:
            raise ValueError(f"Data hash mismatch: {split}")
        with np.load(path, allow_pickle=False) as data:
            return data["y"]
    train = labels("train")
    majority = int(np.bincount(train, minlength=3).argmax())
    report = {"manifest_sha256": sha256_file(manifest_path),
              "majority_class_from_training": CLASSES[majority],
              "deterministic": True, "multiple_seeds_required": False,
              "test_evaluated": include_test, "splits": {}}
    for split in (["validation", "test"] if include_test else ["validation"]):
        y = labels(split)
        report["splits"][split] = {
            "majority_class": classification_metrics(y, np.full(y.shape, majority)),
            "stable": classification_metrics(y, np.full(y.shape, CLASSES.index("stable"))),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed_v1"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/baseline_validation.json"))
    parser.add_argument("--include-test", action="store_true",
                        help="Only use for final reporting after model choices are fixed.")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Report exists; choose a new --output path.")
    report = evaluate(args.data, args.include_test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
