"""Validation-only previous-movement and multinomial logistic baselines."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import platform
import time
import zipfile

import numpy as np
import torch
from torch import nn

from build_features import CLASSES, iter_blocks, sha256_file
from count_french_sequences import class_name, largest_member
from evaluate_baselines import classification_metrics
from train_mlp import load_train_validation, predict


def previous_movement(history, threshold):
    # Exact prices avoid reversing a rounded/scaled float near the cent boundary.
    return CLASSES.index(class_name(history[-1][1] - history[-2][1], threshold))


def fit_logistic(inputs, labels, weights, l2=0.0001, max_iter=1000):
    if l2 <= 0 or max_iter < 1:
        raise ValueError("Use positive L2 and iteration limits.")
    torch.set_num_threads(4)
    inputs, weights = inputs.double(), weights.double()
    model = nn.Linear(inputs.shape[1], 3).double()
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    # Full-batch L-BFGS in float64 so the convex logistic objective converges to
    # the gradient tolerance; weights start at zero, so the fit is deterministic.
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=max_iter, history_size=10,
                                 tolerance_grad=1e-6, tolerance_change=1e-12,
                                 line_search_fn="strong_wolfe")
    calls = []
    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(inputs), labels, weight=weights)
        loss = loss + 0.5 * l2 * model.weight.square().sum()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite logistic objective.")
        loss.backward()
        calls.append(float(loss.detach()))
        return loss
    started = time.perf_counter()
    optimizer.step(closure)
    final = float(closure().detach())
    gradient = max(float(p.grad.abs().max()) for p in model.parameters())
    iterations = optimizer.state[model.weight]["n_iter"]
    return model, {"solver": "full-batch LBFGS with strong-Wolfe line search",
                   "l2": l2, "max_iter": max_iter, "iterations": iterations,
                   "dtype": "float64", "gradient_tolerance": 1e-6,
                   "gradient_tolerance_met": gradient <= 1e-6,
                   "closure_calls": len(calls), "initial_objective": calls[0],
                   "final_objective": final, "max_abs_gradient": gradient,
                   "reached_iteration_limit": iterations >= max_iter,
                   "seconds": time.perf_counter() - started}


def run(data_dir, archive, output, max_iter=1000):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new output directory.")
    manifest, arrays, weights = load_train_validation(data_dir)
    # Check the exact raw source used by the feature builder.
    if sha256_file(archive) != manifest["archive_sha256"]:
        raise ValueError("Archive hash mismatch.")
    with np.load(Path(data_dir) / "validation.npz", allow_pickle=False) as data:
        ids = data["sample_id"].tolist()
    by_id = {}
    with zipfile.ZipFile(archive) as zipped:
        with zipped.open(largest_member(zipped)) as stream:
            for split, sample_id, station, fuel, history, target in iter_blocks(stream, manifest["config"]):
                if split == "validation":
                    by_id[sample_id] = previous_movement(history, Decimal(manifest["config"]["threshold_eur"]))
    if set(by_id) != set(ids):
        raise ValueError("Raw-history and processed validation sample IDs differ.")
    movement = np.asarray([by_id[x] for x in ids], dtype=np.int64)
    print("Previous-movement predictions aligned to all validation samples.", flush=True)
    model, fit = fit_logistic(*arrays["train"], weights, max_iter=max_iter)
    logistic = predict(model, arrays["validation"][0].double(), 512)
    y = arrays["validation"][1].numpy()
    majority = int(torch.bincount(arrays["train"][1], minlength=3).argmax())
    predictions = {"stable": np.full(len(y), 1), "majority": np.full(len(y), majority),
                   "previous_movement": movement, "multinomial_logistic": logistic}
    report = {"split": "validation", "test_evaluated": False,
              "manifest_sha256": sha256_file(Path(data_dir) / "manifest.json"),
              "archive_sha256": sha256_file(archive), "classes": list(CLASSES),
              "class_weights": weights.tolist(), "fit": fit,
              "logistic_definition": "softmax linear model; training-weighted mean cross-entropy + L2/2; intercept unpenalized; no validation fitting",
              "environment": {"python": platform.python_version(), "torch": str(torch.__version__)},
              "source_sha256": {p: sha256_file(Path(__file__).resolve().parents[1] / p)
                                for p in ("scripts/strong_baselines.py", "scripts/build_features.py",
                                          "scripts/count_french_sequences.py", "scripts/train_mlp.py",
                                          "scripts/evaluate_baselines.py")},
              "metrics": {name: classification_metrics(y, pred) for name, pred in predictions.items()}}
    output.mkdir(parents=True)
    for name, pred in predictions.items():
        np.save(output / (name + "_validation_predictions.npy"), pred)
    checkpoint = output / "logistic.pt"
    torch.save({"state_dict": model.state_dict(), "input_width": arrays["train"][0].shape[1],
                "manifest_sha256": report["manifest_sha256"], "classes": list(CLASSES),
                "fit": fit}, checkpoint)
    report["checkpoint_sha256"] = sha256_file(checkpoint)
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed_v1"))
    parser.add_argument("--archive", type=Path, default=Path("data/2025.zip"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/strong_baselines_v1"))
    parser.add_argument("--max-iter", type=int, default=1000)
    args = parser.parse_args()
    report = run(args.data, args.archive, args.output, args.max_iter)
    print(json.dumps({k: v["macro_f1"] for k, v in report["metrics"].items()}, indent=2))
