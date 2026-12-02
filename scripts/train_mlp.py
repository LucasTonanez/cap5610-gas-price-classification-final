"""Train three reproducible MLP seeds using train/validation only; never opens test."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.mlp import MLP
from build_features import CLASSES, flat_inputs, sha256_file
from evaluate_baselines import classification_metrics


def validate_settings(settings):
    for key in ("batch_size", "max_epochs", "patience", "cpu_threads"):
        if not isinstance(settings[key], int) or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ("learning_rate", "max_seconds_per_seed"):
        if not np.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"{key} must be finite and positive.")
    if not 0 <= settings["dropout"] < 1 or not settings["hidden_sizes"]:
        raise ValueError("Use hidden layers and dropout in [0,1).")
    if any(not isinstance(n, int) or n < 1 for n in settings["hidden_sizes"]):
        raise ValueError("Hidden widths must be positive integers.")
    if settings.get("loss", "cross_entropy") not in ("cross_entropy", "focal"):
        raise ValueError("Loss must be cross_entropy or focal.")
    gamma = settings.get("focal_gamma", 2.)
    if not np.isfinite(gamma) or gamma < 0:
        raise ValueError("Focal gamma must be finite and nonnegative.")
    for key in ("weight_decay", "min_improvement"):
        if not np.isfinite(settings[key]) or settings[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative.")


def focal_losses(logits, labels, weights=None, gamma=2.):
    """Unreduced focal loss: alpha_y * (1-p_y)^gamma * -log(p_y)."""
    log_probability = torch.log_softmax(logits, dim=1).gather(1, labels[:, None]).squeeze(1)
    losses = -(1 - log_probability.exp()).pow(gamma) * log_probability
    return losses if weights is None else losses * weights[labels]


def load_train_validation(data_dir):
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    if manifest["classes"] != list(CLASSES):
        raise ValueError("Unexpected class mapping.")
    arrays = {}
    for split in ("train", "validation"):
        path = data_dir / f"{split}.npz"
        if sha256_file(path) != manifest["splits"][split]["file_sha256"]:
            raise ValueError(f"Data hash mismatch: {split}")
        with np.load(path, allow_pickle=False) as data:
            inputs = flat_inputs(data["dynamic"], data["context"])
            labels = data["y"].copy()
            ids = data["sample_id"].tolist()
        expected = manifest["splits"][split]
        if inputs.shape != (expected["samples"], manifest["mlp_input_width"]):
            raise ValueError("Unexpected input dimensions.")
        if (not np.all(np.isfinite(inputs)) or labels.shape != (len(inputs),)
                or labels.dtype.kind not in "iu" or not np.all(np.isin(labels, [0, 1, 2]))):
            raise ValueError("Invalid feature/label arrays.")
        if hashlib.sha256("\n".join(ids).encode()).hexdigest() != expected["sample_ids_sha256"]:
            raise ValueError("Sample ID mismatch.")
        arrays[split] = (torch.from_numpy(inputs.astype(np.float32)),
                         torch.from_numpy(labels.astype(np.int64)))
    # Recompute from TRAINING labels, not validation/test or unchecked metadata.
    counts = np.bincount(arrays["train"][1].numpy(), minlength=3)
    if np.any(counts == 0):
        raise ValueError("Training needs all three classes.")
    # Inverse-frequency class weights N / (3 * N_c): rare down/up classes count more.
    weights = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32)
    return manifest, arrays, weights


def predict(model, inputs, batch_size):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for batch in inputs.split(batch_size):
            outputs.append(model(batch).argmax(dim=1))
    return torch.cat(outputs).numpy()


def train_one(train, validation, weights, settings, seed, model_factory=None):
    validate_settings(settings)
    torch.set_num_threads(settings["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    x_train, y_train = train
    x_val, y_val = validation
    model = (MLP(x_train.shape[1], tuple(settings["hidden_sizes"]), settings["dropout"])
             if model_factory is None else model_factory(x_train.shape[1], settings))
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    criterion = nn.CrossEntropyLoss(
        weight=weights if settings["class_weighted_loss"] else None, reduction="none")
    history, best_state = [], None
    best_score, best_epoch, stale = -1., 0, 0
    started = time.perf_counter()
    stop_reason = "max_epochs"
    # Train for up to max_epochs. After each epoch, score validation macro-F1;
    # keep the best weights and stop early after `patience` epochs without a gain
    # of at least `min_improvement`, or when the time budget is used up.
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(x_train))
        total_loss = 0.
        for indices in order.split(settings["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_train[indices])
            losses = (focal_losses(logits, y_train[indices],
                                   weights if settings["class_weighted_loss"] else None,
                                   settings.get("focal_gamma", 2.))
                      if settings.get("loss", "cross_entropy") == "focal"
                      else criterion(logits, y_train[indices]))
            loss = losses.mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss.")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        predictions = predict(model, x_val, settings["batch_size"])
        metrics = classification_metrics(y_val.numpy(), predictions)
        score = metrics["macro_f1"]
        history.append({"epoch": epoch, "train_weighted_loss": total_loss / len(x_train),
                        "validation_macro_f1": score, "validation_accuracy": metrics["accuracy"],
                        "elapsed_seconds": time.perf_counter() - started})
        print(f"seed={seed} epoch={epoch} loss={total_loss / len(x_train):.4f} "
              f"val_macro_f1={score:.4f}", flush=True)
        if score > best_score + settings["min_improvement"]:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= settings["patience"]:
            stop_reason = "early_stopping"
            break
        if time.perf_counter() - started >= settings["max_seconds_per_seed"]:
            stop_reason = "time_budget_after_epoch"
            break
    # Restore the best validation checkpoint, not the last epoch's weights.
    model.load_state_dict(best_state)
    final_predictions = predict(model, x_val, settings["batch_size"])
    result = {"seed": seed, "best_epoch": best_epoch, "epochs_run": len(history),
              "seconds": time.perf_counter() - started, "stop_reason": stop_reason,
              "parameters": sum(p.numel() for p in model.parameters()),
              "validation": classification_metrics(y_val.numpy(), final_predictions),
              "history": history}
    return model, result, final_predictions


def run(data_dir, config_path, output_dir, model_name="mlp", model_factory=None,
        source_files=("models/mlp.py", "scripts/train_mlp.py")):
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("Output directory exists; choose a new run directory.")
    settings = json.loads(Path(config_path).read_text())
    validate_settings(settings)
    manifest, arrays, weights = load_train_validation(data_dir)
    seeds = manifest["config"]["seeds"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Use multiple distinct seeds.")
    output_dir.mkdir(parents=True)
    report = {"model": model_name, "status": "initial fixed-configuration validation experiment",
              "config": settings, "test_evaluated": False,
              "manifest_sha256": sha256_file(Path(data_dir) / "manifest.json"),
              "config_sha256": sha256_file(config_path),
              "source_sha256": {p: sha256_file(Path(__file__).resolve().parents[1] / p)
                                for p in source_files},
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "torch": torch.__version__, "device": "cpu",
                              "processor": platform.processor(), "platform": platform.platform()},
              "class_weights": weights.tolist(), "runs": []}
    for seed in seeds:
        model, result, predictions = train_one(arrays["train"], arrays["validation"],
                                                weights, settings, seed, model_factory)
        checkpoint = output_dir / f"seed_{seed}.pt"
        torch.save({"state_dict": model.state_dict(), "input_width": manifest["mlp_input_width"],
                    "config": settings, "classes": list(CLASSES), "seed": seed,
                    "model": model_name,
                    "manifest_sha256": report["manifest_sha256"]}, checkpoint)
        result["checkpoint_sha256"] = sha256_file(checkpoint)
        np.save(output_dir / f"validation_predictions_seed_{seed}.npy", predictions)
        report["runs"].append(result)
        (output_dir / "progress.json").write_text(json.dumps(report, indent=2) + "\n")
    report["summary"] = {}
    for metric in ("macro_f1", "accuracy", "balanced_accuracy"):
        values = [r["validation"][metric] for r in report["runs"]]
        report["summary"][metric] = {"mean": float(np.mean(values)),
                                      "sample_std": float(np.std(values, ddof=1))}
    train_labels = arrays["train"][1].numpy()
    majority = int(np.bincount(train_labels, minlength=3).argmax())
    report["majority_baseline_validation"] = classification_metrics(
        arrays["validation"][1].numpy(), np.full(len(arrays["validation"][1]), majority))
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed_v1"))
    parser.add_argument("--config", type=Path, default=Path("configs/mlp.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/mlp_v1"))
    args = parser.parse_args()
    report = run(args.data, args.config, args.output)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
