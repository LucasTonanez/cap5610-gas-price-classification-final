"""Equal-budget validation-only search, followed by three-seed selected runs."""
import argparse
import contextlib
import copy
import json
from pathlib import Path

import numpy as np
import torch

from build_features import sha256_file
from train_mlp import load_train_validation, run, train_one, validate_settings
from train_cnn import create_cnn
from train_lstm import create_lstm
from train_transformer import create_transformer

FACTORIES = {"mlp": None, "cnn_1d": create_cnn, "lstm": create_lstm,
             "transformer": create_transformer}
SOURCES = ("scripts/tune_models.py", "scripts/train_mlp.py", "scripts/train_cnn.py",
           "scripts/train_lstm.py", "scripts/train_transformer.py", "scripts/build_features.py",
           "scripts/evaluate_baselines.py", "scripts/count_french_sequences.py", "models/mlp.py", "models/cnn_1d.py",
           "models/lstm.py", "models/transformer.py")
BUDGET_KEYS = ("max_epochs", "max_seconds_per_seed", "patience", "min_improvement",
               "batch_size", "cpu_threads", "class_weighted_loss")


def validate_plan(plan):
    if set(plan["models"]) != set(FACTORIES) or plan["trials_per_model"] != 20:
        raise ValueError("Use all four models and exactly 20 trials each.")
    if type(plan["search_seed"]) is not int or plan["search_seed"] < 0:
        raise ValueError("Use a nonnegative fixed search seed.")
    first = plan["models"]["mlp"][0]
    for name, trials in plan["models"].items():
        if len(trials) != 20 or len({json.dumps(t, sort_keys=True) for t in trials}) != 20:
            raise ValueError("Need 20 distinct configurations per model.")
        for settings in trials:
            validate_settings(settings)
            if any(settings[k] != first[k] for k in BUDGET_KEYS):
                raise ValueError("All trials must share budget caps and weighting policy.")
        # Ten matched CE/focal pairs, not different budgets for each loss.
        for a, b in zip(trials[::2], trials[1::2]):
            if a["loss"] != "cross_entropy" or b["loss"] != "focal":
                raise ValueError("Expected matched cross-entropy/focal pairs.")
            if {k:v for k,v in a.items() if k != "loss"} != {k:v for k,v in b.items() if k != "loss"}:
                raise ValueError("Loss pairs must otherwise match.")


def select_trial(records):
    if not records:
        raise ValueError("Cannot select an empty search.")
    return max(records, key=lambda r: (r["result"]["validation"]["macro_f1"], -r["trial"]))


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n")
    temporary.replace(path)


def tune(data_dir, plan_path, output, stage="all", model_names=None):
    output, plan_path = Path(output), Path(plan_path)
    plan = json.loads(plan_path.read_text())
    validate_plan(plan)
    manifest, arrays, weights = load_train_validation(data_dir)
    root = Path(__file__).resolve().parents[1]
    identity = {"manifest_sha256": sha256_file(Path(data_dir) / "manifest.json"),
                "plan_sha256": sha256_file(plan_path),
                "source_sha256": {p: sha256_file(root / p) for p in SOURCES}}
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / "identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError("Resume refused: source, dataset or plan changed; use a new output.")
    else:
        if list(output.iterdir()):
            raise ValueError("Nonempty output without provenance; use a new output.")
        write_json(identity_path, identity)
        write_json(output / "plan.json", plan)
    existing_summary = output / "summary.json"
    summaries = (json.loads(existing_summary.read_text())["models"]
                 if existing_summary.exists() else {})
    # For each model: run (or reload) its 20 predeclared trials with the search
    # seed, pick the best by validation macro-F1, then rerun that setting with the
    # three final seeds. Saved trials are reused only if their hashes still match.
    for name in (model_names or list(FACTORIES)):
        trials = plan["models"][name]
        folder = output / name
        folder.mkdir(exist_ok=True)
        records = []
        for index, settings in enumerate(trials):
            path = folder / f"trial_{index:02d}.json"
            if path.exists():
                record = json.loads(path.read_text())
                if record["config"] != settings or record["trial"] != index:
                    raise ValueError("Saved trial configuration mismatch.")
                checkpoint = folder / f"trial_{index:02d}.pt"
                predictions_path = folder / f"trial_{index:02d}_validation.npy"
                if (sha256_file(checkpoint) != record["checkpoint_sha256"]
                        or sha256_file(predictions_path) != record["predictions_sha256"]):
                    raise ValueError("Saved trial artifact hash mismatch.")
                records.append(record)
                continue
            if stage == "final":
                raise ValueError("Final stage requires every search trial to be completed.")
            print(f"{name}: trial {index+1}/20 ({settings['loss']})", flush=True)
            with (folder / f"trial_{index:02d}.log").open("w") as log:
                with contextlib.redirect_stdout(log):
                    model, result, predictions = train_one(
                        arrays["train"], arrays["validation"], weights,
                        settings, plan["search_seed"], FACTORIES[name])
            checkpoint = folder / f"trial_{index:02d}.pt"
            torch.save({"state_dict": model.state_dict(), "config": settings,
                        "model": name, "seed": plan["search_seed"],
                        "manifest_sha256": identity["manifest_sha256"]}, checkpoint)
            np.save(folder / f"trial_{index:02d}_validation.npy", predictions)
            record = {"trial": index, "seed": plan["search_seed"], "config": settings,
                      "result": result, "checkpoint_sha256": sha256_file(checkpoint),
                      "predictions_sha256": sha256_file(folder / f"trial_{index:02d}_validation.npy")}
            write_json(path, record)
            records.append(record)
            print(f"  macro-F1={result['validation']['macro_f1']:.5f}; "
                  f"{result['epochs_run']} epochs; {result['seconds']:.1f}s", flush=True)
        best = select_trial(records)
        selected = folder / "selected_config.json"
        write_json(selected, best["config"])
        summary = {"selected_trial": best["trial"], "search_seed": plan["search_seed"],
                   "validation_macro_f1": best["result"]["validation"]["macro_f1"],
                   "test_evaluated": False, "trials_completed": len(records),
                   "search_training_seconds": sum(r["result"]["seconds"] for r in records),
                   "best_by_loss": {loss: select_trial([r for r in records if r["config"]["loss"] == loss])["result"]["validation"]["macro_f1"]
                                    for loss in ("cross_entropy", "focal")}}
        write_json(folder / "search_summary.json", summary)
        if stage != "search":
            final_dir = folder / "selected_three_seeds"
            final_path = final_dir / "results.json"
            if final_path.exists():
                report = json.loads(final_path.read_text())
                if report["config"] != best["config"] or report["manifest_sha256"] != identity["manifest_sha256"]:
                    raise ValueError("Final results do not match selected config or dataset.")
            else:
                report = run(data_dir, selected, final_dir, name, FACTORIES[name], SOURCES)
            summary["selected_three_seed_summary"] = report["summary"]
        summaries[name] = summary
        write_json(output / "summary.json", {**identity, "test_evaluated": False,
                    "status": "validation search; selection uses seed 42; final repeats include that seed",
                    "models": summaries})
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed_v1"))
    parser.add_argument("--plan", type=Path, default=Path("configs/tuning.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/tuning_v1"))
    parser.add_argument("--stage", choices=("all", "search", "final"), default="all")
    parser.add_argument("--models", nargs="+", choices=list(FACTORIES))
    args = parser.parse_args()
    print(json.dumps(tune(args.data, args.plan, args.output, args.stage, args.models), indent=2))
