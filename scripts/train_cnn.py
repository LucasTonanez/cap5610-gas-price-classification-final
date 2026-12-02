"""Train the temporal 1D CNN with the shared MLP validation protocol."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.cnn_1d import TemporalCNN
from train_mlp import run


def create_cnn(input_width, settings):
    return TemporalCNN(input_width, tuple(settings["channels"]), tuple(settings["hidden_sizes"]),
                       settings["kernel_size"], settings["dropout"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed_v1"))
    parser.add_argument("--config", type=Path, default=Path("configs/cnn_1d.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/cnn_v1"))
    args = parser.parse_args()
    report = run(args.data, args.config, args.output, "cnn_1d", create_cnn,
                 source_files=("models/cnn_1d.py", "models/mlp.py", "scripts/train_cnn.py",
                               "scripts/train_mlp.py", "scripts/build_features.py",
                               "scripts/evaluate_baselines.py"))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
