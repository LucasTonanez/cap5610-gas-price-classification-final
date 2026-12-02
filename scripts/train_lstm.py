"""Train the LSTM with the existing train/validation-only seeded protocol."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.lstm import PriceLSTM
from train_mlp import run


def create_lstm(input_width, settings):
    return PriceLSTM(input_width, settings["lstm_hidden_size"],
                     tuple(settings["hidden_sizes"]), settings["dropout"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed_v1"))
    parser.add_argument("--config", type=Path, default=Path("configs/lstm.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/lstm_v1"))
    args = parser.parse_args()
    report = run(args.data, args.config, args.output, "lstm", create_lstm,
                 source_files=("models/lstm.py", "models/mlp.py", "scripts/train_lstm.py",
                               "scripts/train_mlp.py", "scripts/build_features.py",
                               "scripts/evaluate_baselines.py"))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
