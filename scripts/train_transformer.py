"""Train the Transformer with the existing train/validation-only seeded protocol."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.transformer import PriceTransformer
from train_mlp import run


def create_transformer(input_width, settings):
    return PriceTransformer(input_width, settings["d_model"], settings["heads"],
                            settings["layers"], settings["feedforward"],
                            tuple(settings["hidden_sizes"]), settings["dropout"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed_v1"))
    parser.add_argument("--config", type=Path, default=Path("configs/transformer.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/transformer_v1"))
    args = parser.parse_args()
    report = run(args.data, args.config, args.output, "transformer", create_transformer,
                 source_files=("models/transformer.py", "models/mlp.py", "scripts/train_transformer.py",
                               "scripts/train_mlp.py", "scripts/build_features.py",
                               "scripts/evaluate_baselines.py"))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
