"""Check actual learning, deterministic seeds, checkpoint reload and held-out isolation."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from build_features import sha256_file
from models.mlp import MLP
from train_mlp import load_train_validation, predict, train_one, validate_settings


class MLPTests(unittest.TestCase):
    def test_learning_reproducibility_and_checkpoint(self):
        labels = torch.arange(3).repeat(12)
        inputs = torch.eye(3)[labels]
        settings = json.loads((ROOT / "configs/mlp.json").read_text())
        settings.update(hidden_sizes=[12], dropout=0., batch_size=36, learning_rate=.05,
                        max_epochs=30, patience=30, max_seconds_per_seed=60, cpu_threads=1)
        with contextlib.redirect_stdout(io.StringIO()):
            model, report, predicted = train_one((inputs, labels), (inputs, labels),
                                                  torch.ones(3), settings, 42)
            _, repeated, predicted_again = train_one((inputs, labels), (inputs, labels),
                                                      torch.ones(3), settings, 42)
        self.assertGreater(report["validation"]["macro_f1"], .95)
        self.assertLess(report["history"][-1]["train_weighted_loss"],
                        report["history"][0]["train_weighted_loss"])
        np.testing.assert_array_equal(predicted, predicted_again)
        self.assertEqual(report["best_epoch"], repeated["best_epoch"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(model.state_dict(), path)
            restored = MLP(3, (12,), 0.)
            restored.load_state_dict(torch.load(path, weights_only=True))
            np.testing.assert_array_equal(predicted, predict(restored, inputs, 36))

    def test_loader_only_uses_train_validation_and_training_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {"classes": ["down", "stable", "up"], "mlp_input_width": 157,
                        "splits": {}}
            for split, labels in [("train", [0, 0, 1, 1, 1, 2]), ("validation", [0, 0, 0])]:
                ids = [f"{split}:{i}" for i in range(len(labels))]
                path = root / f"{split}.npz"
                np.savez(path, dynamic=np.zeros((len(labels), 14, 9), dtype=np.float32),
                         context=np.zeros((len(labels), 31), dtype=np.float32),
                         y=np.asarray(labels), sample_id=np.asarray(ids))
                manifest["splits"][split] = {
                    "samples": len(labels), "file_sha256": sha256_file(path),
                    "sample_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}
            (root / "test.npz").write_bytes(b"must never be loaded")
            (root / "manifest.json").write_text(json.dumps(manifest))
            _, arrays, weights = load_train_validation(root)
            self.assertEqual(set(arrays), {"train", "validation"})
            np.testing.assert_allclose(weights.numpy(), [1., 2/3, 2.])
            with (root / "train.npz").open("ab") as handle:
                handle.write(b"changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_train_validation(root)

    def test_invalid_budgets_are_rejected(self):
        settings = json.loads((ROOT / "configs/mlp.json").read_text())
        settings["max_epochs"] = 0
        with self.assertRaises(ValueError):
            validate_settings(settings)


if __name__ == "__main__":
    unittest.main()
