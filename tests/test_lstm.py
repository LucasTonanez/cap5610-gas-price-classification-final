"""Check sequence ordering, context fusion, learning, determinism and reloads."""

import contextlib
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
from models.lstm import PriceLSTM
from train_lstm import create_lstm
from train_mlp import predict, train_one


class LSTMTests(unittest.TestCase):
    def test_order_and_context_fusion(self):
        torch.set_num_threads(1)
        model = PriceLSTM(dropout=0.)
        inputs = torch.arange(2 * 157, dtype=torch.float32).reshape(2, 157) / 100
        captured = {}
        def before_lstm(module, args):
            captured["sequence"] = args[0].detach().clone()
        def before_head(module, args):
            captured["head"] = args[0].detach().clone()
        first = model.lstm.register_forward_pre_hook(before_lstm)
        second = model.head[0].register_forward_pre_hook(before_head)
        self.assertEqual(model(inputs).shape, (2, 3))
        first.remove()
        second.remove()
        torch.testing.assert_close(captured["sequence"], inputs[:, :126].reshape(2, 14, 9))
        torch.testing.assert_close(captured["head"][:, -31:], inputs[:, 126:])

    def test_learning_repeatability_and_checkpoint(self):
        labels = torch.arange(3).repeat(12)
        inputs = torch.zeros((36, 157))
        for row, label in enumerate(labels.tolist()):
            inputs[row, label:126:9] = 1
        settings = json.loads((ROOT / "configs/lstm.json").read_text())
        settings.update(lstm_hidden_size=8, hidden_sizes=[12], dropout=0., batch_size=36,
                        learning_rate=.03, max_epochs=30, patience=30,
                        cpu_threads=1, max_seconds_per_seed=60)
        with contextlib.redirect_stdout(io.StringIO()):
            model, result, predictions = train_one((inputs, labels), (inputs, labels),
                                                    torch.ones(3), settings, 42, create_lstm)
            _, repeated, again = train_one((inputs, labels), (inputs, labels),
                                            torch.ones(3), settings, 42, create_lstm)
        self.assertGreater(result["validation"]["macro_f1"], .95)
        self.assertLess(result["history"][-1]["train_weighted_loss"],
                        result["history"][0]["train_weighted_loss"])
        np.testing.assert_array_equal(predictions, again)
        self.assertEqual(result["best_epoch"], repeated["best_epoch"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lstm.pt"
            torch.save(model.state_dict(), path)
            restored = create_lstm(157, settings)
            restored.load_state_dict(torch.load(path, weights_only=True))
            np.testing.assert_array_equal(predictions, predict(restored, inputs, 36))

    def test_budgets_match_other_models(self):
        lstm = json.loads((ROOT / "configs/lstm.json").read_text())
        for filename in ("mlp.json", "cnn_1d.json"):
            other = json.loads((ROOT / "configs" / filename).read_text())
            for key in ("learning_rate", "weight_decay", "batch_size", "max_epochs", "patience",
                        "min_improvement", "max_seconds_per_seed", "cpu_threads", "class_weighted_loss"):
                self.assertEqual(lstm[key], other[key], key)

    def test_invalid_width_or_hidden_size(self):
        with self.assertRaises(ValueError):
            PriceLSTM(input_width=156)
        with self.assertRaises(ValueError):
            PriceLSTM(lstm_hidden_size=0)


if __name__ == "__main__":
    unittest.main()
