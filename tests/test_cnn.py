"""Check temporal axis, shared protocol, actual learning, and saved weights."""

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
from models.cnn_1d import TemporalCNN
from train_cnn import create_cnn
from train_mlp import predict, train_one


class CNNTests(unittest.TestCase):
    def test_convolution_axis_and_context_fusion(self):
        model = TemporalCNN(dropout=0.)
        inputs = torch.arange(2 * 157, dtype=torch.float32).reshape(2, 157)
        captured = {}
        def before_conv(module, args):
            captured["sequence"] = args[0].detach().clone()
        def before_head(module, args):
            captured["fused"] = args[0].detach().clone()
        conv_hook = model.temporal[0].register_forward_pre_hook(before_conv)
        head_hook = model.head[0].register_forward_pre_hook(before_head)
        self.assertEqual(model(inputs).shape, (2, 3))
        conv_hook.remove()
        head_hook.remove()
        self.assertEqual(captured["sequence"].shape, (2, 9, 14))
        torch.testing.assert_close(captured["sequence"], inputs[:, :126].reshape(2, 14, 9).transpose(1, 2))
        torch.testing.assert_close(captured["fused"][:, -31:], inputs[:, 126:])

    def test_learning_repeatability_and_checkpoint(self):
        labels = torch.arange(3).repeat(12)
        inputs = torch.zeros((36, 157))
        # Class information only in the sequence, not context.
        for row, label in enumerate(labels.tolist()):
            inputs[row, label:126:9] = 1
        settings = json.loads((ROOT / "configs/cnn_1d.json").read_text())
        settings.update(channels=[6], hidden_sizes=[12], dropout=0., batch_size=36,
                        learning_rate=.03, max_epochs=25, patience=25,
                        cpu_threads=1, max_seconds_per_seed=60)
        with contextlib.redirect_stdout(io.StringIO()):
            model, result, predictions = train_one((inputs, labels), (inputs, labels),
                                                    torch.ones(3), settings, 42, create_cnn)
            _, repeated, predictions_again = train_one((inputs, labels), (inputs, labels),
                                                        torch.ones(3), settings, 42, create_cnn)
        self.assertGreater(result["validation"]["macro_f1"], .95)
        self.assertLess(result["history"][-1]["train_weighted_loss"],
                        result["history"][0]["train_weighted_loss"])
        np.testing.assert_array_equal(predictions, predictions_again)
        self.assertEqual(result["best_epoch"], repeated["best_epoch"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cnn.pt"
            torch.save(model.state_dict(), path)
            restored = create_cnn(157, settings)
            restored.load_state_dict(torch.load(path, weights_only=True))
            np.testing.assert_array_equal(predictions, predict(restored, inputs, 36))

    def test_budgets_match_mlp(self):
        cnn = json.loads((ROOT / "configs/cnn_1d.json").read_text())
        mlp = json.loads((ROOT / "configs/mlp.json").read_text())
        for key in ("learning_rate", "weight_decay", "batch_size", "max_epochs", "patience",
                    "min_improvement", "max_seconds_per_seed", "cpu_threads", "class_weighted_loss"):
            self.assertEqual(cnn[key], mlp[key], key)

    def test_invalid_kernel_or_input_width(self):
        with self.assertRaises(ValueError):
            TemporalCNN(input_width=156)
        with self.assertRaises(ValueError):
            TemporalCNN(kernel_size=2)


if __name__ == "__main__":
    unittest.main()
