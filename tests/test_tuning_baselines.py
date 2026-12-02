"""Meaningful checks for exact heuristics, linear learning, focal loss and search."""
import contextlib
from datetime import datetime, timedelta
from decimal import Decimal
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from strong_baselines import previous_movement, fit_logistic
from train_mlp import focal_losses, predict, validate_settings
from tune_models import tune, validate_plan, select_trial


class AdditionalTests(unittest.TestCase):
    def test_previous_movement_exact_boundaries(self):
        start = datetime(2025, 1, 1)
        for delta, expected in [("-.011", 0), ("-.010", 1), ("0", 1), (".010", 1), (".011", 2)]:
            history = [(start + timedelta(days=i), Decimal("1.500")) for i in range(14)]
            history[-1] = (history[-1][0], Decimal("1.500") + Decimal(delta))
            self.assertEqual(previous_movement(history, Decimal(".01")), expected)

    def test_logistic_learns_linear_signal_and_reloads(self):
        labels = torch.arange(3).repeat(12)
        inputs = torch.eye(3)[labels]
        model, fit = fit_logistic(inputs, labels, torch.ones(3), max_iter=100)
        np.testing.assert_array_equal(predict(model, inputs.double(), 12), labels.numpy())
        self.assertLess(fit["final_objective"], fit["initial_objective"])
        restored = nn.Linear(3, 3).double()
        restored.load_state_dict(model.state_dict())
        np.testing.assert_array_equal(predict(restored, inputs.double(), 12), labels.numpy())
        with self.assertRaises(ValueError):
            fit_logistic(inputs, labels, torch.ones(3), l2=0)

    def test_focal_math_weights_and_gradient(self):
        logits = torch.tensor([[0., 0., 0.], [2., 0., -1.]], requires_grad=True)
        labels = torch.tensor([0, 2])
        weights = torch.tensor([2., 3., 4.])
        ce = nn.functional.cross_entropy(logits, labels, weight=weights, reduction="none")
        torch.testing.assert_close(focal_losses(logits, labels, weights, 0), ce)
        probability = logits.softmax(1)[torch.arange(2), labels]
        focal = focal_losses(logits, labels, weights, 2)
        torch.testing.assert_close(focal, ce * (1-probability).square())
        focal.mean().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()), 0)

    def test_plan_equal_budgets_and_matched_losses(self):
        plan = json.loads((ROOT / "configs/tuning.json").read_text())
        validate_plan(plan)
        plan["models"]["lstm"][0]["max_epochs"] += 1
        with self.assertRaises(ValueError):
            validate_plan(plan)
        settings = json.loads((ROOT / "configs/mlp.json").read_text())
        settings["loss"] = "invalid"
        with self.assertRaises(ValueError):
            validate_settings(settings)

    def test_selection_and_earlier_trial_tie(self):
        records = [{"trial": i, "result": {"validation": {"macro_f1": score}}}
                   for i, score in enumerate([.3, .8, .8, .7])]
        self.assertEqual(select_trial(records)["trial"], 1)

    def test_resume_without_retraining_and_reject_changed_plan(self):
        plan = json.loads((ROOT / "configs/tuning.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            (data / "manifest.json").write_text("{}")
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan))
            arrays = {"train": (torch.zeros(3,157), torch.arange(3)),
                      "validation": (torch.zeros(3,157), torch.arange(3))}
            fake = (nn.Linear(157,3), {"seconds": 1., "epochs_run": 1, "validation": {"macro_f1": .5}}, np.arange(3))
            with patch("tune_models.load_train_validation", return_value=({}, arrays, torch.ones(3))):
                with patch("tune_models.train_one", return_value=fake) as train:
                    with contextlib.redirect_stdout(io.StringIO()):
                        summary = tune(data, plan_path, root / "runs", "search", ["mlp"])
                        tune(data, plan_path, root / "runs", "search", ["mlp"])
                    self.assertEqual(train.call_count, 20)
                    self.assertEqual(summary["mlp"]["selected_trial"], 0)
                    plan["search_seed"] = 123
                    plan_path.write_text(json.dumps(plan))
                    with self.assertRaisesRegex(ValueError, "Resume refused"):
                        tune(data, plan_path, root / "runs", "search", ["mlp"])
