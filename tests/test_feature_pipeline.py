"""Leakage, exact labels, representation and metric checks using small archives."""

from collections import Counter
from datetime import datetime, timedelta
from decimal import Decimal
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_features import (CONTEXT_NAMES, EVENT_NAMES, build, fit_scaler,
                            flat_inputs, history_features, iter_blocks, transform)
from count_french_sequences import count_archive
from evaluate_baselines import classification_metrics, evaluate


CONFIG = json.loads((ROOT / "configs/project.json").read_text())


def history(start=datetime(2025, 1, 1), length=14):
    return [(start + timedelta(hours=i), Decimal("1.50") + Decimal(i) / 100)
            for i in range(length)]


def station_xml(station_id, events, fuel="E10"):
    body = "".join(f'<prix nom="{fuel}" maj="{t.isoformat()}" valeur="{p}"/>'
                   for t, p in events)
    return f'<pdv id="{station_id}">{body}</pdv>'


def xml_bytes(stations):
    return ('<pdv_liste>' + ''.join(stations) + '</pdv_liste>').encode()


def small_xml(target_shift=Decimal("0")):
    stations = []
    for k, shift in enumerate((Decimal("-0.02"), Decimal("0"), Decimal("0.02"))):
        events = []
        for start in (datetime(2025, 1, 1), datetime(2025, 9, 1), datetime(2025, 11, 1)):
            seq = history(start)
            seq.append((start + timedelta(hours=14), seq[-1][1] + shift + target_shift))
            events.extend(seq)
        stations.append(station_xml(str(k), events))
    return xml_bytes(stations)


class FeatureTests(unittest.TestCase):
    def test_values_order_and_first_event_initialization(self):
        dynamic, context = history_features(history(), "E10", Decimal("0.01"))
        self.assertEqual(dynamic.shape, (14, 9))
        self.assertEqual(context.shape, (31,))
        self.assertEqual(len(set(EVENT_NAMES + CONTEXT_NAMES)), 40)
        np.testing.assert_allclose(dynamic[0, 1:4], [0, 0, 0])
        np.testing.assert_allclose(dynamic[-1, 1:4], [.01, .01 / 1.62 * 100, 1], rtol=1e-6)
        values = dict(zip(CONTEXT_NAMES, context))
        self.assertAlmostEqual(values["mean_price_3_events"], 1.62, places=6)
        self.assertAlmostEqual(values["price_trend_slope_14_events"], .01, places=6)
        self.assertEqual(values["stable_moves_in_history"], 13)
        self.assertEqual(values["up_moves_in_history"], 0)
        self.assertEqual(values["updates_in_previous_24_hours"], 14)
        self.assertEqual(values["fuel_is_e10"], 1)

    def test_target_changes_label_not_inputs(self):
        before = list(iter_blocks(io.BytesIO(small_xml()), CONFIG))
        after = list(iter_blocks(io.BytesIO(small_xml(Decimal(".50"))), CONFIG))
        self.assertNotEqual(before[0][-1][1], after[0][-1][1])
        for a, b in zip(before, after):
            self.assertEqual(a[:4], b[:4])
            for x, y in zip(history_features(a[4], a[3], Decimal(".01")),
                            history_features(b[4], b[3], Decimal(".01"))):
                np.testing.assert_array_equal(x, y)

    def test_split_pair_isolation_dedup_and_counter_agreement(self):
        events = history(datetime(2025, 8, 30))
        events += history(datetime(2025, 9, 1), 30)
        events += [events[-1]]
        xml = xml_bytes([station_xml("A", list(reversed(events))),
                         station_xml("B", history(length=8)),
                         station_xml("C", history(length=30), "Gazole")])
        blocks = list(iter_blocks(io.BytesIO(xml), CONFIG))
        self.assertEqual(len(blocks), 2)
        self.assertTrue(all(b[0] == "validation" for b in blocks))
        event_ids = [(b[2], b[3], t) for b in blocks for t, _ in b[4] + [b[5]]]
        self.assertEqual(len(event_ids), len(set(event_ids)))
        counts = count_archive(io.BytesIO(xml), set(CONFIG["fuel_grades"]), 14,
                               Decimal(".01"), datetime(2025, 8, 31).date(),
                               datetime(2025, 10, 31).date())
        self.assertEqual(counts["counts_by_split"]["validation"], len(blocks))

    def test_all_conflicting_timestamp_prices_are_excluded(self):
        events = history(length=15)
        events.append((events[0][0], Decimal("2.00")))
        audit = Counter()
        blocks = list(iter_blocks(io.BytesIO(xml_bytes([station_xml("A", events)])), CONFIG, audit))
        self.assertEqual(len(blocks), 0)  # Removing both ambiguous prices leaves 14 events.
        self.assertEqual(audit["conflicting_timestamp_events_removed"], 2)

    def test_train_scaler_constant_columns_and_mlp_view(self):
        dynamic = np.ones((2, 14, 9), dtype=np.float32)
        context = np.ones((2, 31), dtype=np.float32)
        scaler = fit_scaler(dynamic, context)
        transformed = transform(dynamic * 100, scaler, "dynamic")
        self.assertEqual(scaler["dynamic_mean"], [1.] * 9)
        self.assertTrue(np.all(transformed == 99))
        flat = flat_inputs(dynamic, context)
        self.assertEqual(flat.shape, (2, 157))
        np.testing.assert_array_equal(flat[:, :126].reshape(dynamic.shape), dynamic)

    def test_end_to_end_hashes_and_test_is_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "fixture.zip"
            with zipfile.ZipFile(archive, "w") as handle:
                handle.writestr("annual.xml", small_xml())
            config = root / "config.json"
            config.write_text(json.dumps(CONFIG))
            out = root / "features"
            manifest = build(archive, config, out)
            self.assertEqual(manifest["named_attributes"], 40)
            self.assertEqual(manifest["splits"]["train"]["counts"],
                             {"down": 1, "stable": 1, "up": 1})
            with np.load(out / "train.npz", allow_pickle=False) as train:
                self.assertTrue(np.all(np.isfinite(train["dynamic"])))
                np.testing.assert_allclose(train["context"].mean(axis=0), 0, atol=1e-6)
            (out / "test.npz").write_bytes(b"deliberately unreadable test fixture")
            report = evaluate(out)
            self.assertFalse(report["test_evaluated"])
            self.assertEqual(list(report["splits"]), ["validation"])
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                evaluate(out, include_test=True)
            with self.assertRaises(FileExistsError):
                build(archive, config, out)

    def test_metric_values_and_zero_division(self):
        result = classification_metrics([0, 1, 2, 1], [1, 1, 1, 1])
        self.assertEqual(result["accuracy"], .5)
        self.assertAlmostEqual(result["balanced_accuracy"], 1/3)
        self.assertAlmostEqual(result["macro_f1"], (2/3)/3)
        self.assertEqual(result["per_class"]["down"]["precision"], 0)
        self.assertEqual(result["confusion_matrix_actual_rows_predicted_columns"],
                         [[0, 1, 0], [0, 2, 0], [0, 1, 0]])


if __name__ == "__main__":
    unittest.main()
