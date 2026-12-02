"""Check exact labels, station/fuel isolation and split-safe counting."""

from datetime import date, datetime, timedelta
from decimal import Decimal
import importlib.util
import io
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "counter", ROOT / "scripts/count_french_sequences.py"
)
counter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(counter)


def event(timestamp, price, fuel="E10"):
    return f'<prix nom="{fuel}" maj="{timestamp}" valeur="{price}"/>'


def station(station_id, events):
    return f'<pdv id="{station_id}">{"".join(events)}</pdv>'


def count(*stations):
    xml = f'<pdv_liste>{"".join(stations)}</pdv_liste>'.encode()
    return counter.count_archive(
        io.BytesIO(xml), {"E10", "SP95"}, 14, Decimal("0.01"),
        date(2025, 8, 31), date(2025, 10, 31),
    )


def series(start, length, price="1.50", fuel="E10"):
    return [event((start + timedelta(hours=i)).isoformat(), price, fuel)
            for i in range(length)]


class CountTests(unittest.TestCase):
    def test_exact_price_boundaries(self):
        threshold = Decimal("0.01")
        for price, expected in [("1.49", "stable"), ("1.51", "stable"),
                                ("1.489", "down"), ("1.511", "up")]:
            with self.subTest(price=price):
                self.assertEqual(
                    counter.class_name(Decimal(price) - Decimal("1.50"), threshold),
                    expected,
                )

    def test_complete_disjoint_blocks_only(self):
        events = series(datetime(2025, 1, 1), 44)
        result = count(station("A", events))
        self.assertEqual(result["counts_by_split"]["train"], 2)
        self.assertEqual(result["counts_by_class"]["train"]["stable"], 2)

    def test_histories_do_not_cross_split_boundaries(self):
        events = series(datetime(2025, 8, 30), 14)
        events += series(datetime(2025, 9, 1), 15)
        events += series(datetime(2025, 11, 1), 15)
        result = count(station("A", events))
        self.assertEqual(result["counts_by_split"],
                         {"train": 0, "validation": 1, "test": 1})

    def test_pairs_are_not_combined(self):
        start = datetime(2025, 1, 1)
        result = count(
            station("A", series(start, 8) + series(start, 8, fuel="SP95")),
            station("B", series(start, 8)),
        )
        self.assertEqual(sum(result["counts_by_split"].values()), 0)

    def test_duplicates_removed_and_diesel_excluded(self):
        start = datetime(2025, 1, 1)
        events = series(start, 15)
        result = count(station("A", events + [events[-1]]
                               + series(start, 30, fuel="Gazole")))
        self.assertEqual(result["raw_price_records"], 46)
        self.assertEqual(result["selected_gasoline_records"], 16)
        self.assertEqual(result["duplicate_selected_events_removed"], 1)
        self.assertEqual(result["counts_by_split"]["train"], 1)

    def test_sort_before_selecting_target(self):
        start = datetime(2025, 1, 1)
        events = series(start, 14)
        events.append(event((start + timedelta(hours=14)).isoformat(), "1.52"))
        result = count(station("A", list(reversed(events))))
        self.assertEqual(result["counts_by_class"]["train"]["up"], 1)

    def test_configuration_matches_counter_defaults(self):
        config = json.loads((ROOT / "configs/project.json").read_text())
        args = counter.build_parser().parse_args([])
        self.assertEqual(config["history_events"], args.history_length)
        self.assertEqual(Decimal(config["threshold_eur"]), args.threshold)
        self.assertEqual(set(config["fuel_grades"]), set(counter.DEFAULT_FUELS))


if __name__ == "__main__":
    unittest.main()
