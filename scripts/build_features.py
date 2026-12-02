"""Build shared, history-only inputs. Requires NumPy and a local annual ZIP."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import platform
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from count_french_sequences import class_name, clean_events, largest_member, split_name


CLASSES = ("down", "stable", "up")
EVENT_NAMES = ["price_eur", "price_change_eur", "price_change_pct",
               "hours_since_previous_update", "hour_sin", "hour_cos",
               "day_of_week_sin", "day_of_week_cos", "is_weekend"]
SUMMARY_NAMES = (
    [f"mean_price_{n}_events" for n in (3, 7, 14)]
    + [f"std_price_{n}_events" for n in (3, 7, 14)]
    + [f"{kind}_price_{n}_events" if kind != "price_range" else f"price_range_{n}_events"
       for n in (7, 14) for kind in ("min", "max", "price_range")]
    + [f"price_trend_slope_{n}_events" for n in (3, 7, 14)]
    + [f"current_minus_mean_{n}_events" for n in (3, 7, 14)]
    + ["mean_update_gap_hours", "std_update_gap_hours", "min_update_gap_hours",
       "max_update_gap_hours", "updates_in_previous_24_hours",
       "updates_in_previous_7_days", "up_moves_in_history",
       "stable_moves_in_history", "down_moves_in_history"]
)
FUELS = ("E10", "E85", "SP95", "SP98")
CONTEXT_NAMES = SUMMARY_NAMES + [f"fuel_is_{fuel.lower()}" for fuel in FUELS]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_config(config):
    if (config["history_events"], config["target_events"], config["stride_events"]) != (14, 1, 15):
        raise ValueError("This feature schema requires 14 input events, one target, stride 15.")
    if set(config["fuel_grades"]) != set(FUELS):
        raise ValueError("Use the four approved gasoline grades.")
    threshold = Decimal(config["threshold_eur"])
    if not threshold.is_finite() or threshold < 0 or not config["stable_includes_boundaries"]:
        raise ValueError("Use a finite nonnegative threshold and inclusive stable boundaries.")
    year = config["dataset_year"]
    boundaries = [date.fromisoformat(config[key])
                  for key in ("train_end", "validation_end", "test_end")]
    if not (date(year, 1, 1) <= boundaries[0] < boundaries[1] < boundaries[2]
            <= date(year, 12, 31)):
        raise ValueError("Split boundaries must be ordered within the archive year.")


def iter_blocks(stream, config, audit=None):
    """Yield disjoint blocks with station/fuel/split identity; target stays separate."""
    validate_config(config)
    if audit is None:
        audit = Counter()
    station = None
    events = defaultdict(list)
    seen_stations = set()
    train_end, val_end, test_end = [date.fromisoformat(config[key])
                                  for key in ("train_end", "validation_end", "test_end")]
    for action, element in ET.iterparse(stream, events=("start", "end")):
        tag = element.tag.rsplit("}", 1)[-1]
        if action == "start" and tag == "pdv":
            station = element.get("id")
            if not station or station in seen_stations:
                raise ValueError("Missing or repeated station record; cannot ensure pair isolation.")
            seen_stations.add(station)
            events.clear()
        elif action == "start" and tag == "prix" and element.get("nom") in FUELS:
            timestamp = datetime.fromisoformat(element.attrib["maj"])
            price = Decimal(element.attrib["valeur"])
            if (timestamp.tzinfo is not None or not price.is_finite() or price <= 0
                    or timestamp.year != config["dataset_year"]):
                raise ValueError("Unexpected timestamp/year or nonpositive price.")
            events[element.attrib["nom"]].append((timestamp, price))
        elif action == "end" and tag == "pdv":
            for fuel in sorted(events):
                unique, duplicates, conflicts = clean_events(events[fuel])
                audit["exact_duplicates_removed"] += duplicates
                audit["conflicting_timestamp_events_removed"] += conflicts
                partitions = defaultdict(list)
                for item in unique:
                    if item[0].date() > test_end:
                        raise ValueError("Event after configured test period.")
                    partitions[split_name(item[0].date(), train_end, val_end)].append(item)
                for split in ("train", "validation", "test"):
                    sequence = partitions[split]
                    for start in range(0, len(sequence) - 14, 15):
                        block = sequence[start:start + 15]
                        sample_id = f"{split}:{station}:{fuel}:{start // 15}"
                        yield split, sample_id, station, fuel, block[:14], block[14]
            station = None
            events.clear()
        if action == "end":
            element.clear()


def history_features(history, fuel, threshold):
    """No target argument: inputs depend on the 14 observed events only."""
    if len(history) != 14 or fuel not in FUELS:
        raise ValueError("Expected 14 events and an approved gasoline grade.")
    times, exact_prices = zip(*history)
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("History timestamps must strictly increase.")
    prices = np.asarray(exact_prices, dtype=np.float64)
    if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("Prices must be positive and finite.")
    # Per-event channels (9 per event). The first event has no predecessor, so its
    # change, percent change and gap are set to 0. Hour and weekday are encoded as
    # sine/cosine pairs so 23:00 sits next to 00:00 and Sunday next to Monday.
    changes = np.asarray([float(b - a) for a, b in zip(exact_prices, exact_prices[1:])])
    gaps = np.asarray([(b - a).total_seconds() / 3600 for a, b in zip(times, times[1:])])
    hour = np.asarray([t.hour + t.minute / 60 + t.second / 3600 for t in times])
    weekday = np.asarray([t.weekday() for t in times])
    dynamic = np.column_stack([
        prices, np.r_[0., changes], np.r_[0., changes / prices[:-1] * 100],
        np.r_[0., gaps], np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7), weekday >= 5,
    ])
    # History summaries over the last 3, 7 and 14 events (all from inputs only).
    means = [prices[-n:].mean() for n in (3, 7, 14)]
    summary = means + [prices[-n:].std(ddof=0) for n in (3, 7, 14)]
    for n in (7, 14):
        summary.extend([prices[-n:].min(), prices[-n:].max(), np.ptp(prices[-n:])])
    # Least-squares slope of price against event index (centred), i.e. the price
    # trend in euros per update over each window.
    for n in (3, 7, 14):
        axis = np.arange(n) - (n - 1) / 2
        summary.append(np.dot(axis, prices[-n:]) / np.dot(axis, axis))
    summary.extend(prices[-1] - mean for mean in means)
    summary.extend([gaps.mean(), gaps.std(ddof=0), gaps.min(), gaps.max()])
    # How many of the 14 updates fall within the last 24 hours / 7 days of the
    # newest input event (update frequency), then counts of past up/stable/down moves
    # using the same exact-decimal +/- EUR 0.01 boundaries as the labels.
    age_hours = np.asarray([(times[-1] - t).total_seconds() / 3600 for t in times])
    summary.extend([np.sum(age_hours <= 24), np.sum(age_hours <= 7 * 24)])
    moves = Counter(class_name(b - a, threshold)
                    for a, b in zip(exact_prices, exact_prices[1:]))
    summary.extend(moves[label] for label in ("up", "stable", "down"))
    summary.extend(float(fuel == grade) for grade in FUELS)
    context = np.asarray(summary)
    assert dynamic.shape == (14, len(EVENT_NAMES))
    assert context.shape == (len(CONTEXT_NAMES),)
    if not np.all(np.isfinite(dynamic)) or not np.all(np.isfinite(context)):
        raise ValueError("Nonfinite input features.")
    return dynamic.astype(np.float32), context.astype(np.float32)


def fit_scaler(dynamic, context):
    """Call with training arrays only; zero-variance columns use scale 1."""
    result = {}
    for key, values, axes in (("dynamic", dynamic, (0, 1)), ("context", context, 0)):
        mean = values.mean(axis=axes, dtype=np.float64)
        scale = values.std(axis=axes, dtype=np.float64)
        scale[scale == 0] = 1
        result[key + "_mean"] = mean.tolist()
        result[key + "_scale"] = scale.tolist()
    return result


def transform(values, scaler, key):
    output = ((values - np.asarray(scaler[key + "_mean"]))
              / np.asarray(scaler[key + "_scale"])).astype(np.float32)
    if not np.all(np.isfinite(output)):
        raise ValueError("Nonfinite scaled features.")
    return output


def flat_inputs(dynamic, context):
    """MLP view; exactly the same input information as sequence + context models."""
    return np.concatenate([dynamic.reshape(len(dynamic), -1), context], axis=1)


def build(archive_path, config_path, output_dir):
    config_bytes = Path(config_path).read_bytes()
    config = json.loads(config_bytes)
    validate_config(config)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; choose a new directory: {output_dir}")
    threshold = Decimal(config["threshold_eur"])
    collected = {split: defaultdict(list) for split in ("train", "validation", "test")}
    audit = Counter()
    with zipfile.ZipFile(archive_path) as archive:
        member = largest_member(archive)
        with archive.open(member) as stream:
            for split, sample_id, station, fuel, history, target in iter_blocks(stream, config, audit):
                dynamic, context = history_features(history, fuel, threshold)
                label = CLASSES.index(class_name(target[1] - history[-1][1], threshold))
                row = collected[split]
                for key, value in {
                    "dynamic": dynamic, "context": context, "y": label,
                    "sample_id": sample_id, "station_id": station, "fuel": fuel,
                    "forecast_time": history[-1][0].isoformat(),
                    "target_time": target[0].isoformat(),
                }.items():
                    row[key].append(value)
    arrays = {}
    for split, rows in collected.items():
        if not rows["y"]:
            raise ValueError(f"No samples in {split}.")
        arrays[split] = {key: np.asarray(value) for key, value in rows.items()}
        rows.clear()
        arrays[split]["y"] = arrays[split]["y"].astype(np.int64)
    train_counts = np.bincount(arrays["train"]["y"], minlength=3)
    if np.any(train_counts == 0):
        raise ValueError("Training must contain all three classes.")
    scaler = fit_scaler(arrays["train"]["dynamic"], arrays["train"]["context"])
    manifest = {
        "schema_version": 1, "archive_sha256": sha256_file(archive_path),
        "quality_audit": dict(audit),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "archive_member": member.filename, "config": config,
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "classes": list(CLASSES), "event_features": EVENT_NAMES,
        "context_features": CONTEXT_NAMES,
        "named_attributes": len(EVENT_NAMES) + len(CONTEXT_NAMES),
        "mlp_input_width": 14 * len(EVENT_NAMES) + len(CONTEXT_NAMES),
        "scaler": scaler,
        "class_weights": (train_counts.sum() / (3 * train_counts)).tolist(),
        "splits": {},
        "excluded_metadata": ["station_latitude", "station_longitude", "station_is_motorway"],
    }
    for split, data in arrays.items():
        ids = data["sample_id"].tolist()
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate sample IDs.")
        manifest["splits"][split] = {
            "samples": len(ids),
            "counts": dict(zip(CLASSES, np.bincount(data["y"], minlength=3).tolist())),
            "sample_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        }
    output_dir.mkdir(parents=True)
    for split, data in arrays.items():
        data["dynamic"] = transform(data["dynamic"], scaler, "dynamic")
        data["context"] = transform(data["context"], scaler, "context")
        np.savez_compressed(output_dir / f"{split}.npz", **data)
        manifest["splits"][split]["file_sha256"] = sha256_file(output_dir / f"{split}.npz")
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/2025.zip"))
    parser.add_argument("--config", type=Path, default=Path("configs/project.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed_v1"))
    args = parser.parse_args()
    manifest = build(args.archive, args.config, args.output)
    print(json.dumps({"output": str(args.output), "named_attributes": manifest["named_attributes"],
                      "splits": manifest["splits"]}, indent=2))


if __name__ == "__main__":
    main()
