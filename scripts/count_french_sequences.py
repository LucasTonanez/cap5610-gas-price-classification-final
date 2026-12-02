#!/usr/bin/env python3
"""Reproduce strict station--fuel sequence counts from the French archive.

The script downloads an official annual ZIP, deduplicates price events within
each station--fuel pair, splits events before constructing samples, and uses a
stride equal to the complete input-plus-target block length. It does not save
or count overlapping windows.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
import json
from pathlib import Path
import shutil
import tempfile
from typing import BinaryIO, Iterator
from urllib.request import urlopen
import xml.etree.ElementTree as ET
import zipfile


DEFAULT_FUELS = ("E10", "E85", "SP95", "SP98")


def clean_events(events):
    """Remove exact duplicates and all prices at ambiguous same-time updates."""
    unique = sorted(set(events))
    time_counts = Counter(timestamp for timestamp, _ in unique)
    cleaned = [item for item in unique if time_counts[item[0]] == 1]
    return cleaned, len(events) - len(unique), len(unique) - len(cleaned)


def parse_date(value: str) -> date:
    return date.fromisoformat(value)


def split_name(day: date, train_end: date, validation_end: date) -> str:
    if day <= train_end:
        return "train"
    if day <= validation_end:
        return "validation"
    return "test"


def class_name(change: Decimal, threshold: Decimal) -> str:
    if change < -threshold:
        return "down"
    if change > threshold:
        return "up"
    return "stable"


@contextmanager
def downloaded_archive(url: str, archive_path: Path | None) -> Iterator[Path]:
    if archive_path is not None:
        yield archive_path
        return

    with tempfile.NamedTemporaryFile(suffix=".zip") as temporary_file:
        with urlopen(url, timeout=60) as response:
            shutil.copyfileobj(response, temporary_file)
        temporary_file.flush()
        yield Path(temporary_file.name)


def largest_member(archive: zipfile.ZipFile) -> zipfile.ZipInfo:
    members = [member for member in archive.infolist() if not member.is_dir()]
    if not members:
        raise ValueError("The archive contains no files.")
    return max(members, key=lambda member: member.file_size)


def count_archive(
    stream: BinaryIO,
    fuels: set[str],
    history_length: int,
    threshold: Decimal,
    train_end: date,
    validation_end: date,
) -> dict[str, object]:
    block_length = history_length + 1
    counts_by_split: Counter[str] = Counter()
    counts_by_class: dict[str, Counter[str]] = defaultdict(Counter)
    counts_by_grade: Counter[tuple[str, str]] = Counter()
    raw_price_records = 0
    selected_price_records = 0
    duplicate_selected_events = 0
    conflicting_selected_events = 0
    station_ids: set[str] = set()
    station_fuel_pairs: set[tuple[str, str]] = set()

    current_station: str | None = None
    fuel_events: dict[str, list[tuple[datetime, Decimal]]] = defaultdict(list)

    for event, element in ET.iterparse(stream, events=("start", "end")):
        tag = element.tag.rsplit("}", 1)[-1]

        if event == "start" and tag == "pdv":
            current_station = element.attrib.get("id")
            fuel_events.clear()
            if current_station:
                station_ids.add(current_station)

        elif event == "start" and tag == "prix":
            raw_price_records += 1
            fuel = element.attrib.get("nom")
            timestamp = element.attrib.get("maj")
            value = element.attrib.get("valeur")
            if current_station and fuel in fuels and timestamp and value:
                selected_price_records += 1
                fuel_events[fuel].append(
                    (datetime.fromisoformat(timestamp), Decimal(value))
                )

        elif event == "end" and tag == "pdv":
            if current_station:
                for fuel, events in fuel_events.items():
                    station_fuel_pairs.add((current_station, fuel))
                    unique_events, duplicates, conflicts = clean_events(events)
                    duplicate_selected_events += duplicates
                    conflicting_selected_events += conflicts

                    partitions: dict[str, list[tuple[datetime, Decimal]]] = (
                        defaultdict(list)
                    )
                    for item in unique_events:
                        partitions[
                            split_name(item[0].date(), train_end, validation_end)
                        ].append(item)

                    for split, sequence in partitions.items():
                        sample_count = len(sequence) // block_length
                        for start in range(
                            0,
                            sample_count * block_length,
                            block_length,
                        ):
                            current_price = sequence[
                                start + history_length - 1
                            ][1]
                            next_price = sequence[start + history_length][1]
                            label = class_name(next_price - current_price, threshold)
                            counts_by_split[split] += 1
                            counts_by_class[split][label] += 1
                            counts_by_grade[(split, fuel)] += 1

            current_station = None
            fuel_events.clear()

        if event == "end":
            element.clear()

    ordered_splits = ("train", "validation", "test")
    return {
        "raw_price_records": raw_price_records,
        "selected_gasoline_records": selected_price_records,
        "duplicate_selected_events_removed": duplicate_selected_events,
        "conflicting_timestamp_events_removed": conflicting_selected_events,
        "station_count": len(station_ids),
        "station_fuel_pair_count": len(station_fuel_pairs),
        "history_length": history_length,
        "block_length": block_length,
        "threshold_eur": str(threshold),
        "histories_cross_split_boundaries": False,
        "windows_overlap": False,
        "counts_by_split": {
            split: counts_by_split[split] for split in ordered_splits
        },
        "counts_by_class": {
            split: {
                label: counts_by_class[split][label]
                for label in ("down", "stable", "up")
            }
            for split in ordered_splits
        },
        "counts_by_split_and_grade": {
            split: {
                fuel: counts_by_grade[(split, fuel)] for fuel in sorted(fuels)
            }
            for split in ordered_splits
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--history-length", type=int, default=14)
    parser.add_argument("--threshold", type=Decimal, default=Decimal("0.01"))
    parser.add_argument(
        "--train-end",
        type=parse_date,
        help="Default: August 31 of --year.",
    )
    parser.add_argument(
        "--validation-end",
        type=parse_date,
        help="Default: October 31 of --year.",
    )
    parser.add_argument(
        "--fuel",
        action="append",
        dest="fuels",
        help="Gasoline grade to include; repeat as needed.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Use an existing annual ZIP instead of downloading it.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train_end = args.train_end or date(args.year, 8, 31)
    validation_end = args.validation_end or date(args.year, 10, 31)

    if args.history_length < 1:
        raise ValueError("--history-length must be at least 1.")
    if not args.threshold.is_finite() or args.threshold < 0:
        raise ValueError("--threshold must be finite and nonnegative.")
    if train_end >= validation_end:
        raise ValueError("--train-end must be before --validation-end.")

    fuels = set(args.fuels or DEFAULT_FUELS)
    archive_url = f"https://donnees.roulez-eco.fr/opendata/annee/{args.year}"

    with downloaded_archive(archive_url, args.archive) as archive_path:
        with zipfile.ZipFile(archive_path) as archive:
            member = largest_member(archive)
            with archive.open(member) as stream:
                results = count_archive(
                    stream=stream,
                    fuels=fuels,
                    history_length=args.history_length,
                    threshold=args.threshold,
                    train_end=train_end,
                    validation_end=validation_end,
                )

    output = {
        "source": str(args.archive) if args.archive else archive_url,
        "archive_year": args.year,
        "archive_member": member.filename,
        "fuels": sorted(fuels),
        "train_end": train_end.isoformat(),
        "validation_end": validation_end.isoformat(),
        **results,
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
