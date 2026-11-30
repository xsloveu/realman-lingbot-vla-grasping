#!/usr/bin/env python3
"""Compute Cohen's kappa and list disagreements for the 145-trial review."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rater1", type=Path, required=True)
    parser.add_argument("--rater2", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261129)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def kappa(labels_a: list[str], labels_b: list[str]) -> float:
    if not labels_a or len(labels_a) != len(labels_b):
        raise ValueError("Both raters need the same non-empty label count.")
    total = len(labels_a)
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / total
    count_a = Counter(labels_a)
    count_b = Counter(labels_b)
    expected = sum(
        (count_a[label] / total) * (count_b[label] / total)
        for label in set(count_a) | set(count_b)
    )
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def bootstrap_ci(
    labels_a: list[str],
    labels_b: list[str],
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(labels_a)
    estimates = []
    for _ in range(iterations):
        indices = [rng.randrange(n) for _ in range(n)]
        a = [labels_a[index] for index in indices]
        b = [labels_b[index] for index in indices]
        estimates.append(kappa(a, b))
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


def interpret(value: float) -> str:
    if value < 0:
        return "Poor"
    if value < 0.20:
        return "Slight"
    if value < 0.40:
        return "Fair"
    if value < 0.60:
        return "Moderate"
    if value < 0.80:
        return "Substantial"
    return "Almost perfect"


def main() -> None:
    args = parse_args()
    rater1 = read_csv(args.rater1)
    rater2 = read_csv(args.rater2)
    rater1_by_id = {row["blind_id"]: row for row in rater1}
    rater2_by_id = {row["blind_id"]: row for row in rater2}

    expected_ids = {f"B{index:03d}" for index in range(1, 146)}
    if set(rater1_by_id) != expected_ids or set(rater2_by_id) != expected_ids:
        raise SystemExit("Both files must contain exactly B001-B145.")

    metrics = [
        ("outcome", "result"),
        ("failure_category", "failure_category"),
        ("reach_level", "reach_level"),
    ]
    summary = []
    disagreements = []
    for rater1_column, rater2_column in metrics:
        labels_a = []
        labels_b = []
        missing = []
        pairs = []
        for blind_id in sorted(expected_ids):
            a = rater1_by_id[blind_id][rater1_column].strip()
            b = rater2_by_id[blind_id][rater2_column].strip()
            if not a or not b:
                missing.append(blind_id)
                continue
            labels_a.append(a)
            labels_b.append(b)
            pairs.append((blind_id, a, b))
        if missing:
            raise SystemExit(
                f"Missing {rater2_column} ratings: {', '.join(missing)}"
            )
        value = kappa(labels_a, labels_b)
        low, high = bootstrap_ci(
            labels_a, labels_b, args.bootstrap, args.seed
        )
        agreements = sum(a == b for a, b in zip(labels_a, labels_b))
        summary.append(
            {
                "metric": rater2_column,
                "n": len(labels_a),
                "agreements": agreements,
                "observed_agreement": agreements / len(labels_a),
                "cohen_kappa": value,
                "ci95_low": low,
                "ci95_high": high,
                "interpretation": interpret(value),
            }
        )
        for blind_id, a, b in pairs:
            if a != b:
                disagreements.append(
                    {
                        "metric": rater2_column,
                        "blind_id": blind_id,
                        "rater1": a,
                        "rater2": b,
                        "rater1_notes": rater1_by_id[blind_id].get("notes", ""),
                        "rater2_notes": rater2_by_id[blind_id].get("notes", ""),
                        "adjudicated_value": "",
                        "resolution_note": "",
                    }
                )

    args.outdir.mkdir(parents=True, exist_ok=True)
    with (args.outdir / "kappa_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with (args.outdir / "disagreements.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        fieldnames = [
            "metric",
            "blind_id",
            "rater1",
            "rater2",
            "rater1_notes",
            "rater2_notes",
            "adjudicated_value",
            "resolution_note",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(disagreements)
    with (args.outdir / "kappa_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"Summary: {args.outdir / 'kappa_summary.csv'}")
    print(f"Disagreements: {args.outdir / 'disagreements.csv'}")


if __name__ == "__main__":
    main()
