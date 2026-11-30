#!/usr/bin/env python3
"""Compute Cohen's kappa from the two independent Excel rating books."""

from __future__ import annotations

import argparse
import csv
import math
import random
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rater1", type=Path, required=True)
    parser.add_argument("--rater2", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261129)
    return parser.parse_args()


def read_workbook(path: Path) -> dict[str, dict[str, str]]:
    workbook = load_workbook(path, data_only=True)
    if "评分" not in workbook.sheetnames:
        raise SystemExit(f"Missing 评分 sheet in {path}")
    sheet = workbook["评分"]
    rows = {}
    for row_index in range(4, 149):
        blind_id = sheet.cell(row_index, 1).value
        if not blind_id:
            continue
        rows[str(blind_id).strip()] = {
            "played_full_video": str(sheet.cell(row_index, 3).value or "").strip(),
            "outcome": str(sheet.cell(row_index, 4).value or "").strip(),
            "failure_category": str(sheet.cell(row_index, 5).value or "").strip(),
            "reach_level": str(sheet.cell(row_index, 6).value or "").strip(),
            "notes": str(sheet.cell(row_index, 9).value or "").strip(),
        }
    return rows


def kappa(labels_a: list[str], labels_b: list[str]) -> float:
    total = len(labels_a)
    if total == 0 or total != len(labels_b):
        raise ValueError("Both raters need the same non-empty label count.")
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
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def bootstrap_ci(
    labels_a: list[str], labels_b: list[str], iterations: int, seed: int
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


def interpretation(value: float) -> str:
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
    rater1 = read_workbook(args.rater1)
    rater2 = read_workbook(args.rater2)
    expected_ids = {f"B{index:03d}" for index in range(1, 146)}
    if set(rater1) != expected_ids or set(rater2) != expected_ids:
        raise SystemExit("Both workbooks must contain exactly B001-B145.")

    summary = []
    disagreements = []
    for metric in ("outcome", "failure_category", "reach_level"):
        labels_a = []
        labels_b = []
        missing = []
        for blind_id in sorted(expected_ids):
            a = rater1[blind_id][metric]
            b = rater2[blind_id][metric]
            if not a or not b:
                missing.append(blind_id)
                continue
            labels_a.append(a)
            labels_b.append(b)
        if missing:
            raise SystemExit(f"Missing {metric} ratings: {', '.join(missing)}")
        value = kappa(labels_a, labels_b)
        low, high = bootstrap_ci(labels_a, labels_b, args.bootstrap, args.seed)
        agreements = sum(a == b for a, b in zip(labels_a, labels_b))
        summary.append(
            {
                "metric": metric,
                "n": len(labels_a),
                "agreements": agreements,
                "observed_agreement": agreements / len(labels_a),
                "cohen_kappa": value,
                "ci95_low": low,
                "ci95_high": high,
                "interpretation": interpretation(value),
            }
        )
        for blind_id in sorted(expected_ids):
            a = rater1[blind_id][metric]
            b = rater2[blind_id][metric]
            if a != b:
                disagreements.append(
                    {
                        "metric": metric,
                        "blind_id": blind_id,
                        "rater1": a,
                        "rater2": b,
                        "rater1_notes": rater1[blind_id]["notes"],
                        "rater2_notes": rater2[blind_id]["notes"],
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
        fieldnames = list(disagreements[0]) if disagreements else [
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

    print(args.outdir / "kappa_summary.csv")
    print(args.outdir / "disagreements.csv")


if __name__ == "__main__":
    main()
