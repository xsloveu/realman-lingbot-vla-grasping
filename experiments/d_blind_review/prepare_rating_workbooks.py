#!/usr/bin/env python3
"""Prefill neutral log fields into the two independent rating workbooks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parent
TEMPLATES = ROOT / "templates"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mapping",
        type=Path,
        required=True,
        help="Private CSV mapping containing B001-B145 and neutral log fields.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=ROOT / "generated_workbooks",
        help="Directory for the two workbook copies.",
    )
    parser.add_argument(
        "--rater1-template",
        type=Path,
        default=TEMPLATES / "D类盲评评分表_Rater1.xlsx",
    )
    parser.add_argument(
        "--rater2-template",
        type=Path,
        default=TEMPLATES / "D类盲评评分表_Rater2.xlsx",
    )
    return parser.parse_args()


def read_mapping(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    mapping = {row["blind_id"]: row for row in rows}
    expected_ids = {f"B{index:03d}" for index in range(1, 146)}
    if set(mapping) != expected_ids:
        raise SystemExit("The private mapping must contain exactly B001-B145.")
    return mapping


def fill(
    template: Path,
    output: Path,
    rater_label: str,
    mapping: dict[str, dict[str, str]],
) -> None:
    workbook = load_workbook(template)
    sheet = workbook["评分"]
    sheet["A1"] = f"D类独立视频盲评评分表（{rater_label}）"
    for row_index in range(4, 149):
        blind_id = sheet.cell(row_index, 1).value
        if blind_id not in mapping:
            raise SystemExit(f"Missing blind ID in the private mapping: {blind_id}")
        record = mapping[blind_id]
        close_value = record["first_close_inference"]
        sheet.cell(row_index, 7).value = (
            f"inference {close_value}" if close_value else "no close command"
        )
        sheet.cell(row_index, 10).value = (
            "Yes" if record["operator_stop"] == "True" else "No"
        )
        sheet.cell(row_index, 11).value = int(record["completed_inferences"])
    workbook.save(output)


def main() -> None:
    args = parse_args()
    mapping = read_mapping(args.mapping)
    args.outdir.mkdir(parents=True, exist_ok=True)
    outputs = [
        (args.rater1_template, args.outdir / "Rater1_ready.xlsx", "第一评分人"),
        (args.rater2_template, args.outdir / "Rater2_ready.xlsx", "第二评分人"),
    ]
    for template, output, label in outputs:
        fill(template, output, label, mapping)
        print(output)


if __name__ == "__main__":
    main()
