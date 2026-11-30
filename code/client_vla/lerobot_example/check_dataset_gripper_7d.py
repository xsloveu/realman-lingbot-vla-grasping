import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Check whether a LeRobot dataset has a changing 7th gripper dimension.")
    parser.add_argument("dataset", nargs="?", default="dataset/realman_7d_gripper")
    parser.add_argument("--min-range", type=float, default=1.0, help="Minimum required max-min change in gripper.pos.")
    args = parser.parse_args()

    root = Path(args.dataset)
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise SystemExit(f"Missing {info_path}")

    info = json.loads(info_path.read_text())
    features = info.get("features", {})
    for col in ("observation.state", "action"):
        spec = features.get(col)
        if not spec:
            raise SystemExit(f"Missing feature: {col}")
        if spec.get("shape") != [7]:
            raise SystemExit(f"{col} shape is {spec.get('shape')}, expected [7]")
        names = spec.get("names") or []
        if len(names) < 7 or names[6] != "gripper.pos":
            raise SystemExit(f"{col} names do not contain gripper.pos at index 6: {names}")

    parquet_files = sorted((root / "data").glob("chunk-*/*.parquet"))
    if not parquet_files:
        raise SystemExit(f"No parquet files under {root / 'data'}")

    bad = False
    print(f"dataset={root}")
    print(f"episodes={info.get('total_episodes')} frames={info.get('total_frames')} parquet_files={len(parquet_files)}")

    for col in ("observation.state", "action"):
        all_values = []
        for parquet in parquet_files:
            df = pd.read_parquet(parquet, columns=[col])
            for row in df[col].tolist():
                if len(row) != 7:
                    raise SystemExit(f"{parquet}: {col} row has len={len(row)}, expected 7")
                all_values.append(float(row[6]))
        lo, hi = min(all_values), max(all_values)
        uniq = len({round(x, 3) for x in all_values})
        span = hi - lo
        print(f"{col}: gripper.pos min={lo:.3f} max={hi:.3f} range={span:.3f} unique_rounded={uniq}")
        if span < args.min_range:
            bad = True

    if bad:
        raise SystemExit("FAIL: dataset is 7D format, but gripper.pos is constant or nearly constant. Do not train gripper with this data.")
    print("OK: dataset has 7D state/action and changing gripper.pos.")


if __name__ == "__main__":
    main()
