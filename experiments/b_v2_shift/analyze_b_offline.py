from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def bootstrap_ratio(
    frame: pd.DataFrame,
    numerator: str,
    denominator: str,
    cluster: str = "pair_cluster",
    n_boot: int = 2000,
    seed: int = 20261129,
) -> list[float] | None:
    if numerator not in frame or denominator not in frame:
        return None
    data = frame[[numerator, denominator, cluster]].dropna()
    if data.empty:
        return None
    groups = {
        key: group[[numerator, denominator]].to_numpy(dtype=float)
        for key, group in data.groupby(cluster, sort=False)
    }
    keys = list(groups)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        draw = rng.choice(keys, size=len(keys), replace=True)
        total_num = 0.0
        total_den = 0.0
        for key in draw:
            arr = groups[key]
            total_num += float(arr[:, 0].sum())
            total_den += float(arr[:, 1].sum())
        if total_den > 0:
            values.append(total_num / total_den)
    if not values:
        return None
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def summarize_group(frame: pd.DataFrame, label: str) -> dict:
    normal_abs = float(frame["normal_arm_abs_sum"].sum())
    static_abs = float(frame["static_arm_abs_sum"].sum())
    normal_gripper = float(frame["normal_gripper_abs_sum"].sum())
    static_gripper = float(frame["static_gripper_abs_sum"].sum())
    summary = {
        "label": label,
        "n_chunks": int(len(frame)),
        "n_episodes": int(frame["episode_id"].nunique()),
        "normal_arm_mae": float(frame["normal_arm_mae"].mean()),
        "static_arm_mae": float(frame["static_arm_mae"].mean()),
        "error_ratio": normal_abs / static_abs if static_abs > 0 else None,
        "error_ratio_interval": bootstrap_ratio(
            frame, "normal_arm_abs_sum", "static_arm_abs_sum", "episode_id"
        ),
        "normal_gripper_mae": float(frame["normal_gripper_mae"].mean()),
        "static_gripper_mae": float(frame["static_gripper_mae"].mean()),
        "gripper_error_ratio": (
            normal_gripper / static_gripper if static_gripper > 0 else None
        ),
        "normal_motion_abs_mean": float(frame["normal_motion_abs_mean"].mean()),
        "demo_motion_abs_mean": float(frame["demo_motion_abs_mean"].mean()),
        "pred_close_rate": float(frame["pred_close_step"].notna().mean()),
        "true_close_rate": float(frame["true_close_step"].notna().mean()),
        "missed_crossing_chunks": int(
            (frame["true_close_step"].notna() & frame["pred_close_step"].isna()).sum()
        ),
        "false_crossing_chunks": int(
            (frame["pred_close_step"].notna() & frame["true_close_step"].isna()).sum()
        ),
    }

    for name in ("gray", "image_swap", "state_swap", "phase_swap"):
        num = f"{name}_arm_abs_sum"
        if num in frame and frame[num].notna().any():
            subset = frame[frame[num].notna()].copy()
            summary[f"{name}_error_ratio"] = float(
                subset[num].sum() / subset["static_arm_abs_sum"].sum()
            )
            cluster = "pair_cluster" if name in {"image_swap", "state_swap"} else "episode_id"
            summary[f"{name}_error_ratio_interval"] = bootstrap_ratio(
                subset, num, "static_arm_abs_sum", cluster
            )
            summary[f"{name}_pred_change_abs_mean"] = float(
                subset[f"{name}_pred_change_abs_mean"].mean()
            )

    for name in ("image", "state", "phase"):
        num = f"{name}_follow_num"
        den = f"{name}_follow_den"
        if num in frame and frame[num].notna().any():
            subset = frame[frame[num].notna()].copy()
            summary[f"{name}_following_coefficient"] = float(
                subset[num].sum() / subset[den].sum()
            )
            cluster = "pair_cluster" if name in {"image", "state"} else "episode_id"
            summary[f"{name}_following_coefficient_interval"] = bootstrap_ratio(
                subset, num, den, cluster
            )

    if "state_swap_difference_abs_mean" in frame:
        summary["state_swap_difference_abs_mean"] = float(
            frame["state_swap_difference_abs_mean"].dropna().mean()
        )
        summary["state_swap_pred_change_abs_mean"] = float(
            frame["state_swap_pred_change_abs_mean"].dropna().mean()
        )
    return summary


def block_summary(block: pd.DataFrame) -> dict:
    if block.empty:
        return {}
    result = {
        "n_samples": int(len(block)),
        "n_episodes": int(block["episode_id"].nunique()),
        "predicted_change_abs_mean": float(
            block["predicted_change_abs_mean"].mean()
        ),
        "normal_end_increment_abs_mean": float(
            block["normal_end_increment_abs_mean"].mean()
        ),
    }
    expected_num = []
    for _, row in block.iterrows():
        expected_num.append(
            [
                float(row[f"expected_delta_{joint}"])
                for joint in range(1, 7)
            ]
        )
    expected = np.asarray(expected_num, dtype=float)
    predicted = np.asarray(
        [json.loads(value) for value in block["predicted_change"]], dtype=float
    )
    result["expected_change_abs_mean"] = float(np.abs(expected).mean())
    result["projection_coefficient"] = float(
        np.sum(predicted * expected) / np.sum(expected * expected)
    )
    rows = block.copy()
    rows["block_num"] = np.sum(predicted * expected, axis=1)
    rows["block_den"] = np.sum(expected * expected, axis=1)
    result["projection_coefficient_interval"] = bootstrap_ratio(
        rows, "block_num", "block_den", "episode_id"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    frame = pd.read_csv(eval_dir / "per_chunk_metrics.csv")
    n_paired_episodes = int(
        frame.loc[frame["pair_id"].notna(), "episode_id"].nunique()
    )
    pair_count = max(1, n_paired_episodes // 2)
    episode_rank = (
        frame["episode_id"].rank(method="dense").astype(int) - 1
    )
    frame["pair_cluster"] = episode_rank.mod(pair_count)

    block = pd.DataFrame()
    block_path = eval_dir / "block_shift_predictions.csv"
    boxes_path = eval_dir / "red_block_boxes.csv"
    if block_path.exists() and boxes_path.exists():
        block = pd.read_csv(block_path)
        boxes = pd.read_csv(boxes_path)
        box_cols = ["episode_id", "start", "x_center"]
        block = block.merge(boxes[box_cols], on=["episode_id", "start"], how="left")
        for joint in range(1, 7):
            block[f"expected_delta_{joint}"] = np.nan

    block_regression = {}
    for start in sorted(frame["start"].unique()):
        subset = frame[frame["start"] == start].copy()
        normal_y = []
        block_x = []
        valid_ids = []
        for episode_id, group in subset.groupby("episode_id"):
            if "x_center" not in block.columns:
                break
            x_values = block[block["episode_id"] == episode_id]["x_center"].dropna()
            if x_values.empty:
                continue
            normal_y.append(
                np.asarray(
                    json.loads(group["normal_end_increment"].iloc[0]),
                    dtype=float,
                )
            )
            block_x.append(float(x_values.iloc[0]))
            valid_ids.append(int(episode_id))
        if len(valid_ids) >= 3:
            x = np.asarray(block_x, dtype=float)
            y = np.asarray(normal_y, dtype=float)
            design = np.stack([np.ones_like(x), x], axis=1)
            coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
            beta = coefficients[1]
            pred_y = design @ coefficients
            residual = y - pred_y
            total = y - y.mean(axis=0)
            r2 = 1.0 - np.sum(residual**2, axis=0) / np.sum(total**2, axis=0)
            block_regression[str(int(start))] = {
                "n_demonstrations": int(len(valid_ids)),
                "expected_delta_abs_mean_deg": float(np.mean(np.abs(beta * 60.0))),
                "r2_by_joint": [float(value) for value in r2],
                "r2_mean": float(np.mean(r2)),
            }
            mask = block["start"] == start
            for joint_idx in range(6):
                block.loc[mask, f"expected_delta_{joint_idx + 1}"] = (
                    beta[joint_idx] * block.loc[mask, "direction"]
                )

    start_summaries = {}
    for start in sorted(frame["start"].unique()):
        subset = frame[frame["start"] == start].copy()
        item = summarize_group(subset, f"start_{start}")
        if str(int(start)) in block_regression:
            item["block_regression"] = block_regression[str(int(start))]
        if not block.empty:
            item["block_shift"] = block_summary(block[block["start"] == start])
        start_summaries[str(int(start))] = item

    overall = summarize_group(frame.copy(), "all")
    if not block.empty:
        overall["block_shift"] = block_summary(block)

    result = {
        "eval_dir": str(eval_dir),
        "metadata": json.loads((eval_dir / "metadata.json").read_text(encoding="utf-8")),
        "overall": overall,
        "by_start": start_summaries,
    }
    out = Path(args.output) if args.output else eval_dir / "summary.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
