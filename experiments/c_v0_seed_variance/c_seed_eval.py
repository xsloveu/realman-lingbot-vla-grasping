from __future__ import annotations

import argparse
import json
import math
import random
from collections import OrderedDict
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import torch

from deploy.lingbot_vla_policy import LingbotVLAServer


TASK = "pick up the red block"


def load_frames(path: Path) -> list[np.ndarray]:
    container = av.open(str(path))
    frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    container.close()
    return frames


def stack_series(series) -> np.ndarray:
    return np.stack([np.asarray(v, dtype=np.float32) for v in series.to_list()])


def find_red_block(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    mask1 = cv2.inRange(hsv, (0, 90, 60), (15, 255, 255))
    mask2 = cv2.inRange(hsv, (165, 90, 60), (180, 255, 255))
    mask = cv2.morphologyEx(
        mask1 | mask2, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 150 or area > 5000:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        center_x = x + w / 2.0
        center_y = y + h / 2.0
        if not (80 <= center_x <= 400 and 70 <= center_y <= 350):
            continue
        if w < 8 or h < 8:
            continue
        candidates.append((area, contour))
    if not candidates:
        return None
    contour = max(candidates, key=lambda item: item[0])[1]
    return cv2.boundingRect(contour)


def shift_block_image(
    frame: np.ndarray, bbox: tuple[int, int, int, int], shift_px: int
) -> np.ndarray | None:
    x, y, w, h = bbox
    margin = 4
    x0 = max(0, x - margin)
    y0 = max(0, y - margin)
    x1 = min(frame.shape[1], x + w + margin)
    y1 = min(frame.shape[0], y + h + margin)
    nx0 = x0 + shift_px
    nx1 = x1 + shift_px
    if nx0 < 0 or nx1 > frame.shape[1]:
        return None

    output = frame.copy()
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    output = cv2.inpaint(output, mask, 3, cv2.INPAINT_TELEA)
    crop = frame[y0:y1, x0:x1].copy()
    output[y0:y1, nx0:nx1] = crop
    return output


def action_from_response(response: dict) -> np.ndarray:
    if "action" in response and response["action"] is not None:
        return np.asarray(response["action"], dtype=np.float32)
    arm = np.asarray(response["action.arm.position"], dtype=np.float32)
    gripper = np.asarray(response["action.effector.position"], dtype=np.float32)
    if gripper.ndim == 1:
        gripper = gripper[:, None]
    return np.concatenate([arm, gripper], axis=1)


def predict(
    server: LingbotVLAServer,
    frame: np.ndarray,
    state: np.ndarray,
    seed: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    random.seed(seed)
    observation = {
        "task": TASK,
        "observation.state": state.astype(np.float32),
        "observation.images.front": frame.astype(np.uint8),
    }
    return action_from_response(server.infer(observation))[:50]


def first_close(values: np.ndarray, threshold: float = 4500.0) -> int | None:
    hits = np.flatnonzero(values >= threshold)
    return int(hits[0]) if len(hits) else None


def safe_mean(values: list[float]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--norm_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--seed_name", required=True)
    parser.add_argument("--episodes", type=int, nargs="+", default=None)
    parser.add_argument("--starts", type=int, nargs="+", default=[0, 50, 100, 150, 200, 250])
    parser.add_argument("--skip_block_shift", action="store_true")
    parser.add_argument("--skip_image_swap", action="store_true")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted((data_path / "data/chunk-000").glob("episode_*.parquet"))
    if args.episodes is None:
        episode_ids = list(range(len(parquet_files)))
    else:
        episode_ids = args.episodes
    selected = set(episode_ids)

    states_by_episode: dict[int, np.ndarray] = {}
    actions_by_episode: dict[int, np.ndarray] = {}
    for episode_id in episode_ids:
        episode = parquet_files[episode_id].stem
        frame = pd.read_parquet(data_path / "data/chunk-000" / f"{episode}.parquet")
        states_by_episode[episode_id] = stack_series(frame["observation.state"])
        actions_by_episode[episode_id] = stack_series(frame["action"])

    frame_cache: OrderedDict[int, list[np.ndarray]] = OrderedDict()

    def frames_for(episode_id: int) -> list[np.ndarray]:
        if episode_id in frame_cache:
            frame_cache.move_to_end(episode_id)
            return frame_cache[episode_id]
        episode = parquet_files[episode_id].stem
        frames = load_frames(
            data_path
            / "videos/chunk-000/observation.images.front"
            / f"{episode}.mp4"
        )
        frame_cache[episode_id] = frames
        while len(frame_cache) > 3:
            frame_cache.popitem(last=False)
        return frames

    server = LingbotVLAServer(
        path_to_pi_model=args.model_path,
        robot_norm_path=args.norm_path,
        use_length=50,
        use_bf16=True,
        num_denoising_step=10,
    )
    server.reset("my_robot")

    rows: list[dict] = []
    block_rows: list[dict] = []
    block_positions: dict[int, float] = {}
    block_boxes: dict[int, tuple[int, int, int, int]] = {}
    detection_total = 0

    for order, episode_id in enumerate(episode_ids):
        episode = parquet_files[episode_id].stem
        states = states_by_episode[episode_id]
        actions = actions_by_episode[episode_id]
        frames = frames_for(episode_id)
        pair_id = (episode_id + 1) % len(parquet_files)
        pair_states = None
        pair_actions = None
        pair_frames = None
        if pair_id in selected:
            pair_states = states_by_episode[pair_id]
            pair_actions = actions_by_episode[pair_id]
            pair_frames = frames_for(pair_id)

        bbox_start = find_red_block(frames[50])
        if bbox_start is not None:
            x, y, w, h = bbox_start
            block_boxes[episode_id] = bbox_start
            block_positions[episode_id] = x + w / 2.0
            detection_total += 1

        for start in args.starts:
            if start + 50 > len(actions) or start + 50 > len(states):
                continue
            normal = predict(
                server,
                frames[start],
                states[start],
                seed=20261129 + episode_id * 1000 + start,
            )
            gt = actions[start : start + 50, :7]
            length = min(len(normal), len(gt), 50)
            normal = normal[:length]
            gt = gt[:length]
            normal_arm = normal[:, :6]
            gt_arm = gt[:, :6]
            static_arm = np.repeat(states[start : start + 1, :6], length, axis=0)

            normal_mae = float(np.mean(np.abs(normal_arm - gt_arm)))
            static_mae = float(np.mean(np.abs(static_arm - gt_arm)))
            error_ratio = normal_mae / static_mae if static_mae > 0 else None
            normal_mae_10 = float(np.mean(np.abs(normal_arm[:10] - gt_arm[:10])))
            static_mae_10 = float(np.mean(np.abs(static_arm[:10] - gt_arm[:10])))
            error_ratio_10 = normal_mae_10 / static_mae_10 if static_mae_10 > 0 else None

            row = {
                "episode_id": episode_id,
                "episode": episode,
                "start": start,
                "normal_mae_arm": normal_mae,
                "static_mae_arm": static_mae,
                "error_ratio": error_ratio,
                "normal_mae_arm_10": normal_mae_10,
                "static_mae_arm_10": static_mae_10,
                "error_ratio_10": error_ratio_10,
                "pred_close_step": first_close(normal[:, 6]),
                "true_close_step": first_close(gt[:, 6]),
            }

            if (
                not args.skip_image_swap
                and pair_frames is not None
                and pair_states is not None
                and pair_actions is not None
            ):
                swapped = predict(
                    server,
                    pair_frames[start],
                    states[start],
                    seed=20261129 + episode_id * 1000 + start,
                )
                swapped = swapped[:length]
                predicted_change = (
                    swapped[:, :6] - normal[:, :6]
                )
                expected_change = (
                    pair_actions[start : start + length, :6]
                    - pair_states[start, :6]
                ) - (
                    gt_arm
                    - states[start, :6]
                )
                row["swap_pair_id"] = pair_id
                row["swap_pred_num"] = float(np.sum(predicted_change * expected_change))
                row["swap_exp_den"] = float(np.sum(expected_change * expected_change))
                row["swap_pred_abs_change"] = float(np.mean(np.abs(predicted_change)))
                row["swap_exp_abs_change"] = float(np.mean(np.abs(expected_change)))

            rows.append(row)

            if (
                not args.skip_block_shift
                and start == 50
                and episode_id in block_boxes
            ):
                normal_end = normal[-1, :6] - states[start, :6]
                for direction in (-60, 60):
                    shifted = shift_block_image(frames[start], block_boxes[episode_id], direction)
                    if shifted is None:
                        continue
                    shifted_pred = predict(
                        server,
                        shifted,
                        states[start],
                        seed=20261129 + episode_id * 1000 + start,
                    )
                    shifted_pred = shifted_pred[:length]
                    shifted_end = shifted_pred[-1, :6] - states[start, :6]
                    block_rows.append(
                        {
                            "episode_id": episode_id,
                            "episode": episode,
                            "start": start,
                            "direction": direction,
                            "predicted_change": (shifted_end - normal_end).tolist(),
                            "predicted_change_abs_mean": float(
                                np.mean(np.abs(shifted_end - normal_end))
                            ),
                            "normal_end": normal_end.tolist(),
                        }
                    )

        if (order + 1) % 10 == 0:
            print(
                f"processed {order + 1}/{len(episode_ids)} episodes; "
                f"chunks={len(rows)} block_shifts={len(block_rows)}",
                flush=True,
            )

    frame_df = pd.DataFrame(rows)
    frame_df.to_csv(save_dir / "per_chunk_metrics.csv", index=False)
    if block_positions:
        pd.DataFrame(
            [
                {
                    "episode_id": episode_id,
                    "x_center": block_positions[episode_id],
                    "bbox_x": block_boxes[episode_id][0],
                    "bbox_y": block_boxes[episode_id][1],
                    "bbox_w": block_boxes[episode_id][2],
                    "bbox_h": block_boxes[episode_id][3],
                }
                for episode_id in sorted(block_positions)
            ]
        ).to_csv(save_dir / "red_block_boxes.csv", index=False)

    by_start = {}
    for start in sorted(frame_df["start"].unique()):
        subset = frame_df[frame_df["start"] == start]
        by_start[str(int(start))] = {
            "n": int(len(subset)),
            "normal_mae_arm": float(subset["normal_mae_arm"].mean()),
            "static_mae_arm": float(subset["static_mae_arm"].mean()),
            "error_ratio": float(
                subset["normal_mae_arm"].sum() / subset["static_mae_arm"].sum()
            ),
            "error_ratio_10": float(
                subset["normal_mae_arm_10"].sum()
                / subset["static_mae_arm_10"].sum()
            ),
        }

    if "swap_pred_num" in frame_df.columns:
        swap_num = float(frame_df["swap_pred_num"].fillna(0).sum())
        swap_den = float(frame_df["swap_exp_den"].fillna(0).sum())
        swap_coeff = swap_num / swap_den if swap_den > 0 else None
        swap_chunks = int(frame_df["swap_pred_num"].notna().sum())
        swap_pred_abs = safe_mean(frame_df["swap_pred_abs_change"].tolist())
        swap_exp_abs = safe_mean(frame_df["swap_exp_abs_change"].tolist())
    else:
        swap_num = 0.0
        swap_den = 0.0
        swap_coeff = None
        swap_chunks = 0
        swap_pred_abs = None
        swap_exp_abs = None

    block_summary = {}
    if block_rows:
        block_df = pd.DataFrame(block_rows)
        block_df.to_csv(save_dir / "block_shift_predictions.csv", index=False)

        x_values = []
        y_values = []
        valid_ids = []
        for episode_id in episode_ids:
            if episode_id not in block_positions:
                continue
            actions = actions_by_episode[episode_id]
            states = states_by_episode[episode_id]
            if 50 + 50 > len(actions):
                continue
            x_values.append(block_positions[episode_id])
            y_values.append(actions[99, :6] - states[50, :6])
            valid_ids.append(episode_id)

        x = np.asarray(x_values, dtype=np.float64)
        y = np.asarray(y_values, dtype=np.float64)
        design = np.stack([np.ones_like(x), x], axis=1)
        betas = np.linalg.lstsq(design, y, rcond=None)[0]
        expected_delta = betas[1] * 60.0
        predicted = design @ betas
        residuals = y - predicted
        r2 = 1.0 - np.sum(residuals**2, axis=0) / np.sum(
            (y - y.mean(axis=0)) ** 2, axis=0
        )

        change_vectors = np.asarray(
            block_df["predicted_change"].map(np.asarray).tolist(), dtype=np.float64
        )
        directions = block_df["direction"].to_numpy(dtype=np.float64) / 60.0
        expected_per_sample = expected_delta[None, :] * directions[:, None]
        block_num = float(np.sum(change_vectors * expected_per_sample))
        block_den = float(np.sum(expected_per_sample**2))
        block_summary = {
            "n_episodes": int(len(block_df)),
            "n_blocks_detected": int(len(valid_ids)),
            "expected_delta_deg": expected_delta.tolist(),
            "expected_delta_abs_mean_deg": float(np.mean(np.abs(expected_delta))),
            "regression_r2": r2.tolist(),
            "regression_r2_mean": float(np.mean(r2)),
            "projection_coefficient": block_num / block_den if block_den > 0 else None,
            "predicted_change_abs_mean_deg": float(
                block_df["predicted_change_abs_mean"].mean()
            ),
        }

    summary = {
        "seed_name": args.seed_name,
        "model_path": args.model_path,
        "norm_path": args.norm_path,
        "data_path": args.data_path,
        "episodes": episode_ids,
        "starts": args.starts,
        "n_chunks": int(len(frame_df)),
        "normal_mae_arm": float(frame_df["normal_mae_arm"].mean()),
        "static_mae_arm": float(frame_df["static_mae_arm"].mean()),
        "error_ratio": float(
            frame_df["normal_mae_arm"].sum() / frame_df["static_mae_arm"].sum()
        ),
        "normal_mae_arm_10": float(frame_df["normal_mae_arm_10"].mean()),
        "static_mae_arm_10": float(frame_df["static_mae_arm_10"].mean()),
        "error_ratio_10": float(
            frame_df["normal_mae_arm_10"].sum()
            / frame_df["static_mae_arm_10"].sum()
        ),
        "by_start": by_start,
        "image_swap": {
            "n_chunks": swap_chunks,
            "projection_numerator": swap_num,
            "projection_denominator": swap_den,
            "following_coefficient": swap_coeff,
            "predicted_abs_change_deg": swap_pred_abs,
            "expected_abs_change_deg": swap_exp_abs,
        },
        "block_shift": block_summary,
        "block_detection_count": int(detection_total),
    }
    (save_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"saved: {save_dir}", flush=True)


if __name__ == "__main__":
    main()
