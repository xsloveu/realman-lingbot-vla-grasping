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
GRAY_VALUE = 127
CLOSE_THRESHOLD = 4500.0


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
    use_length: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    random.seed(seed)
    observation = {
        "task": TASK,
        "observation.state": state.astype(np.float32),
        "observation.images.front": frame.astype(np.uint8),
    }
    return action_from_response(server.infer(observation))[:use_length]


def first_close(values: np.ndarray, threshold: float = CLOSE_THRESHOLD) -> int | None:
    hits = np.flatnonzero(values >= threshold)
    return int(hits[0]) if len(hits) else None


def safe_div(num: float, den: float) -> float | None:
    return float(num / den) if den > 0 else None


def arm_abs_sum(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.abs(pred[:, :6] - gt[:, :6]).sum())


def gripper_abs_sum(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.abs(pred[:, 6] - gt[:, 6]).sum())


def following_terms(
    delta_pred: np.ndarray, delta_expected: np.ndarray
) -> tuple[float, float]:
    left = delta_pred[:, :6].astype(np.float64)
    right = delta_expected[:, :6].astype(np.float64)
    return float(np.sum(left * right)), float(np.sum(right * right))


def write_csv(rows: list[dict], path: Path) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--norm_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--episode_start", type=int, default=0)
    parser.add_argument("--episode_end", type=int, default=-1)
    parser.add_argument("--episodes", type=int, nargs="+", default=None)
    parser.add_argument("--starts", type=int, nargs="+", default=[0, 100, 200])
    parser.add_argument("--use_length", type=int, default=50)
    parser.add_argument("--phase_shift", type=int, default=300)
    parser.add_argument("--block_shift_px", type=int, default=60)
    parser.add_argument("--skip_gray", action="store_true")
    parser.add_argument("--skip_image_swap", action="store_true")
    parser.add_argument("--skip_state_swap", action="store_true")
    parser.add_argument("--skip_phase_swap", action="store_true")
    parser.add_argument("--skip_block_shift", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted((data_path / "data/chunk-000").glob("episode_*.parquet"))
    if args.episodes is not None:
        episode_ids = args.episodes
    else:
        end = len(parquet_files) if args.episode_end < 0 else args.episode_end + 1
        episode_ids = list(range(args.episode_start, end))
    if not episode_ids:
        raise ValueError("No episodes selected")

    selected = set(episode_ids)
    states_by_episode: dict[int, np.ndarray] = {}
    actions_by_episode: dict[int, np.ndarray] = {}
    for episode_id in episode_ids:
        episode = parquet_files[episode_id].stem
        frame = pd.read_parquet(data_path / "data/chunk-000" / f"{episode}.parquet")
        states_by_episode[episode_id] = stack_series(frame["observation.state"])
        actions_by_episode[episode_id] = stack_series(frame["action"])

    n = len(episode_ids)
    n_paired = n - (n % 2)
    pair_shift = n_paired // 2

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
        use_length=args.use_length,
        use_bf16=True,
        num_denoising_step=10,
    )
    server.reset("my_robot")

    per_chunk_path = save_dir / "per_chunk_metrics.csv"
    block_path = save_dir / "block_shift_predictions.csv"
    boxes_path = save_dir / "red_block_boxes.csv"
    rows: list[dict] = []
    block_rows: list[dict] = []
    box_rows: list[dict] = []
    completed: set[tuple[int, int]] = set()

    if args.resume and per_chunk_path.exists():
        old = pd.read_csv(per_chunk_path)
        rows = old.to_dict("records")
        completed = {
            (int(row["episode_id"]), int(row["start"])) for row in rows
        }
    if args.resume and block_path.exists():
        block_rows = pd.read_csv(block_path).to_dict("records")
    if args.resume and boxes_path.exists():
        box_rows = pd.read_csv(boxes_path).to_dict("records")

    started = 0
    for order, episode_id in enumerate(episode_ids):
        episode = parquet_files[episode_id].stem
        states = states_by_episode[episode_id]
        actions = actions_by_episode[episode_id]
        frames = frames_for(episode_id)
        pair_id = None
        pair_states = None
        pair_actions = None
        pair_frames = None
        relative = episode_ids.index(episode_id)
        if relative < n_paired:
            pair_id = episode_ids[(relative + pair_shift) % n_paired]
            pair_states = states_by_episode[pair_id]
            pair_actions = actions_by_episode[pair_id]
            if not args.skip_image_swap:
                pair_frames = frames_for(pair_id)

        for start in args.starts:
            if start + args.use_length > len(actions) or start + args.use_length > len(states):
                continue
            if (episode_id, start) in completed:
                continue
            if start + args.use_length > len(frames):
                continue

            normal = predict(
                server,
                frames[start],
                states[start],
                seed=20261129 + episode_id * 1000 + start,
                use_length=args.use_length,
            )
            gt = actions[start : start + args.use_length, :7]
            length = min(len(normal), len(gt), args.use_length)
            normal = normal[:length]
            gt = gt[:length]
            current_state = states[start]
            static = np.repeat(current_state[None, :], length, axis=0)

            normal_arm_abs = arm_abs_sum(normal, gt)
            static_arm_abs = arm_abs_sum(static, gt)
            normal_gripper_abs = gripper_abs_sum(normal, gt)
            static_gripper_abs = gripper_abs_sum(static, gt)
            normal_motion_abs = float(np.abs(normal[:, :6] - current_state[:6]).mean())
            demo_motion_abs = float(np.abs(gt[:, :6] - current_state[:6]).mean())

            row = {
                "label": args.label,
                "episode_id": episode_id,
                "episode": episode,
                "start": start,
                "pair_id": pair_id,
                "valid_len": length,
                "normal_arm_mae": normal_arm_abs / (length * 6),
                "static_arm_mae": static_arm_abs / (length * 6),
                "normal_arm_abs_sum": normal_arm_abs,
                "static_arm_abs_sum": static_arm_abs,
                "normal_gripper_mae": normal_gripper_abs / length,
                "static_gripper_mae": static_gripper_abs / length,
                "normal_gripper_abs_sum": normal_gripper_abs,
                "static_gripper_abs_sum": static_gripper_abs,
                "normal_motion_abs_mean": normal_motion_abs,
                "demo_motion_abs_mean": demo_motion_abs,
                "normal_end_increment": json.dumps(
                    (normal[-1, :6] - current_state[:6]).tolist()
                ),
                "pred_close_step": first_close(normal[:, 6]),
                "true_close_step": first_close(gt[:, 6]),
            }

            if not args.skip_gray:
                gray = np.full_like(frames[start], GRAY_VALUE)
                gray_pred = predict(
                    server,
                    gray,
                    states[start],
                    seed=20261129 + episode_id * 1000 + start,
                    use_length=args.use_length,
                )[:length]
                row["gray_arm_abs_sum"] = arm_abs_sum(gray_pred, gt)
                row["gray_gripper_abs_sum"] = gripper_abs_sum(gray_pred, gt)
                row["gray_pred_change_abs_mean"] = float(
                    np.abs(gray_pred[:, :6] - normal[:, :6]).mean()
                )

            if pair_id is not None:
                pair_current = pair_states[start]
                pair_gt = pair_actions[start : start + length, :7]

                if not args.skip_image_swap:
                    image_pred = predict(
                        server,
                        pair_frames[start],
                        states[start],
                        seed=20261129 + episode_id * 1000 + start,
                        use_length=args.use_length,
                    )[:length]
                    image_num, image_den = following_terms(
                        image_pred - normal,
                        (pair_gt - pair_current) - (gt - current_state),
                    )
                    row["image_swap_arm_abs_sum"] = arm_abs_sum(image_pred, gt)
                    row["image_swap_gripper_abs_sum"] = gripper_abs_sum(image_pred, gt)
                    row["image_swap_pred_change_abs_mean"] = float(
                        np.abs(image_pred[:, :6] - normal[:, :6]).mean()
                    )
                    row["image_swap_expected_change_abs_mean"] = float(
                        np.abs((pair_gt - pair_current) - (gt - current_state))[:, :6].mean()
                    )
                    row["image_follow_num"] = image_num
                    row["image_follow_den"] = image_den

                if not args.skip_state_swap:
                    state_pred = predict(
                        server,
                        frames[start],
                        pair_states[start],
                        seed=20261129 + episode_id * 1000 + start,
                        use_length=args.use_length,
                    )[:length]
                    state_inc_pred = state_pred - pair_current
                    normal_inc_pred = normal - current_state
                    state_adjusted = state_pred - pair_current + current_state
                    state_num, state_den = following_terms(
                        state_inc_pred - normal_inc_pred,
                        (pair_gt - pair_current) - (gt - current_state),
                    )
                    row["state_swap_arm_abs_sum"] = arm_abs_sum(state_adjusted, gt)
                    row["state_swap_gripper_abs_sum"] = gripper_abs_sum(state_pred, gt)
                    row["state_swap_pred_change_abs_mean"] = float(
                        np.abs(state_pred[:, :6] - normal[:, :6]).mean()
                    )
                    row["state_swap_difference_abs_mean"] = float(
                        np.abs(pair_current[:6] - current_state[:6]).mean()
                    )
                    row["state_follow_num"] = state_num
                    row["state_follow_den"] = state_den

            if not args.skip_phase_swap:
                phase_start = (start + args.phase_shift) % len(frames)
                phase_end = phase_start + length
                if phase_end <= len(frames) and phase_end <= len(actions):
                    phase_pred = predict(
                        server,
                        frames[phase_start],
                        states[start],
                        seed=20261129 + episode_id * 1000 + start,
                        use_length=args.use_length,
                    )[:length]
                    phase_gt = actions[phase_start:phase_end, :7]
                    phase_num, phase_den = following_terms(
                        phase_pred - normal,
                        (phase_gt - states[phase_start]) - (gt - current_state),
                    )
                    row["phase_start"] = phase_start
                    row["phase_swap_arm_abs_sum"] = arm_abs_sum(phase_pred, gt)
                    row["phase_swap_gripper_abs_sum"] = gripper_abs_sum(phase_pred, gt)
                    row["phase_swap_pred_change_abs_mean"] = float(
                        np.abs(phase_pred[:, :6] - normal[:, :6]).mean()
                    )
                    row["phase_swap_expected_change_abs_mean"] = float(
                        np.abs((phase_gt - states[phase_start]) - (gt - current_state))[
                            :, :6
                        ].mean()
                    )
                    row["phase_follow_num"] = phase_num
                    row["phase_follow_den"] = phase_den

            if not args.skip_block_shift:
                bbox = find_red_block(frames[start])
                if bbox is not None:
                    x, y, w, h = bbox
                    if not any(
                        int(item["episode_id"]) == episode_id
                        and int(item["start"]) == start
                        for item in box_rows
                    ):
                        box_rows.append(
                            {
                                "episode_id": episode_id,
                                "start": start,
                                "bbox_x": x,
                                "bbox_y": y,
                                "bbox_w": w,
                                "bbox_h": h,
                                "x_center": x + w / 2.0,
                            }
                        )
                    normal_end = normal[-1, :6] - current_state[:6]
                    for direction in (-args.block_shift_px, args.block_shift_px):
                        shifted = shift_block_image(frames[start], bbox, direction)
                        if shifted is None:
                            continue
                        shifted_pred = predict(
                            server,
                            shifted,
                            states[start],
                            seed=20261129 + episode_id * 1000 + start,
                            use_length=args.use_length,
                        )[:length]
                        shifted_end = shifted_pred[-1, :6] - current_state[:6]
                        block_rows.append(
                            {
                                "label": args.label,
                                "episode_id": episode_id,
                                "episode": episode,
                                "start": start,
                                "direction": direction,
                                "predicted_change": json.dumps(
                                    (shifted_end - normal_end).tolist()
                                ),
                                "predicted_change_abs_mean": float(
                                    np.abs(shifted_end - normal_end).mean()
                                ),
                                "normal_end_increment_abs_mean": float(
                                    np.abs(normal_end).mean()
                                ),
                            }
                        )

            rows.append(row)
            completed.add((episode_id, start))
            started += 1

        if order % 5 == 4 or order == len(episode_ids) - 1:
            write_csv(rows, per_chunk_path)
            if block_rows:
                write_csv(block_rows, block_path)
            if box_rows:
                write_csv(box_rows, boxes_path)
            print(
                f"processed {order + 1}/{len(episode_ids)} episodes; "
                f"chunks={len(rows)} block_samples={len(block_rows)}",
                flush=True,
            )

    write_csv(rows, per_chunk_path)
    if block_rows:
        write_csv(block_rows, block_path)
    if box_rows:
        write_csv(box_rows, boxes_path)

    metadata = {
        "label": args.label,
        "model_path": args.model_path,
        "norm_path": args.norm_path,
        "data_path": args.data_path,
        "episodes": episode_ids,
        "starts": args.starts,
        "use_length": args.use_length,
        "phase_shift": args.phase_shift,
        "block_shift_px": args.block_shift_px,
        "n_selected_episodes": n,
        "n_paired_episodes": n_paired,
        "pair_shift": pair_shift,
        "n_chunks": len(rows),
        "n_block_samples": len(block_rows),
    }
    (save_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)
    print(f"saved: {save_dir}", flush=True)


if __name__ == "__main__":
    main()
