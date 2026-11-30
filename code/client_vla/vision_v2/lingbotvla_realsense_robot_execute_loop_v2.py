#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import tempfile
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont


PACKAGE_DIR = Path(__file__).resolve().parent
CLIENT_ROOT = PACKAGE_DIR.parent
BASE_SCRIPT = Path(
    os.environ.get(
        "LINGBOT_BASE_SCRIPT",
        str(CLIENT_ROOT / "robot_runtime" / "my_code" / "lingbotvla_realsense_robot_execute_loop_laoshi2.py"),
    )
).expanduser()
MY_CODE_DIR = BASE_SCRIPT.parent
DEFAULT_V2_CONFIG = PACKAGE_DIR / "config_v2_client.yaml"
DEFAULT_RUN_LOG_DIR = os.environ.get("LINGBOT_RUN_LOG_DIR", str(CLIENT_ROOT / "runs"))


def parse_wrapper_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "V2 YOLO-Attention wrapper for lingbotvla_realsense_robot_execute_loop_laoshi2.py. "
            "Unknown args are forwarded to the base robot execution script."
        ),
        add_help=True,
    )
    parser.add_argument("--v2-process-dir", default="/tmp/v2_yolo_attention_process")
    parser.add_argument("--v2-process-figure", default="", help="Default: <v2-process-dir>/v2_guided_vision_process.png")
    parser.add_argument("--v2-no-show-debug-window", action="store_true", help="Disable live OpenCV V2 debug window.")
    parser.add_argument("--v2-debug-every", type=int, default=1)
    parser.add_argument("--v2-max-debug-images", type=int, default=500)
    parser.add_argument("--v2-keep-temp-config", action="store_true")
    return parser.parse_known_args(argv)


def has_option(args: list[str], name: str) -> bool:
    return name in args or any(arg.startswith(name + "=") for arg in args)


def make_v2_config(wrapper: argparse.Namespace) -> Path:
    data = yaml.safe_load(DEFAULT_V2_CONFIG.read_text()) or {}
    process_dir = Path(wrapper.v2_process_dir).expanduser()
    v2_debug_dir = process_dir / "v2_debug"
    process_dir.mkdir(parents=True, exist_ok=True)
    v2_debug_dir.mkdir(parents=True, exist_ok=True)

    data["save_debug"] = True
    data["show_debug_window"] = not wrapper.v2_no_show_debug_window
    data["debug_every_n"] = max(1, int(wrapper.v2_debug_every))
    data["max_debug_images"] = int(wrapper.v2_max_debug_images)
    data["debug_dir"] = str(v2_debug_dir)
    if "yolo_weight" in data and not Path(str(data["yolo_weight"])).is_absolute():
        data["yolo_weight"] = str((PACKAGE_DIR / str(data["yolo_weight"])).resolve())

    fd, temp_path = tempfile.mkstemp(prefix="v2_client_runtime_", suffix=".yaml", dir=str(process_dir))
    Path(temp_path).write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    try:
        import os

        os.close(fd)
    except Exception:
        pass
    return Path(temp_path)


def latest(path: Path, pattern: str) -> Path | None:
    files = sorted(path.glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def find_matching_v2_files(v2_debug_dir: Path) -> dict[str, Path]:
    original = latest(v2_debug_dir, "*_original.jpg")
    if original is None:
        return {}
    stem = original.name[: -len("_original.jpg")]
    files = {
        "Original RGB": original,
        "YOLO boxes debug": v2_debug_dir / f"{stem}_boxes.jpg",
        "Attention mask": v2_debug_dir / f"{stem}_mask.png",
        "Exact VLA input": v2_debug_dir / f"{stem}_v2_attention.jpg",
    }
    return {k: v for k, v in files.items() if v.exists()}


def load_image_rgb(path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def draw_arrow(draw: ImageDraw.ImageDraw, x1: int, y: int, x2: int) -> None:
    draw.line((x1, y, x2, y), fill=(30, 30, 30), width=3)
    draw.polygon([(x2, y), (x2 - 12, y - 7), (x2 - 12, y + 7)], fill=(30, 30, 30))


def build_process_figure(process_dir: Path, figure_path: Path) -> Path | None:
    v2_debug_dir = process_dir / "v2_debug"
    vla_debug_dir = process_dir / "vla_debug"
    panels = find_matching_v2_files(v2_debug_dir)
    vla_input = latest(vla_debug_dir, "infer_*.jpg")
    if vla_input is not None:
        panels["Execution debug only"] = vla_input

    if len(panels) < 2:
        print(f"[WARN] Not enough V2 debug images to build process figure in {v2_debug_dir}")
        return None

    panel_w, panel_h = 360, 270
    gap = 42
    top_h = 70
    bottom_h = 88
    labels = list(panels.keys())
    paths = list(panels.values())
    width = len(paths) * panel_w + (len(paths) - 1) * gap + 60
    height = top_h + panel_h + bottom_h
    fig = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(fig)

    try:
        title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
        label_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
        small_font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except Exception:
        title_font = ImageFont.load_default()
        label_font = ImageFont.load_default()
        small_font = ImageFont.load_default()

    title = "V2 YOLO-Guided Visual Prompting for VLA Grasp Execution"
    tw, _ = text_size(draw, title, title_font)
    draw.text(((width - tw) // 2, 20), title, fill=(0, 0, 0), font=title_font)

    x = 30
    panel_y = top_h
    centers = []
    for idx, (label, path) in enumerate(zip(labels, paths)):
        img = load_image_rgb(path, (panel_w, panel_h))
        fig.paste(img, (x, panel_y))
        draw.rectangle((x, panel_y, x + panel_w, panel_y + panel_h), outline=(40, 40, 40), width=2)
        lw, _ = text_size(draw, label, label_font)
        draw.text((x + (panel_w - lw) // 2, panel_y + panel_h + 12), label, fill=(0, 0, 0), font=label_font)
        step = f"Step {idx + 1}"
        sw, sh = text_size(draw, step, small_font)
        badge_w = sw + 22
        badge_h = sh + 16
        bx2 = x + panel_w - 10
        by1 = panel_y + 10
        bx1 = bx2 - badge_w
        by2 = by1 + badge_h
        draw.rounded_rectangle((bx1, by1, bx2, by2), radius=8, fill=(0, 0, 0))
        draw.text((bx1 + 11, by1 + 7), step, fill=(255, 255, 255), font=small_font)
        centers.append((x + panel_w, panel_y + panel_h // 2))
        if idx < len(paths) - 1:
            draw_arrow(draw, x + panel_w + 8, panel_y + panel_h // 2, x + panel_w + gap - 8)
        x += panel_w + gap

    caption = (
        "Only the Exact VLA input panel is sent to the policy. Execution debug overlays, including action text, are visualization-only."
    )
    draw.text((32, height - 36), caption, fill=(45, 45, 45), font=small_font)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.save(figure_path, quality=96)
    return figure_path


def main() -> None:
    wrapper, forwarded = parse_wrapper_args(sys.argv[1:])
    process_dir = Path(wrapper.v2_process_dir).expanduser()
    figure_path = Path(wrapper.v2_process_figure).expanduser() if wrapper.v2_process_figure else process_dir / "v2_guided_vision_process.png"
    runtime_config = make_v2_config(wrapper)
    process_dir.mkdir(parents=True, exist_ok=True)
    (process_dir / "vla_debug").mkdir(parents=True, exist_ok=True)

    if str(MY_CODE_DIR) not in sys.path:
        sys.path.insert(0, str(MY_CODE_DIR))
    if str(PACKAGE_DIR) not in sys.path:
        sys.path.insert(0, str(PACKAGE_DIR))

    run_args = list(forwarded)
    if not has_option(run_args, "--enable-v2-image-enhancer"):
        run_args.append("--enable-v2-image-enhancer")
    if not has_option(run_args, "--v2-package-dir"):
        run_args += ["--v2-package-dir", str(PACKAGE_DIR)]
    if not has_option(run_args, "--v2-config"):
        run_args += ["--v2-config", str(runtime_config)]
    if not has_option(run_args, "--debug-vision-dir"):
        run_args += ["--debug-vision-dir", str(process_dir / "vla_debug")]
    if not has_option(run_args, "--debug-save-every"):
        run_args += ["--debug-save-every", "1"]
    if not has_option(run_args, "--run-video-dir"):
        run_args += ["--run-video-dir", DEFAULT_RUN_LOG_DIR]

    print("[V2] Running base script:", BASE_SCRIPT)
    print("[V2] Runtime config:", runtime_config)
    print("[V2] Process output dir:", process_dir)
    print("[V2] Policy WebSocket: keepalive ping disabled, auto-reconnect on drop")
    try:
        sys.argv = [str(BASE_SCRIPT)] + run_args
        runpy.run_path(str(BASE_SCRIPT), run_name="__main__")
    finally:
        out = build_process_figure(process_dir, figure_path)
        if out is not None:
            print(f"[V2] Process figure saved: {out}")
        if not wrapper.v2_keep_temp_config:
            try:
                runtime_config.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    main()
