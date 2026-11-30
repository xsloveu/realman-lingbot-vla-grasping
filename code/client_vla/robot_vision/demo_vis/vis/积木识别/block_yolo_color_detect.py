from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DEMO_VIS_DIR = SCRIPT_DIR.parents[1]
MODELS_DIR = DEMO_VIS_DIR / "models"
DEFAULT_MODEL_NAME = "yolov8s-worldv2.pt"
DEFAULT_WEIGHTS_DIR = MODELS_DIR / "weights"

for path in (DEFAULT_WEIGHTS_DIR, DEFAULT_WEIGHTS_DIR / "clip", DEFAULT_WEIGHTS_DIR / "ultralytics"):
    path.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("YOLO_CONFIG_DIR", str(DEFAULT_WEIGHTS_DIR / "ultralytics"))
os.environ.setdefault("TORCH_HOME", str(DEFAULT_WEIGHTS_DIR / "torch"))
os.environ.setdefault("HF_HOME", str(DEFAULT_WEIGHTS_DIR / "huggingface"))


COLOR_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [((0, 80, 50), (10, 255, 255)), ((170, 80, 50), (180, 255, 255))],
    "orange": [((10, 80, 60), (24, 255, 255))],
    "yellow": [((24, 70, 70), (38, 255, 255))],
    "green": [((38, 55, 45), (85, 255, 255))],
    "cyan": [((85, 45, 45), (100, 255, 255))],
    "blue": [((100, 55, 35), (132, 255, 255))],
    "purple": [((132, 45, 35), (165, 255, 255))],
    "white": [((0, 0, 145), (180, 65, 255))],
    "black": [((0, 0, 0), (180, 255, 65))],
}


@dataclass(frozen=True)
class YoloCandidate:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]


@dataclass(frozen=True)
class ColorSegmentation:
    color_name: str
    area: float
    center: tuple[int, int]
    bbox: tuple[int, int, int, int]
    angle_deg: float
    mask: np.ndarray
    contour: np.ndarray
    rect_points: np.ndarray


def parse_csv(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def has_clip_module() -> bool:
    return importlib.util.find_spec("clip") is not None


def configure_ultralytics_paths(weights_dir: Path) -> None:
    from ultralytics import utils as yolo_utils

    weights_dir.mkdir(parents=True, exist_ok=True)
    yolo_utils.SETTINGS.update({"weights_dir": str(weights_dir)})
    yolo_utils.WEIGHTS_DIR = weights_dir

    text_model_module = os.sys.modules.get("ultralytics.nn.text_model")
    if text_model_module is not None:
        text_model_module.WEIGHTS_DIR = weights_dir


class YoloDetector:
    def __init__(
        self,
        model_path: str,
        class_prompts: list[str],
        conf: float,
        iou: float,
        imgsz: int,
        device: str | None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency: ultralytics. Install it in your environment first."
            ) from exc

        configure_ultralytics_paths(DEFAULT_WEIGHTS_DIR)
        self.class_prompts = class_prompts
        self.allowed_labels = {label.lower() for label in class_prompts}
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device

        if has_clip_module():
            try:
                from ultralytics import YOLOWorld

                self.model = YOLOWorld(model_path)
                if class_prompts:
                    self.model.set_classes(class_prompts)
                print(f"Loaded YOLO-World model: {model_path}")
                return
            except (ImportError, AttributeError):
                pass

        self.model = YOLO(model_path)
        print(f"Loaded YOLO model: {model_path}")
        if class_prompts:
            print("If this is a normal YOLO model, class names must match the trained labels exactly.")

    def detect(self, frame: np.ndarray) -> list[YoloCandidate]:
        kwargs: dict[str, Any] = {
            "source": frame,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device:
            kwargs["device"] = self.device

        results = self.model.predict(**kwargs)
        if not results:
            return []

        result = results[0]
        names = result.names or getattr(self.model, "names", {})
        candidates: list[YoloCandidate] = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = str(names.get(cls_id, cls_id))
            if self.allowed_labels and label.lower() not in self.allowed_labels:
                continue
            x1, y1, x2, y2 = [int(round(value)) for value in box.xyxy[0].tolist()]
            candidates.append(YoloCandidate(label=label, confidence=float(box.conf[0]), bbox=(x1, y1, x2, y2)))
        return candidates


def clamp_bbox(
    bbox: tuple[int, int, int, int],
    frame_shape: tuple[int, int, int],
    padding: int,
) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    return (
        max(0, x1 - padding),
        max(0, y1 - padding),
        min(width - 1, x2 + padding),
        min(height - 1, y2 + padding),
    )


def build_color_mask(hsv_roi: np.ndarray, color_names: list[str]) -> dict[str, np.ndarray]:
    masks: dict[str, np.ndarray] = {}
    kernel = np.ones((5, 5), np.uint8)
    for color_name in color_names:
        ranges = COLOR_RANGES.get(color_name)
        if not ranges:
            continue
        mask = np.zeros(hsv_roi.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv_roi, np.array(lower), np.array(upper)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        masks[color_name] = mask
    return masks


def segment_block_color(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    color_names: list[str],
    min_area: float,
    padding: int,
) -> ColorSegmentation | None:
    x1, y1, x2, y2 = clamp_bbox(bbox, frame.shape, padding)
    if x2 <= x1 or y2 <= y1:
        return None

    roi = frame[y1 : y2 + 1, x1 : x2 + 1]
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    masks = build_color_mask(hsv_roi, color_names)

    best: ColorSegmentation | None = None
    for color_name, mask in masks.items():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue

        moments = cv2.moments(contour)
        if abs(moments["m00"]) < 1e-6:
            continue

        cx = int(moments["m10"] / moments["m00"]) + x1
        cy = int(moments["m01"] / moments["m00"]) + y1
        rx, ry, rw, rh = cv2.boundingRect(contour)
        rect = cv2.minAreaRect(contour)
        angle = float(rect[2])
        if rect[1][0] < rect[1][1]:
            angle += 90.0

        rect_points = cv2.boxPoints(rect).astype(int)
        rect_points[:, 0] += x1
        rect_points[:, 1] += y1

        global_contour = contour.copy()
        global_contour[:, 0, 0] += x1
        global_contour[:, 0, 1] += y1

        segmentation = ColorSegmentation(
            color_name=color_name,
            area=area,
            center=(cx, cy),
            bbox=(x1 + rx, y1 + ry, x1 + rx + rw, y1 + ry + rh),
            angle_deg=angle,
            mask=mask,
            contour=global_contour,
            rect_points=rect_points,
        )
        if best is None or segmentation.area > best.area:
            best = segmentation
    return best


def choose_candidate(candidates: list[YoloCandidate], frame_shape: tuple[int, int, int]) -> YoloCandidate | None:
    if not candidates:
        return None
    height, width = frame_shape[:2]
    min_x, max_x = int(width * 0.03), int(width * 0.97)
    min_y, max_y = int(height * 0.03), int(height * 0.97)
    valid = []
    for candidate in candidates:
        x1, y1, x2, y2 = candidate.bbox
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if area > 0 and min_x <= cx <= max_x and min_y <= cy <= max_y:
            valid.append(candidate)
    return max(valid, key=lambda item: item.confidence) if valid else None


def draw_detection(
    frame: np.ndarray,
    candidates: list[YoloCandidate],
    selected: YoloCandidate | None,
    segmentation: ColorSegmentation | None,
) -> np.ndarray:
    output = frame.copy()
    for candidate in candidates:
        x1, y1, x2, y2 = candidate.bbox
        color = (80, 180, 80) if candidate == selected else (120, 120, 120)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            output,
            f"{candidate.label} {candidate.confidence:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    if segmentation is not None:
        cv2.drawContours(output, [segmentation.contour], -1, (0, 255, 255), 2)
        cv2.polylines(output, [segmentation.rect_points], True, (255, 0, 255), 2)
        cx, cy = segmentation.center
        cv2.circle(output, (cx, cy), 6, (0, 0, 255), -1)
        text = f"{segmentation.color_name} center=({cx},{cy}) angle={segmentation.angle_deg:.1f}"
        cv2.putText(output, text, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 255, 255), 2)
    elif selected is not None:
        cv2.putText(output, "YOLO found target, HSV color mask not found", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)
    else:
        cv2.putText(output, "No YOLO target", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

    cv2.putText(output, "Q quit  P print  S save", (18, output.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return output


def print_result(selected: YoloCandidate | None, segmentation: ColorSegmentation | None) -> None:
    if selected is None:
        print("No YOLO target.")
        return
    print("YOLO target:")
    print(f"  label={selected.label}, conf={selected.confidence:.3f}, bbox={selected.bbox}")
    if segmentation is None:
        print("  HSV segmentation: not found")
        return
    print("HSV segmentation:")
    print(f"  color={segmentation.color_name}, area={segmentation.area:.1f}")
    print(f"  center_pixel={segmentation.center}, color_bbox={segmentation.bbox}, angle_deg={segmentation.angle_deg:.2f}")
    print("  Future depth hook: take median depth from pixels where mask > 0 inside the YOLO ROI.")


def list_available_models(models_dir: Path) -> list[Path]:
    patterns = ("*.pt", "*.onnx", "*.engine")
    models: list[Path] = []
    if models_dir.exists():
        for pattern in patterns:
            models.extend(models_dir.rglob(pattern))
    return sorted(models)


def resolve_model_path(raw_model: str, models_dir: Path) -> Path:
    candidate = Path(raw_model).expanduser()
    if candidate.exists():
        return candidate.resolve()

    if not candidate.is_absolute():
        local_candidate = models_dir / candidate
        if local_candidate.exists():
            return local_candidate.resolve()

    available = list_available_models(models_dir)
    if available:
        model_list = "\n".join(f"  - {item}" for item in available)
    else:
        model_list = "  (no .pt/.onnx/.engine files found)"
    raise FileNotFoundError(
        f"YOLO model not found: {raw_model}\n"
        f"Models directory: {models_dir}\n"
        f"Available local models:\n{model_list}"
    )


def camera_backend_value(name: str) -> int:
    normalized = name.lower()
    if normalized == "auto":
        return cv2.CAP_ANY
    if normalized == "v4l2":
        return cv2.CAP_V4L2
    if normalized == "dshow":
        return cv2.CAP_DSHOW
    raise ValueError("Unsupported camera backend: " + name)


def set_camera_properties(cap: cv2.VideoCapture, args: argparse.Namespace) -> None:
    if args.fourcc:
        fourcc = cv2.VideoWriter_fourcc(*args.fourcc[:4])
        cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if args.fps > 0:
        cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def open_camera(args: argparse.Namespace) -> cv2.VideoCapture:
    backend = camera_backend_value(args.camera_backend)
    if backend == cv2.CAP_ANY:
        cap = cv2.VideoCapture(args.camera_index)
    else:
        cap = cv2.VideoCapture(args.camera_index, backend)
    if cap.isOpened():
        set_camera_properties(cap, args)
        return cap

    cap.release()
    fallback_backend = cv2.CAP_ANY
    if backend != fallback_backend:
        cap = cv2.VideoCapture(args.camera_index)
        if cap.isOpened():
            set_camera_properties(cap, args)
            print("Camera backend fallback: auto")
            return cap

    raise RuntimeError(f"Failed to open camera index {args.camera_index} with backend {args.camera_backend}")


def list_camera_devices(max_index: int, backend_name: str) -> None:
    print("Linux video devices:")
    devices = sorted(glob.glob('/dev/video*'))
    if devices:
        for device in devices:
            print(f"  {device}")
    else:
        print("  (none)")

    backend = camera_backend_value(backend_name)
    print(f"\nOpenCV probe, backend={backend_name}:")
    for index in range(max_index + 1):
        cap = cv2.VideoCapture(index) if backend == cv2.CAP_ANY else cv2.VideoCapture(index, backend)
        opened = cap.isOpened()
        if opened:
            width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            fps = cap.get(cv2.CAP_PROP_FPS)
            fourcc_raw = int(cap.get(cv2.CAP_PROP_FOURCC))
            fourcc = ''.join(chr((fourcc_raw >> 8 * i) & 0xFF) for i in range(4)).strip()
            print(f"  index {index}: opened, width={width:.0f}, height={height:.0f}, fps={fps:.1f}, fourcc={fourcc!r}")
        else:
            print(f"  index {index}: not opened")
        cap.release()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect rectangular colored blocks with YOLO first, then HSV color segmentation inside the YOLO ROI.")
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index for the local computer camera.")
    parser.add_argument("--camera-backend", default="v4l2" if platform.system() == "Linux" else "dshow", choices=["auto", "v4l2", "dshow"], help="OpenCV backend. Use v4l2 in WSL/Linux; use dshow on native Windows.")
    parser.add_argument("--list-cameras", action="store_true", help="Probe /dev/video* and OpenCV camera indexes, then exit before loading YOLO.")
    parser.add_argument("--max-camera-index", type=int, default=6, help="Highest camera index to probe with --list-cameras.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--fourcc", default="MJPG", help="Camera pixel format, usually MJPG or YUYV. Empty string leaves default unchanged.")
    parser.add_argument("--max-read-failures", type=int, default=3, help="Exit after this many consecutive cap.read() failures.")
    parser.add_argument("--read-retry-sleep", type=float, default=0.5)
    parser.add_argument("--models-dir", default=str(MODELS_DIR), help="Directory containing local YOLO models.")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="YOLO model file name inside --models-dir, or an absolute model path.")
    parser.add_argument("--list-models", action="store_true", help="List local models from --models-dir and exit.")
    parser.add_argument("--classes", default="block,cube,toy block,wooden block,lego brick,building block,brick", help="Comma-separated YOLO class prompts or trained labels.")
    parser.add_argument("--colors", default="red,orange,yellow,green,cyan,blue,purple,white,black", help="Comma-separated HSV color names to segment.")
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="", help="YOLO device, such as cpu, 0, cuda:0. Empty lets Ultralytics choose.")
    parser.add_argument("--min-area", type=float, default=300.0, help="Minimum contour area in the YOLO ROI.")
    parser.add_argument("--padding", type=int, default=4, help="Pixels added around YOLO bbox before HSV segmentation.")
    parser.add_argument("--fallback-full-frame", action="store_true", help="Debug HSV segmentation on the full frame when YOLO finds nothing.")
    parser.add_argument("--save-dir", default=str(SCRIPT_DIR / "captures"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    models_dir = Path(args.models_dir).expanduser()
    if args.list_models:
        print(f"Models directory: {models_dir}")
        models = list_available_models(models_dir)
        if not models:
            print("No .pt/.onnx/.engine files found.")
        for model in models:
            print(model)
        return

    if args.list_cameras:
        list_camera_devices(args.max_camera_index, args.camera_backend)
        return

    model_path = resolve_model_path(args.model, models_dir)

    class_prompts = parse_csv(args.classes)
    color_names = [name.lower() for name in parse_csv(args.colors)]
    unknown_colors = [name for name in color_names if name not in COLOR_RANGES]
    if unknown_colors:
        raise ValueError(f"Unsupported colors: {unknown_colors}. Supported: {sorted(COLOR_RANGES)}")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    detector = YoloDetector(
        model_path=str(model_path),
        class_prompts=class_prompts,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device or None,
    )

    cap = open_camera(args)

    print(f"Using model: {model_path}")
    print(f"Models directory: {models_dir}")
    print(f"Camera opened: index={args.camera_index}, backend={args.camera_backend}, target size={args.width}x{args.height}, fps={args.fps}, fourcc={args.fourcc or 'default'}")
    print(f"YOLO classes: {class_prompts}")
    print(f"HSV colors: {color_names}")
    print("Keys: Q quit, P print current result, S save annotated frame")

    selected: YoloCandidate | None = None
    segmentation: ColorSegmentation | None = None
    failed_reads = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                failed_reads += 1
                print(f"Failed to read camera frame ({failed_reads}/{args.max_read_failures}).")
                if failed_reads >= args.max_read_failures:
                    raise RuntimeError(
                        "Camera opened but no frames arrived. In WSL this usually means the Windows camera is not attached to WSL, "
                        "or the selected /dev/video index/format is wrong. Try --list-cameras, --camera-index 1, --fourcc YUYV, "
                        "or test outside WSL with native Windows Python. For USB cameras, attach the device to WSL with usbipd-win."
                    )
                time.sleep(args.read_retry_sleep)
                continue
            failed_reads = 0

            candidates = detector.detect(frame)
            selected = choose_candidate(candidates, frame.shape)
            segmentation = None
            if selected is not None:
                segmentation = segment_block_color(frame, selected.bbox, color_names, args.min_area, args.padding)
            elif args.fallback_full_frame:
                height, width = frame.shape[:2]
                full_frame_candidate = YoloCandidate(label="full_frame_debug", confidence=0.0, bbox=(0, 0, width - 1, height - 1))
                selected = full_frame_candidate
                candidates = [full_frame_candidate]
                segmentation = segment_block_color(frame, selected.bbox, color_names, args.min_area, args.padding)

            preview = draw_detection(frame, candidates, selected, segmentation)
            cv2.imshow("YOLO + HSV colored block detection", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("p"), ord("P")):
                print_result(selected, segmentation)
            if key in (ord("s"), ord("S")):
                output_path = save_dir / f"block_detect_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(str(output_path), preview)
                print(f"Saved: {output_path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
