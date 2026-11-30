from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

try:
    import cv2
except Exception:
    cv2 = None


@dataclass
class YoloAttentionConfig:
    yolo_weight: str
    conf: float = 0.25
    iou: float = 0.45
    imgsz: int = 640
    device: str = "cpu"
    expand_ratio: float = 1.35
    outside_brightness: float = 0.55
    outside_saturation: float = 0.65
    blur_kernel: int = 7
    draw_boxes_on_image: bool = False
    box_width: int = 3
    fallback_original_if_no_detection: bool = True
    save_debug: bool = False
    show_debug_window: bool = False
    debug_window_name: str = "V2 YOLO Attention Debug"
    debug_dir: str = "v2_yolo_attention/outputs_debug"
    debug_every_n: int = 10
    max_debug_images: int = 200
    protect_classes: tuple[str, ...] = ()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "YoloAttentionConfig":
        data = yaml.safe_load(Path(path).read_text()) or {}
        data["protect_classes"] = tuple(data.get("protect_classes") or ())
        return cls(**data)


class YoloAttentionPreprocessor:
    """YOLO-guided attention preprocessor for VLA inference images."""

    def __init__(self, config: YoloAttentionConfig):
        from ultralytics import YOLO

        self.config = config
        self.model = YOLO(config.yolo_weight)
        self.names = self._normalize_names(getattr(self.model, "names", {}))
        self.protect_classes = set(config.protect_classes)
        self.debug_dir = Path(config.debug_dir)
        if config.save_debug:
            self.debug_dir.mkdir(parents=True, exist_ok=True)
        self.show_debug_window = bool(config.show_debug_window)
        if self.show_debug_window and cv2 is None:
            print("WARN: OpenCV is not available; realtime debug window disabled.")
            self.show_debug_window = False
        self.counter = 0
        print("V2 YOLO-Attention initialized")
        print("YOLO weight:", config.yolo_weight)
        print("YOLO classes:", self.names)
        print("Protected classes:", sorted(self.protect_classes) if self.protect_classes else "ALL")

    @staticmethod
    def _normalize_names(names) -> dict[int, str]:
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        return {i: str(v) for i, v in enumerate(names)}

    def __call__(self, image: np.ndarray, image_key: str = "image") -> np.ndarray:
        if not isinstance(image, np.ndarray):
            image = np.asarray(image)
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected HWC RGB image for {image_key}, got shape {image.shape}")
        if image.dtype != np.uint8:
            image_uint8 = np.clip(image, 0, 255).astype(np.uint8)
        else:
            image_uint8 = image

        result = self.model.predict(
            source=image_uint8,
            conf=self.config.conf,
            iou=self.config.iou,
            imgsz=self.config.imgsz,
            device=self.config.device,
            verbose=False,
        )[0]
        boxes = self._filtered_boxes(result, image_uint8.shape[1], image_uint8.shape[0])
        if not boxes and self.config.fallback_original_if_no_detection:
            self._maybe_debug(image_uint8, image_uint8, boxes, image_key, no_detection=True)
            return image_uint8.copy()

        mask = self._build_mask(image_uint8.shape[1], image_uint8.shape[0], boxes)
        enhanced = self._apply_attention(image_uint8, mask, boxes)
        self._maybe_debug(image_uint8, enhanced, boxes, image_key, mask=mask)
        return enhanced

    def _filtered_boxes(self, result, width: int, height: int) -> list[tuple[int, int, int, int, str, float]]:
        kept = []
        if result.boxes is None:
            return kept
        xyxy = result.boxes.xyxy.detach().cpu().numpy()
        cls_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
        confs = result.boxes.conf.detach().cpu().numpy()
        for box, cls_id, conf in zip(xyxy, cls_ids, confs):
            name = self.names.get(int(cls_id), str(cls_id))
            if self.protect_classes and name not in self.protect_classes:
                continue
            x1, y1, x2, y2 = self._expand_box(box, width, height)
            kept.append((x1, y1, x2, y2, name, float(conf)))
        return kept

    def _expand_box(self, box: Iterable[float], width: int, height: int) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = [float(v) for v in box]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        bw = max(1.0, x2 - x1) * self.config.expand_ratio
        bh = max(1.0, y2 - y1) * self.config.expand_ratio
        nx1 = max(0, int(round(cx - bw / 2.0)))
        ny1 = max(0, int(round(cy - bh / 2.0)))
        nx2 = min(width, int(round(cx + bw / 2.0)))
        ny2 = min(height, int(round(cy + bh / 2.0)))
        return nx1, ny1, nx2, ny2

    @staticmethod
    def _build_mask(width: int, height: int, boxes: list[tuple[int, int, int, int, str, float]]) -> Image.Image:
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        for x1, y1, x2, y2, _, _ in boxes:
            draw.rectangle((x1, y1, x2, y2), fill=255)
        return mask.filter(ImageFilter.GaussianBlur(radius=3))

    def _apply_attention(
        self,
        image: np.ndarray,
        mask: Image.Image,
        boxes: list[tuple[int, int, int, int, str, float]],
    ) -> np.ndarray:
        original = Image.fromarray(image, mode="RGB")
        k = int(self.config.blur_kernel)
        if k > 0 and k % 2 == 0:
            k += 1
        radius = max(0, k // 2)
        background = original.filter(ImageFilter.GaussianBlur(radius=radius)) if radius else original.copy()
        background = ImageEnhance.Brightness(background).enhance(self.config.outside_brightness)
        background = ImageEnhance.Color(background).enhance(self.config.outside_saturation)
        composed = Image.composite(original, background, mask)
        if self.config.draw_boxes_on_image:
            draw = ImageDraw.Draw(composed)
            width = max(1, int(self.config.box_width))
            for x1, y1, x2, y2, _name, _conf in boxes:
                # This red rectangle is part of the V2 model input when enabled.
                # Class/confidence text is intentionally debug-only.
                draw.rectangle((x1, y1, x2, y2), outline=(255, 40, 40), width=width)
        return np.asarray(composed, dtype=np.uint8)

    def _maybe_debug(
        self,
        original: np.ndarray,
        enhanced: np.ndarray,
        boxes: list[tuple[int, int, int, int, str, float]],
        image_key: str,
        mask: Image.Image | None = None,
        no_detection: bool = False,
    ) -> None:
        self.counter += 1
        cfg = self.config
        if self.counter % max(1, cfg.debug_every_n) != 0:
            return
        if self.show_debug_window:
            self._show_debug_window(original, enhanced, boxes, mask, no_detection)
        if not cfg.save_debug:
            return
        if self.counter > cfg.max_debug_images:
            return
        safe_key = image_key.replace("/", "_").replace(".", "_")
        stem = f"{self.counter:05d}_{int(time.time() * 1000)}_{safe_key}"
        Image.fromarray(original).save(self.debug_dir / f"{stem}_original.jpg", quality=92)
        Image.fromarray(enhanced).save(self.debug_dir / f"{stem}_v2_attention.jpg", quality=92)
        if mask is not None:
            mask.save(self.debug_dir / f"{stem}_mask.png")
        boxed = Image.fromarray(original.copy())
        draw = ImageDraw.Draw(boxed)
        for x1, y1, x2, y2, _name, _conf in boxes:
            draw.rectangle((x1, y1, x2, y2), outline=(255, 40, 40), width=3)
        if no_detection:
            draw.text((8, 8), "NO DETECTION: ORIGINAL IMAGE USED", fill=(255, 40, 40))
        boxed.save(self.debug_dir / f"{stem}_boxes.jpg", quality=92)


    def _draw_boxes(
        self,
        image: np.ndarray,
        boxes: list[tuple[int, int, int, int, str, float]],
        no_detection: bool = False,
    ) -> np.ndarray:
        boxed = Image.fromarray(image.copy())
        draw = ImageDraw.Draw(boxed)
        for x1, y1, x2, y2, _name, _conf in boxes:
            draw.rectangle((x1, y1, x2, y2), outline=(255, 40, 40), width=3)
        if no_detection:
            draw.text((8, 8), "NO DETECTION: ORIGINAL IMAGE USED", fill=(255, 40, 40))
        return np.asarray(boxed, dtype=np.uint8)

    def _show_debug_window(
        self,
        original: np.ndarray,
        enhanced: np.ndarray,
        boxes: list[tuple[int, int, int, int, str, float]],
        mask: Image.Image | None,
        no_detection: bool = False,
    ) -> None:
        if cv2 is None:
            return
        boxed = self._draw_boxes(original, boxes, no_detection=no_detection)
        if mask is None:
            mask_rgb = np.zeros_like(original)
        else:
            mask_arr = np.asarray(mask, dtype=np.uint8)
            mask_rgb = np.repeat(mask_arr[:, :, None], 3, axis=2)

        panels = [original, boxed, mask_rgb, enhanced]
        labels = ["original", "boxes", "mask", "v2_attention"]
        labelled = []
        for panel, label in zip(panels, labels):
            canvas = panel.copy()
            cv2.putText(canvas, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 1, cv2.LINE_AA)
            labelled.append(canvas)

        view_rgb = np.concatenate(labelled, axis=1)
        max_width = 1600
        if view_rgb.shape[1] > max_width:
            scale = max_width / view_rgb.shape[1]
            view_rgb = cv2.resize(view_rgb, (max_width, int(view_rgb.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        view_bgr = cv2.cvtColor(view_rgb, cv2.COLOR_RGB2BGR)
        cv2.imshow(self.config.debug_window_name, view_bgr)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            cv2.destroyWindow(self.config.debug_window_name)
            self.show_debug_window = False
