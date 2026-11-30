from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .yolo_attention_preprocess import YoloAttentionConfig, YoloAttentionPreprocessor


def main() -> None:
    parser = argparse.ArgumentParser(description="Test V2 YOLO-Attention preprocessing on one image.")
    parser.add_argument("--image", required=True, type=str)
    parser.add_argument("--v2_config", default="v2_yolo_attention/config_v2.yaml", type=str)
    parser.add_argument("--output", default="v2_yolo_attention/outputs_debug/manual_v2_attention.jpg", type=str)
    args = parser.parse_args()

    image = np.asarray(Image.open(args.image).convert("RGB"))
    pre = YoloAttentionPreprocessor(YoloAttentionConfig.from_yaml(args.v2_config))
    out = pre(image, image_key="manual")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(args.output, quality=94)
    print("saved:", args.output)


if __name__ == "__main__":
    main()
