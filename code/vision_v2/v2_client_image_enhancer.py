from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import yaml

from yolo_attention_preprocess import YoloAttentionConfig, YoloAttentionPreprocessor


class V2ClientImageEnhancer:
    """Client-side YOLO-Attention enhancer before sending images to VLA server."""

    def __init__(self, config_path: str | Path, image_keys: Iterable[str] = ("observation.images.front",)):
        config_path = Path(config_path).resolve()
        data = yaml.safe_load(config_path.read_text()) or {}
        base = config_path.parent
        for key in ("yolo_weight", "debug_dir"):
            if key in data and not Path(str(data[key])).is_absolute():
                data[key] = str((base / str(data[key])).resolve())
        data["protect_classes"] = tuple(data.get("protect_classes") or ())
        self.preprocessor = YoloAttentionPreprocessor(YoloAttentionConfig(**data))
        self.image_keys = tuple(image_keys)

    def enhance_observation(self, observation: Dict) -> Dict:
        for key in self.image_keys:
            if key in observation and isinstance(observation[key], np.ndarray):
                observation[key] = self.preprocessor(observation[key], image_key=key)
        return observation
