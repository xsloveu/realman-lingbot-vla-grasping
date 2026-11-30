# Models

No model weight tensor is committed. This directory holds only configuration and provenance metadata for the two V2 LoRA checkpoints captured from the server.

## Base Models

Download these from their upstream publishers:

- LingBot-VLA-4B: <https://huggingface.co/robbyant/lingbot-vla-4b>
- Qwen2.5-VL-3B-Instruct: <https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct>

## Captured V2 Checkpoints

- `metadata/realman_7d_red_0908_v2_lora_60000/`
- `metadata/realman_7d_red_0914_v2_attention_stride2_lora_60000/`

Their configuration, source training YAML, safetensors index, and checksum list are kept here. The actual `*.safetensors` files are listed in `artifacts/manifests/model_sha256.csv` and should be stored in a private backup or a private model-release location.

The deployed client YOLO file was captured as
`code/client_vla/vision_v2/weights/best.pt`. Its SHA-256 matches the
`best_0915_plus_gripper_red.pt` capture in the manifest. The weight file itself is
not committed.

