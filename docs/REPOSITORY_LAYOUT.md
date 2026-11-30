# Repository Layout

```text
.
├── code/
│   ├── lingbot-vla/          # training, LoRA export, deployment
│   ├── lerobot/              # robot-side examples and LeRobot source
│   ├── client_vla/           # RealMan client, V2 execution and calibration
│   └── vision_v2/            # server-side YOLO-Attention dataset tools
├── experiments/
│   ├── b_v2_shift/           # V2 diagnostic outputs
│   ├── c_v0_seed_variance/   # two-seed V0 outputs and compact logs
│   ├── d_blind_review/       # blind-review and kappa tools
│   ├── v0_retrain/           # V0 training helpers
│   └── configs/              # V2 server-side launch history
├── data/manifests/           # metadata only
├── models/metadata/          # model configuration only
├── artifacts/manifests/      # checksums and private-asset inventory
└── artifacts/patches/        # source changes against upstream LingBot-VLA
```

The repository is below 25 MB in the packaged state. Future datasets and checkpoints should be stored with Git LFS or an external artifact service, not added as ordinary Git objects.

