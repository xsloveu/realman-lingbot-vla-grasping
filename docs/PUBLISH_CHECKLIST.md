# Publish Checklist

- [x] Remove credentials, server addresses, and personal home-directory paths.
- [x] Exclude videos, raw demonstrations, weight tensors, archives, and rating books.
- [x] Keep upstream licenses and attribution.
- [x] Keep only lightweight completed experiment outputs.
- [x] Record model checksums for captured model tensors.
- [x] Avoid placeholder metrics and unverified kappa values.
- [x] Keep D-class private mapping outside the repository.
- [x] Sanitize the robot client's WSL paths and GPU service endpoint.
- [x] Include RealMan client source and small calibration records.
- [x] Exclude vendor binaries, client datasets, captures, and YOLO weight tensors.
- [x] Confirm public repository visibility and use the upstream-compatible Apache-2.0 author/license policy.
- [x] Exclude model weights from the public repository; distribute only metadata and checksums.
- [x] Exclude datasets and robot videos from the public repository; distribute only manifests and aggregated outcomes.

The repository intentionally excludes the surrounding paper workspace, original `logs/` folders, and model/data backups.

