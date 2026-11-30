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
- [ ] Confirm the repository visibility and choose a public author/license policy.
- [ ] Decide whether model weights will be distributed through Git LFS, Hugging Face, ModelScope, or a private institutional store.
- [ ] Confirm that the dataset and robot videos may be redistributed before any future upload.

The upload directory is already Git-ready. Do not drag in the surrounding paper workspace, the original `logs/` folders, or the model/data backups.

