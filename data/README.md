# Data

This directory contains metadata only. It does not contain demonstrations, camera frames, videos, or generated tensors.

## Layout

- `manifests/v0_*.json`: V0 merged and stride-2 dataset metadata.
- `manifests/v2/**`: V2 dataset info and preprocessing manifests.
- `manifests/DATASET_PACKAGE_README.txt`: description of the separate offline revision package.

The full V0 package contains LeRobot episode files and camera streams and must be stored separately. Before publishing or transferring any dataset, check authorization, participant privacy, and the laboratory's data-sharing policy.

