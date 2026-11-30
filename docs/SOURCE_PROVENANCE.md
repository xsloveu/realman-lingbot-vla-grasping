# Source Provenance

Capture date: 2026-11-30.

## LingBot-VLA

- Upstream remote: <https://github.com/Robbyant/lingbot-vla.git>
- Captured revision: `4eb34b7693a0565c67433f8fac9c59a2e67eb60b`
- Local source state: modified working tree plus untracked configuration and helper files.
- Captured diff: `artifacts/patches/lingbot-vla-local-changes.patch`
- Local modified files: 13 tracked files, 670 insertions and 39 deletions at capture time.

The checked-in `code/lingbot-vla/` directory includes the populated source tree, small normalization-statistics files, and the local changes. Cache files, historical backups, logs, assets, and checkpoints were removed.

## LeRobot

The captured LeRobot tree was not a Git checkout and therefore has no trustworthy upstream commit hash. It is included as a vendored source snapshot. The RealMan-specific examples are in `code/lerobot/lerobot_example/`.

## Servers

- The robot-client WSL environment was reachable. Its Linux filesystem contained only the base Miniconda installation and no project source in the searched user/root paths. No client source was imported from that machine.
- The V2 server supplied the V2 training/export configurations and checkpoint metadata.
- The random-seed server supplied the current LingBot-VLA source snapshot, V0 retraining material, and C-class outputs.
- The YOLO-Attention package was recovered from the existing local offline revision package.

Server addresses, usernames, passwords, and access keys are not recorded in this repository.

