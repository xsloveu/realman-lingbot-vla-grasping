# Third-Party Notices

## LingBot-VLA

Source: <https://github.com/Robbyant/lingbot-vla>

The checkout contains the upstream Apache-2.0 license at `code/lingbot-vla/LICENSE`. The repository root `LICENSE` is a copy of that license. The local source patch and RealMan experiment configurations are distributed with the same upstream code and should retain its notices.

## LeRobot

Source: <https://github.com/huggingface/lerobot>

LeRobot is vendored under `code/lerobot/`. Its own license and notices remain in that directory. Reuse of model weights, datasets, and third-party vision backbones is governed by their respective upstream terms.

## Vision Backbones

The LingBot-VLA source references Qwen2.5-VL, MoGe, and LingBot-Depth. Their model cards and licenses must be reviewed separately before redistributing weights.

## RealMan RM_API2

Source: <https://github.com/RealManRobot/RM_API2>

The client depends on the vendor RealMan robot API and its binary runtime libraries. Those files are not redistributed in this repository. The captured compatibility patch is kept for provenance; users should obtain the API from RealMan and follow its terms.

## Changingtek Servo Stepper SDK

The optional Changingtek Modbus reader expects a user-supplied vendor module through `CHANGINGTEK_SDK`. The vendor SDK file is not redistributed.

