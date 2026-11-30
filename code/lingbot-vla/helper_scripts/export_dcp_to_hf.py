#!/usr/bin/env python
import argparse
import shutil
from pathlib import Path

from lingbotvla.checkpoint import ckpt_to_state_dict
from lingbotvla.models import save_model_weights


def main():
    parser = argparse.ArgumentParser(description="Export a LingBot-VLA DCP checkpoint to hf_ckpt for policy server inference.")
    parser.add_argument("--checkpoint", required=True, help="Path like output/.../checkpoints/global_step_10000")
    parser.add_argument("--output-dir", default=None, help="Training output_dir. Defaults to checkpoint/../..")
    parser.add_argument("--hf-output", default=None, help="Output hf_ckpt directory. Defaults to checkpoint/hf_ckpt")
    parser.add_argument("--ckpt-manager", default="dcp", choices=["dcp", "bytecheckpoint", "native"])
    parser.add_argument("--save-dtype", default="bfloat16", help="bfloat16, float32, or none")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else checkpoint.parent.parent.resolve()
    hf_output = Path(args.hf_output).resolve() if args.hf_output else checkpoint / "hf_ckpt"
    save_dtype = None if args.save_dtype.lower() == "none" else args.save_dtype

    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if not output_dir.exists():
        raise FileNotFoundError(f"Training output_dir not found: {output_dir}")

    print(f"Reading checkpoint: {checkpoint}")
    print(f"Training output_dir: {output_dir}")
    print(f"Writing hf checkpoint: {hf_output}")

    state_dict = ckpt_to_state_dict(
        save_checkpoint_path=str(checkpoint),
        output_dir=str(output_dir),
        ckpt_manager=args.ckpt_manager,
    )
    save_model_weights(str(hf_output), state_dict, save_dtype=save_dtype)

    assets_dir = output_dir / "model_assets"
    if assets_dir.exists():
        shutil.copytree(assets_dir, hf_output, dirs_exist_ok=True)

    cli_config = output_dir / "lingbotvla_cli.yaml"
    if cli_config.exists():
        shutil.copy2(cli_config, hf_output / "lingbotvla_cli.yaml")
    else:
        raise FileNotFoundError(f"Missing training CLI config: {cli_config}")

    print(f"Done: {hf_output}")


if __name__ == "__main__":
    main()
