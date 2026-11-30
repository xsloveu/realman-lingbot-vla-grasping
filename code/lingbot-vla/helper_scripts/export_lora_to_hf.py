import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

import torch
from peft import LoraConfig
from peft.tuners.lora import LoraModel

from lingbotvla.models import build_foundation_model, build_processor, save_model_weights
from lingbotvla.utils.arguments import DataArguments, ModelArguments, TrainingArguments, parse_args, save_args

INCOMPATIBLE_PI0_CONFIG_KEYS = {
    "resize_imgs_with_padding",
    "adapt_to_pi_aloha",
    "use_delta_joint_actions_aloha",
    "proj_width",
    "num_steps",
    "use_cache",
    "attention_implementation",
    "freeze_vision_encoder",
    "train_expert_only",
    "train_state_proj",
}

@dataclass
class TrainConfigArgs:
    model: ModelArguments = field(default_factory=ModelArguments)
    data: DataArguments = field(default_factory=DataArguments)
    train: TrainingArguments = field(default_factory=TrainingArguments)


def sanitize_pi0_config(save_path: str) -> None:
    config_path = Path(save_path) / "config.json"
    if not config_path.exists():
        return
    config = json.loads(config_path.read_text())
    removed = sorted(k for k in INCOMPATIBLE_PI0_CONFIG_KEYS if k in config)
    for k in removed:
        config.pop(k, None)
    if removed:
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
        print(f"removed incompatible config keys: {removed}")


def resolve_lora_scope(root_model, scope: str):
    target_module = root_model
    for part in scope.split("."):
        if not hasattr(target_module, part):
            matches = [(name, module) for name, module in root_model.named_modules() if name.endswith(scope)]
            if len(matches) == 1:
                return matches[0][1], None, None, matches[0][0]
            available = [name for name, _ in root_model.named_modules() if name.endswith(scope)][:10]
            raise AttributeError(f"LoRA scope '{scope}' not found. Candidate suffix matches: {available}")
        parent = target_module
        target_module = getattr(target_module, part)
    parts = scope.split(".")
    parent = root_model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return target_module, parent, parts[-1], scope


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--lora-checkpoint", required=True)
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--overwrite", action="store_true")
    export_args = parser.parse_args()

    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")

    old_argv = sys.argv[:]
    sys.argv = [sys.argv[0], export_args.config]
    cfg = parse_args(TrainConfigArgs)
    sys.argv = old_argv

    if not cfg.train.enable_lora:
        raise RuntimeError("training config has enable_lora=false")

    save_dir = Path(export_args.save_dir)
    if save_dir.exists():
        if export_args.overwrite:
            shutil.rmtree(save_dir)
        else:
            raise FileExistsError(f"save dir exists: {save_dir}")
    save_dir.mkdir(parents=True, exist_ok=True)

    print("loading base model:", cfg.model.model_path)
    config_kwargs = {**vars(cfg.model), **vars(cfg.train)}
    model = build_foundation_model(
        config_path=cfg.model.config_path,
        weights_path=cfg.model.model_path,
        torch_dtype="float32" if cfg.train.enable_mixed_precision else "bfloat16",
        init_device=cfg.train.init_device,
        freeze_vision_encoder=cfg.train.freeze_vision_encoder,
        tokenizer_max_length=cfg.train.tokenizer_max_length,
        vocab_size=cfg.model.vocab_size,
        use_lm_head=cfg.model.use_lm_head,
        force_use_huggingface=cfg.model.force_use_huggingface,
        config_kwargs=config_kwargs,
    )

    lora_wrappers = []
    scopes = [s.strip() for s in cfg.train.lora_scope.split(",") if s.strip()]
    for scope in scopes:
        target, parent, attr_name, resolved = resolve_lora_scope(model, scope)
        print(f"inject LoRA into {resolved}")
        lora_config = LoraConfig(
            r=cfg.train.lora_rank,
            lora_alpha=cfg.train.lora_alpha,
            init_lora_weights=True,
            target_modules=cfg.train.lora_target_modules.split(","),
        )
        wrapper = LoraModel(target, lora_config, adapter_name="default")
        lora_wrappers.append((wrapper, parent, attr_name, resolved))
        if parent is not None and attr_name is not None:
            setattr(parent, attr_name, wrapper.model)

    print("loading LoRA trainable checkpoint:", export_args.lora_checkpoint)
    ckpt = torch.load(export_args.lora_checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model_trainable"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded trainable state: missing={len(missing)}, unexpected={len(unexpected)}")
    if unexpected:
        print("unexpected keys sample:", unexpected[:20])

    for wrapper, parent, attr_name, resolved in lora_wrappers:
        print(f"merge and unload LoRA: {resolved}")
        merged = wrapper.merge_and_unload(progressbar=True, safe_merge=False)
        if parent is not None and attr_name is not None:
            setattr(parent, attr_name, merged)

    # Keep only ordinary model weights after merge.
    state_dict = model.state_dict()
    bad = [k for k in state_dict if "lora_" in k or ".base_layer." in k]
    if bad:
        raise RuntimeError(f"LoRA keys remain after merge, sample: {bad[:20]}")

    print("building processor/assets")
    processor = build_processor(cfg.model.tokenizer_path)
    assets = [model.config, processor]

    print("saving HF weights to:", save_dir)
    save_model_weights(str(save_dir), state_dict, model_assets=assets)
    save_args(cfg, str(save_dir))
    shutil.copy2(export_args.config, save_dir / "source_train_config.yaml")
    sanitize_pi0_config(str(save_dir))
    print("export complete:", save_dir)


if __name__ == "__main__":
    main()
