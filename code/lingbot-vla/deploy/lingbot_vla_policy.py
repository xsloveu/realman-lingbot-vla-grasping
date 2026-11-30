"""Utils for evaluating the OpenVLA policy."""

import json
import argparse
import os
import time
import random
from collections import deque
import torchvision
import yaml
from types import SimpleNamespace

from glob import glob
from tqdm import tqdm
from safetensors import safe_open
from pathlib import Path

import transformers
from transformers import (
    AutoConfig,
)
from typing import Union
import numpy as np

import torch
from PIL import Image
import torch.nn.functional as F
from torch import Tensor, nn
from packaging.version import Version

from lerobot.configs.policies import PreTrainedConfig
from .websocket_policy_server import WebsocketPolicyServer
from lingbotvla.models.vla.pi0.modeling_lingbot_vla import LingbotVlaPolicy
from lingbotvla.data.vla_data.utils import FeatureTransform
from lingbotvla.models import build_processor

def set_seed_everywhere(seed: int):
    """Sets the random seed for Python, NumPy, and PyTorch functions."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
set_seed_everywhere(42)

class PolicyPreprocessMixin:

    @torch.no_grad
    def select_action(
        self, observation: dict[str, Tensor], use_bf16: bool = False, noise: Tensor | None = None, num_denoising_step : int = 10
    ):
        self.eval()
        device = 'cuda'
        if use_bf16:
            dtype = torch.bfloat16
        else:
            dtype = torch.float32
        s1 = time.time()
        
        if len(observation['images'].shape) == 4:
            observation['images'] = observation['images'].unsqueeze(0)
            observation['img_masks'] = observation['img_masks'].unsqueeze(0)

        actions = self.model.sample_actions(
            observation['images'].to(dtype=dtype, device=device), 
            observation['img_masks'].to(device=device), 
            observation['lang_tokens'].unsqueeze(0).to(device=device), 
            observation['lang_masks'].unsqueeze(0).to(device=device), 
            observation['state'].unsqueeze(0).to(dtype=dtype, device=device), 
            num_steps = num_denoising_step
        )
        print('sample action time: ', time.time()-s1)
        
        observation['actions'] = actions.squeeze(0).to(dtype=torch.float32, device='cpu')
        if use_bf16:
            observation['state'] = observation['state'].to(dtype=torch.float32)
        data = self.feature_transform.unapply(observation)
        return data

class LingBotVlaInferencePolicy(PolicyPreprocessMixin, LingbotVlaPolicy):
    pass # Only combine necessary functions

def merge_qwen_config(policy_config, qwen_config):
    if hasattr(qwen_config, 'to_dict'):
        config_dict = qwen_config.to_dict()
    else:
        config_dict = qwen_config

    text_keys = {
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "rms_norm_eps",
        "rope_theta",
        "vocab_size",
        "max_position_embeddings",
        "hidden_act",
        "tie_word_embeddings",
        "tokenizer_path",
    }

    for key in text_keys:
        if key in config_dict:
            setattr(policy_config, key, config_dict[key])
            print(f"✅ Merged LLM: {key} = {config_dict[key]}")

    if "vision_config" in config_dict:
        policy_config.vision_config = qwen_config.vision_config
    else:
        print("⚠️ Warning: 'vision_config' not found in qwen_config!")

    return policy_config


class LingbotVLAServer:
    '''
    policy wrapper to support action ensemble or chunk execution
    '''
    def __init__(
        self,
        path_to_pi_model="",
        adaptive_ensemble_alpha=0.1,
        action_ensemble_horizon=8,
        use_length=1, # to control the execution length of the action chunk, -1 denotes using action ensemble
        use_bf16=True,
        use_fp32=False,
        robot_norm_path: str = None,
        num_denoising_step=10,
        use_compile=False,
        debug_vision_dir: str | None = None,
        debug_save_every: int = 0,
        debug_qwen_vision: bool = False,
        debug_qwen_prompt: str = "Describe the robot scene. Identify visible blocks by color, the gripper, and the most relevant target for the instruction.",
    ) -> None:
        assert not (use_bf16 and use_fp32), 'Bfloat16 or Float32!!!'
        self.debug_vision_dir = Path(debug_vision_dir) if debug_vision_dir else None
        self.debug_save_every = int(debug_save_every or 0)
        self.debug_qwen_vision = bool(debug_qwen_vision)
        self.debug_qwen_prompt = debug_qwen_prompt
        self.debug_qwen_model = None
        self.debug_qwen_processor = None
        if self.debug_vision_dir is not None:
            self.debug_vision_dir.mkdir(parents=True, exist_ok=True)
        self.adaptive_ensemble_alpha = adaptive_ensemble_alpha
        self.action_ensemble_horizon = action_ensemble_horizon
        self.use_length = use_length
        self.use_compile = use_compile
        self.num_denoising_step = num_denoising_step

        self.robot_norm_path = robot_norm_path
        
        self.vla = self.load_vla(path_to_pi_model)
        self.vla = self.vla.eval()
        if use_bf16:
            self.vla = self.vla.to(torch.bfloat16)
        elif use_fp32:
            self.vla.model.float()
        self.global_step = 0
        self.last_action_chunk = None
        self.use_bf16 = use_bf16

    def load_vla(self, path_to_pi_model) -> LingbotVlaPolicy:
        # load model
    
        print(f"loading model from: {path_to_pi_model}")
        config = PreTrainedConfig.from_pretrained(path_to_pi_model)
        
        # load training config
        training_config_path = Path(path_to_pi_model)/'lingbotvla_cli.yaml'
        with open(training_config_path, 'r') as f:
            training_config = yaml.safe_load(f)
        f.close()

        # update model config according to training config
        config_kwargs = {**training_config['model'], **training_config['train']}
        missing_config_kwargs = {k: v for k, v in config_kwargs.items() if not hasattr(config, k)}
        config.__dict__.update(missing_config_kwargs)

        # Set attention_implementation to 'eager' to speed up evaluation.
        config.attention_implementation = 'eager'
        
        # set base model according to training config
        base_model_path = os.environ.get('QWEN25_PATH', 'Qwen/Qwen2.5-VL-3B-Instruct')
        config.tokenizer_path = base_model_path
        
        qwen_config = AutoConfig.from_pretrained(base_model_path)
        config = merge_qwen_config(config, qwen_config)
        config.__dict__.update(missing_config_kwargs)
        model_config = training_config.get("model", {})
        train_config = training_config.get("train", {})
        infer_defaults = {
            "resize_imgs_with_padding": train_config.get("resize_imgs_with_padding", [224, 224]),
            "adapt_to_pi_aloha": train_config.get("adapt_to_pi_aloha", False),
            "use_delta_joint_actions_aloha": train_config.get("use_delta_joint_actions_aloha", False),
            "num_steps": train_config.get("num_steps", 10),
            "train_state_proj": train_config.get("train_state_proj", True),
            "freeze_vision_encoder": train_config.get("freeze_vision_encoder", True),
            "train_expert_only": train_config.get("train_expert_only", False),
            "adanorm_time": model_config.get("adanorm_time", True),
            "split_gate_liner": model_config.get("split_gate_liner", False),
            "nosplit_gate_liner": model_config.get("nosplit_gate_liner", False),
            "separate_time_proj": model_config.get("separate_time_proj", False),
            "final_norm_adanorm": model_config.get("final_norm_adanorm", False),
            "norm_qkv": train_config.get("norm_qkv", False),
        }
        for key, value in infer_defaults.items():
            if not hasattr(config, key):
                setattr(config, key, value)

        # load processors
        if 'vocab_size' in training_config['model'] and training_config['model']['vocab_size'] != 0:
            config.vocab_size = training_config['model']['vocab_size']
        config.use_cache = True
        self.processor = build_processor(base_model_path)
        self.language_tokenizer = self.processor.tokenizer
        data_config = SimpleNamespace(**training_config['data'])
        data_config.max_state_dim = config.max_state_dim
        data_config.max_action_dim = config.max_action_dim
        data_config.resize_imgs_with_padding = config.resize_imgs_with_padding
        data_config.tokenizer_max_length = config.tokenizer_max_length
        
        print('Initializing model ... ')
        policy = LingBotVlaInferencePolicy(config, tokenizer_path=base_model_path)

        all_safetensors = glob(os.path.join(path_to_pi_model, "*.safetensors"))
        merged_weights = {}

        for file_path in tqdm(all_safetensors):
            with safe_open(file_path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    merged_weights[key] = f.get_tensor(key)
        print('DEBUG before load_state_dict', flush=True)
        policy.load_state_dict(merged_weights, strict=True, assign=True)
        print('DEBUG after load_state_dict before cuda', flush=True)
        policy.cuda()
        print('DEBUG after policy.cuda', flush=True)
        
        print(f'DEBUG use_compile={self.use_compile}; torch.compile disabled for websocket inference', flush=True)
        if False and self.use_compile:
            policy.model.qwenvl_with_expert = torch.compile(policy.model.qwenvl_with_expert)

        print('DEBUG before robot_norm_path check', flush=True)
        if self.robot_norm_path is None:
            self.robot_norm_path = data_config.norm_stats_file
        print(f'DEBUG robot_norm_path={self.robot_norm_path}', flush=True)

        print('DEBUG before policy.feature_transform None', flush=True)
        policy.feature_transform = None
        print('DEBUG after policy.feature_transform None', flush=True)
        self.data_config = data_config
        print('DEBUG after self.data_config', flush=True)
        self.config = config
        print('DEBUG after self.config', flush=True)

        print('Model initialized ... ', flush=True)

        return policy

    def reset(self, robo_name) -> None:

        self.global_step = 0
        self.last_action_chunk = None

        image_processor = self.processor.image_processor
        robot_config = f'configs/robot_configs/{robo_name}.yaml'

        feature_transform = FeatureTransform(robot_config, self.data_config, \
                    self.language_tokenizer, image_processor, \
                    chunk_size=self.config.chunk_size,
                    norm_stats_path=self.robot_norm_path)
        # Load data processors
        self.vla.feature_transform = feature_transform

    def resize_image(self, observation):
        image_features  = self.vla.feature_transform.org_features['images']
        for image_feature in image_features:
            assert image_feature in observation
            assert len(observation[image_feature].shape)==3 and observation[image_feature].shape[-1] == 3
            image = observation[image_feature]
            img_pil = Image.fromarray(image)
            image_size = getattr(self.data_config, 'img_size', 224)
            img_pil = img_pil.resize((image_size, image_size), Image.BILINEAR)

            # img_resized shape: C*H*W
            img_resized = np.transpose(np.array(img_pil), (2,0,1))  # (3,224,224)
            observation[image_feature] = img_resized / 255.

    def _get_debug_qwen(self):
        if self.debug_qwen_model is not None:
            return self.debug_qwen_model, self.debug_qwen_processor
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        base_model_path = os.environ.get('QWEN25_PATH', 'Qwen/Qwen2.5-VL-3B-Instruct')
        print(f"Loading debug Qwen2.5-VL model from: {base_model_path}")
        self.debug_qwen_processor = AutoProcessor.from_pretrained(base_model_path, local_files_only=True)
        self.debug_qwen_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_model_path,
            torch_dtype=torch.bfloat16,
            device_map='cuda',
            local_files_only=True,
        ).eval()
        return self.debug_qwen_model, self.debug_qwen_processor

    @torch.no_grad()
    def _describe_image_with_qwen(self, image: np.ndarray, task: str | None = None) -> str:
        model, processor = self._get_debug_qwen()
        img = Image.fromarray(image.astype(np.uint8)).convert('RGB')
        prompt = self.debug_qwen_prompt
        if task:
            prompt = f"Task: {task}\n{prompt}"
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], return_tensors='pt')
        inputs = {k: v.to(model.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        generated_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        input_len = inputs['input_ids'].shape[1]
        generated_trimmed = generated_ids[:, input_len:]
        return processor.batch_decode(generated_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    def _maybe_save_debug_vision(self, observation: dict, action_chunk: dict) -> None:
        if self.debug_vision_dir is None or self.debug_save_every <= 0:
            return
        if self.global_step % self.debug_save_every != 0:
            return
        image_keys = []
        if self.vla.feature_transform is not None:
            image_keys = list(self.vla.feature_transform.org_features.get('images', []))
        if not image_keys:
            image_keys = [k for k, v in observation.items() if k.startswith('observation.images.') and isinstance(v, np.ndarray)]
        debug_info = {
            'global_step': int(self.global_step),
            'task': observation.get('task') or observation.get('instruction') or observation.get('language_instruction'),
            'image_keys': image_keys,
            'action_keys': list(action_chunk.keys()),
        }
        for key, value in action_chunk.items():
            if isinstance(value, np.ndarray):
                debug_info[f'{key}_shape'] = list(value.shape)
                if value.size:
                    debug_info[f'{key}_first'] = value[0].tolist()
        for image_key in image_keys:
            image = observation.get(image_key)
            if isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[-1] == 3:
                safe_key = image_key.replace('.', '_').replace('/', '_')
                image_path = self.debug_vision_dir / f'server_recv_{self.global_step:05d}_{safe_key}.jpg'
                Image.fromarray(image.astype(np.uint8)).save(image_path, quality=92)
                debug_info[f'{image_key}_saved'] = str(image_path)
                if self.debug_qwen_vision:
                    try:
                        debug_info[f'{image_key}_qwen_text'] = self._describe_image_with_qwen(image, debug_info.get('task'))
                    except Exception as exc:
                        debug_info[f'{image_key}_qwen_error'] = repr(exc)
                break
        json_path = self.debug_vision_dir / f'server_recv_{self.global_step:05d}.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(debug_info, f, ensure_ascii=False, indent=2)
        action_chunk['server_debug'] = debug_info

    def infer(self, observation):
        """Generates an action with the VLA policy."""

        # (If trained with image augmentations) Center crop image and then resize back up to original size.
        # IMPORTANT: Let's say crop scale == 0.9. To get the new height and width (post-crop), multiply
        #            the original height and width by sqrt(0.9) -- not 0.9!
        if 'reset' in observation and observation['reset']:
            self.reset(robo_name=observation['robo_name'])
            return dict(action = None)
        self.resize_image(observation)
        for k, v in observation.items():
            if isinstance(v, np.ndarray):
                observation[k] = torch.from_numpy(v)
        
        for action_feature in self.vla.feature_transform.org_features['actions']:
            if action_feature not in observation:
                observation[action_feature] =  torch.zeros(self.vla.feature_transform.chunk_size, observation[self.vla.feature_transform.org_features['states'][0]].shape[0])

        observation[self.vla.feature_transform.org_features['actions'][0]+'_is_pad'] = torch.zeros(observation[self.vla.feature_transform.org_features['actions'][0]].shape[0])
        
        observation = self.vla.feature_transform.apply(observation)
        if self.use_bf16:
            observation['state'] = observation['state'].to(torch.bfloat16)
        output = self.vla.select_action(observation, self.use_bf16, num_denoising_step=self.num_denoising_step)
    
        action_chunk = {}
        for output_key in output.keys():
            if output_key in self.vla.feature_transform.org_features['actions']:
                assert self.use_length <= output[output_key].shape[0]
                action_length = self.use_length if self.use_length > 0 else output[output_key].shape[0]
                action_chunk[output_key] = output[output_key][ :action_length,:].float().cpu().numpy()
        self._maybe_save_debug_vision(observation, action_chunk)
        self.global_step+=1
        return action_chunk

def main():
    parser = argparse.ArgumentParser(description="Start WebSocket policy server")

    parser.add_argument(
        "--model_path",
        type=str,
    )

    parser.add_argument(
        "--use_length",
        type=int,
        default=25,
        help="Usage length of the action chunk"
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8006,
        help="WebSocket server port"
    )
    parser.add_argument('--norm_path',   type=str, default=None, help='norm file path of training data')
    parser.add_argument("--num_denoising_step", type=int, default=10, help="num of denoising step")
    parser.add_argument("--use_compile", action='store_true', help="use torch compile or not")
    parser.add_argument('--debug_vision_dir', type=str, default=None, help='Save server received image and debug json to this directory')
    parser.add_argument('--debug_save_every', type=int, default=0, help='Save one debug record every N inference requests; 0 disables')
    parser.add_argument('--debug_qwen_vision', action='store_true', help='Also run Qwen2.5-VL captioning on the received image for debugging')
    parser.add_argument('--debug_qwen_prompt', type=str, default='Describe the robot scene. Identify visible blocks by color, the gripper, and the most relevant target for the instruction.')

    args = parser.parse_args()

    model = LingbotVLAServer(
        args.model_path,
        use_length=args.use_length,
        robot_norm_path=args.norm_path,
        num_denoising_step=args.num_denoising_step,
        use_compile=args.use_compile,
        debug_vision_dir=args.debug_vision_dir,
        debug_save_every=args.debug_save_every,
        debug_qwen_vision=args.debug_qwen_vision,
        debug_qwen_prompt=args.debug_qwen_prompt,
    )
    model_server = WebsocketPolicyServer(model, port=args.port)
    model_server.serve_forever()



if __name__ == "__main__":
    main()