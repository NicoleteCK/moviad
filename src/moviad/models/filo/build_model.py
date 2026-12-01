import json
import logging
import os
import pathlib
import re
import numpy as np
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch

from moviad.backbones.clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from .adapted_clip import CLIP, CustomTextCLIP, convert_weights_to_lp, convert_to_custom_text_state_dict,\
    resize_pos_embed, get_cast_dtype
from moviad.backbones.clip.model_load import load, _download
from moviad.backbones.clip.model_load import tokenize as tkn


_MODEL_CONFIG_PATHS = [
    Path(__file__).resolve().parents[2] / "backbones" / "clip" / "model_configs"
]
_MODEL_CONFIGS = {}  # directory (model_name: config) of model architecture configs


def _natural_key(string_):
    return [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', string_.lower())]


def _rescan_model_configs():
    global _MODEL_CONFIGS

    config_ext = ('.json',)
    config_files = []
    for config_path in _MODEL_CONFIG_PATHS:
        if config_path.is_file() and config_path.suffix in config_ext:
            config_files.append(config_path)
        elif config_path.is_dir():
            for ext in config_ext:
                config_files.extend(config_path.glob(f'*{ext}'))

    for cf in config_files:
        with open(cf, 'r') as f:
            model_cfg = json.load(f)
            if all(a in model_cfg for a in ('embed_dim', 'vision_cfg', 'text_cfg')):
                _MODEL_CONFIGS[cf.stem] = model_cfg

    _MODEL_CONFIGS = {k: v for k, v in sorted(_MODEL_CONFIGS.items(), key=lambda x: _natural_key(x[0]))}


_rescan_model_configs()  # initial populate of model config registry


def list_models():
    """ enumerate available model architectures based on config files """
    return list(_MODEL_CONFIGS.keys())


def add_model_config(path):
    """ add model config path or file and update registry """
    if not isinstance(path, Path):
        path = Path(path)
    _MODEL_CONFIG_PATHS.append(path)
    _rescan_model_configs()


def get_model_config(model_name):
    if model_name in _MODEL_CONFIGS:
        return deepcopy(_MODEL_CONFIGS[model_name])
    else:
        return None


def get_tokenizer(model_name):
    return tkn


def load_state_dict(checkpoint_path: str, map_location='cpu'):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    if next(iter(state_dict.items()))[0].startswith('module'):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    return state_dict


def load_checkpoint(model, checkpoint_path, strict=True):
    state_dict = load_state_dict(checkpoint_path)
    # detect old format and make compatible with new format
    if 'positional_embedding' in state_dict and not hasattr(model, 'positional_embedding'):
        state_dict = convert_to_custom_text_state_dict(state_dict)
    resize_pos_embed(state_dict, model)
    incompatible_keys = model.load_state_dict(state_dict, strict=strict)
    return incompatible_keys


def create_model(
        model_name: str,
        img_size: int,
        precision: str = 'fp32',
        device: Union[str, torch.device] = 'cpu',
        jit: bool = False,
        force_quick_gelu: bool = False,
        force_custom_text: bool = False,
        force_patch_dropout: Optional[float] = None,
        force_image_size: Optional[Union[int, Tuple[int, int]]] = None,
        pretrained_image: bool = False,
        pretrained_hf: bool = True,
        cache_dir: Optional[str] = None,
        output_dict: Optional[bool] = None,
        require_pretrained: bool = False,
):
    model_name = model_name.replace('/', '-')  # for callers using old naming with / in ViT names
    checkpoint_path = None
    pretrained_cfg = {}
    model_cfg = None

    if isinstance(device, str):
        device = torch.device(device)

    logging.info(f'Loading pretrained {model_name} from OpenAI.')
    model_cfg = model_cfg or get_model_config(model_name)
    if model_cfg['vision_cfg']['image_size'] != img_size:
        model_cfg['vision_cfg']['image_size'] = img_size
        cast_dtype = get_cast_dtype(precision)

        model_pre, _ = load(
            model_name,
            device=device,
            jit=jit,
            download_root=cache_dir,
        )
        state_dict = model_pre.state_dict()

        # to always output dict even if it is clip
        if output_dict and hasattr(model_pre, "output_dict"):
            model_pre.output_dict = True

        model = CLIP(**model_cfg, cast_dtype=cast_dtype)
        ### for resnet
        if not hasattr(model.visual, 'grid_size'):
            model.visual.grid_size = int(np.sqrt(model.visual.attnpool.positional_embedding.shape[0] - 1))
        resize_pos_embed(state_dict, model)
        incompatible_keys = model.load_state_dict(state_dict, strict=True)
        model.to(device=device)
        if precision in ("fp16", "bf16"):
            convert_weights_to_lp(model, dtype=torch.bfloat16 if precision == 'bf16' else torch.float16)

        # set image / mean metadata from pretrained_cfg if available, or use default
        model.visual.image_mean = pretrained_cfg.get('mean', None) or OPENAI_DATASET_MEAN
        model.visual.image_std = pretrained_cfg.get('std', None) or OPENAI_DATASET_STD

        # to always output dict even if it is clip
        if output_dict and hasattr(model, "output_dict"):
            model.output_dict = True

        if jit:
            model = torch.jit.script(model)
    else:
        model, _ = load(
            model_name,
            device=device,
            jit=jit,
            download_root=cache_dir,
        )

        # to always output dict even if it is clip
        if output_dict and hasattr(model, "output_dict"):
            model.output_dict = True

    return model


def check_elements_in_array(arr1, arr2):
    for elem in arr1:
        if elem in arr2:
            return True
    return False


def download_groundingdino_weights_to_cache(path_or_dataset: str = "original") -> str:
    if os.path.exists(path_or_dataset) and os.path.isfile(path_or_dataset):
        print(f"Using provided path: {path_or_dataset}")
        return os.path.abspath(path_or_dataset)

    cache_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
    os.makedirs(cache_dir, exist_ok=True)

    WEIGHTS_URLS = {
        "mvtec":    "https://huggingface.co/FantasticGNU/FiLo/resolve/main/grounding_train_on_mvtec.pth",
        "visa":     "https://huggingface.co/FantasticGNU/FiLo/resolve/main/grounding_train_on_visa.pth",
        "original": "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth",
    }

    dataset_key = path_or_dataset.lower().strip()
    if dataset_key not in ["mvtec", "visa"]:
        dataset_key = "original"

    url = WEIGHTS_URLS[dataset_key]
    cached_path = os.path.join(cache_dir, os.path.basename(url))

    if not os.path.exists(cached_path):
        try:
            torch.hub.download_url_to_file(url, cached_path, progress=True)
        except Exception as e:
            raise RuntimeError(
                f"Cannot download weights for '{dataset_key}' from {url}. Error: {e}"
            )

    return os.path.abspath(cached_path)


def get_filo_weights_cache(path_or_dataset: str) -> str:
    HF_WEIGHTS_URLS = {
        "mvtec": "https://huggingface.co/FantasticGNU/FiLo/resolve/main/filo_train_on_mvtec.pth",
        "visa":  "https://huggingface.co/FantasticGNU/FiLo/resolve/main/filo_train_on_visa.pth",
    }

    if os.path.exists(path_or_dataset) and os.path.isfile(path_or_dataset):
        return os.path.abspath(path_or_dataset)

    dataset_key = path_or_dataset.lower().strip()
    if dataset_key not in HF_WEIGHTS_URLS:
        raise ValueError(
            f"Argument '{path_or_dataset}' must be a valid path or 'mvtec'/'visa'."
        )

    torch_cache_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
    os.makedirs(torch_cache_dir, exist_ok=True)

    destination_path = os.path.join(
        torch_cache_dir, f"filo_train_on_{dataset_key}.pth"
    )

    if os.path.exists(destination_path):
        return os.path.abspath(destination_path)

    download_url = HF_WEIGHTS_URLS[dataset_key]
    try:
        torch.hub.download_url_to_file(download_url, destination_path, progress=True)
    except Exception as e:
        raise RuntimeError(
            f"Cannot download FiLo weights for {dataset_key}. Error: {e}"
        )

    return os.path.abspath(destination_path)
