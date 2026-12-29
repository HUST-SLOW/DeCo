"""Load and install DeCo's product/anomaly adapter weights.

The public aliases at the end preserve the released training-script API.
No alpha/rank rescaling is introduced: factorized product deltas are B @ A,
and dense anomaly deltas use the original ``.lora.weight`` checkpoint keys.
"""

from pathlib import Path
from typing import Dict, Optional

import torch
from safetensors import safe_open
from torch import nn

from ._lora_routing import (
    AnomalyProductLoRALinear,
    AnomalyProductLoRALinearInference,
    _validate_route,
)


DEFAULT_TARGET_MODULES = (
    "attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj", "attn.to_add_out",
    "attn.to_k", "attn.to_out.0", "attn.to_q", "attn.to_v",
)


def get_lora_weights(lora_name_or_path: str, subfolder: Optional[str] = None, **kwargs) -> Dict[str, torch.Tensor]:
    """Read a local safetensors file or an adapter checkpoint directory."""
    path = Path(lora_name_or_path).expanduser()
    if subfolder is not None:
        path = path / subfolder
    if path.is_dir():
        path = path / "pytorch_lora_weights.safetensors"
    if path.suffix != ".safetensors":
        raise ValueError(f"Expected a .safetensors file or checkpoint directory, received: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"DeCo adapter checkpoint was not found: {path}")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return {key: handle.get_tensor(key) for key in handle.keys()}


def merge_lora_weights(tensors, key, part, prefix="transformer."):
    """Reconstruct one P-LoRA projection delta from its saved low-rank factors (B @ A)."""
    target = f"{prefix}{key}.{part}"
    down_key, up_key = target + ".lora_A.weight", target + ".lora_B.weight"
    missing = [name for name in (down_key, up_key) if name not in tensors]
    if missing:
        raise KeyError(f"Adapter checkpoint is missing required tensor(s): {', '.join(missing)}")
    down, up = tensors[down_key], tensors[up_key]
    if down.ndim != 2 or up.ndim != 2 or up.shape[1] != down.shape[0]:
        raise ValueError(f"Incompatible LoRA factors for {target}: A={tuple(down.shape)}, B={tuple(up.shape)}")
    return up @ down


def merge_lora_weights_for_inference(tensors, key, part, prefix="transformer."):
    """Accept either the dense A-LoRA format or the factorized P-LoRA format."""
    dense_key = f"{prefix}{key}.{part}.lora.weight"
    if dense_key in tensors:
        return tensors[dense_key]
    return merge_lora_weights(tensors, key, part, prefix)


def _attention_key(name):
    """Split a module path into its attention block and projection name (e.g. to_out.0)."""
    names = name.split(".")
    if "attn" not in names:
        raise ValueError(f"DeCo adapter target must be inside an attention module: {name}")
    index = names.index("attn")
    return ".".join(names[:index + 1]), ".".join(names[index + 1:])


def _check_weight_shape(weight, module, name):
    expected = (module.out_features, module.in_features)
    if tuple(weight.shape) != expected:
        raise ValueError(f"Adapter shape mismatch at {name}: expected {expected}, received {tuple(weight.shape)}")


def inject_lora_weights_into_transformer(
    state_dict_product, model, target_modules,
    delta_scale=0.01, use_zero_init=True, **kwargs,
):
    """Dual-LoRA training setup (trainable A-LoRA and frozen P-LoRA).

    The original implementation ignored ``delta_scale`` and ``use_zero_init``;
    they remain accepted for script compatibility. A uses N(0, 0.01) initialization.
    Traverse and replace each projection immediately, in the source's order.
    """
    if isinstance(target_modules, str):
        target_modules = [target_modules]
    matched = False
    for name, module in model.named_modules():
        if any(target in name for target in target_modules):
            if isinstance(module, nn.Linear):
                key, part = _attention_key(name)
                product_weight = merge_lora_weights(state_dict_product, key, part)
                _check_weight_shape(product_weight, module, name)
                replacement = AnomalyProductLoRALinear(module, part=part, **kwargs)
                replacement.load_state_dict({"weight_product": product_weight}, strict=False)
                try:
                    parent_name, child_name = name.rsplit(".", 1)
                    parent = model.get_submodule(parent_name)
                    setattr(parent, child_name, replacement)
                except ValueError:
                    setattr(model, name, replacement)
                matched = True
    if not matched:
        raise ValueError("No matching linear attention projections were found for the DeCo adapter targets.")
    return model


def set_training_route(transformer, type="merge"):
    """Select the merged route for DR-Flow or a single-adapter route for PI-Flow."""
    _validate_route(type)
    for module in transformer.modules():
        if isinstance(module, AnomalyProductLoRALinear):
            module.set_forward_type(type)
    return transformer


def set_inference_route(transformer, type="merge"):
    """Set the sampling route. PCC also uses the product-only route in its correction steps."""
    _validate_route(type)
    for _, module in transformer.named_modules():
        if isinstance(module, AnomalyProductLoRALinearInference):
            module.set_forward_type(type)
    return transformer


def inject_lora_weights_into_transformer_for_inference(
    model, anomaly_lora_path, product_lora_path, scale, **kwargs,
):
    """SD3 with hybrid LoRA injection (source A-LoRA and target P-LoRA)."""
    anomaly_weights = get_lora_weights(anomaly_lora_path, **kwargs)
    product_weights = get_lora_weights(product_lora_path, **kwargs)
    matched = False
    for name, module in model.named_modules():
        if any(target in name for target in DEFAULT_TARGET_MODULES):
            if isinstance(module, nn.Linear):
                key, part = _attention_key(name)
                anomaly = merge_lora_weights_for_inference(anomaly_weights, key, part)
                product = merge_lora_weights_for_inference(product_weights, key, part)
                _check_weight_shape(anomaly, module, name)
                _check_weight_shape(product, module, name)
                replacement = AnomalyProductLoRALinearInference(module, part=part, scale=scale, **kwargs)
                replacement.load_state_dict({"weight_anomaly": anomaly, "weight_product": product}, strict=False)
                try:
                    parent_name, child_name = name.rsplit(".", 1)
                    parent = model.get_submodule(parent_name)
                    setattr(parent, child_name, replacement)
                except ValueError:
                    setattr(model, name, replacement)
                matched = True
    if not matched:
        raise ValueError("No matching linear attention projections were found for the DeCo adapter targets.")
    return model


# Compatibility with the released scripts; new code can use semantic names.
ziplora_set_forward_type = set_training_route
ziplora_set_forward_type_inference = set_inference_route
