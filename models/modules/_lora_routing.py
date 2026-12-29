"""AP-Routing and QK-Routing in Dual-Routing Flow (DR-Flow) and inference.

The released A-LoRA implementation optimizes a dense delta matrix. We retain
that parameterization and its checkpoint keys. Its shape comes from the base
projection; there are no rank or alpha settings for the anomaly update.
"""

import torch
from torch import nn
from torch.nn import functional as F


TEXT_PROJECTIONS = frozenset({"add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"})
FORWARD_TYPES = frozenset({"merge", "weight_anomaly", "weight_product"})
TEXT_BLOCK_LENGTH = 77
TEXT_SPLITS = (2, 1, 1, 1, 72)


def _validate_route(forward_type):
    if forward_type not in FORWARD_TYPES:
        raise ValueError(
            f"Unknown DeCo route {forward_type!r}; expected one of {sorted(FORWARD_TYPES)}."
        )


def _route_text(x, anomaly_weight, product_weight):
    """AP-Routing for Text Token Split in DR-Flow.

    In each CLIP or T5 block, position 2 uses A-LoRA, position 4 uses P-LoRA,
    and all other positions use both (zero-based indexing). The adapter
    projection records gradients only for input slices that are leaf tensors.
    """
    expected_length = 2 * TEXT_BLOCK_LENGTH
    if x.ndim != 3 or x.shape[1] != expected_length:
        raise ValueError(
            "DeCo text routing requires a [batch, 154, channels] tensor "
            f"(77 CLIP + 77 T5 tokens); received {tuple(x.shape)}. "
            "Use max_sequence_length=77 and the configured DeCo prompt template."
        )
    x_first, x_second = torch.split(x, [TEXT_BLOCK_LENGTH, TEXT_BLOCK_LENGTH], dim=1)

    def process_chunk(block):
        parts = torch.split(block, TEXT_SPLITS, dim=1)
        # Keep the source's separate additions and their backward paths.
        weights = [
            anomaly_weight + product_weight,
            anomaly_weight,
            anomaly_weight + product_weight,
            product_weight,
            anomaly_weight + product_weight,
        ]
        outputs = []
        for part, weight in zip(parts, weights):
            with torch.set_grad_enabled(part.is_leaf):
                outputs.append(F.linear(part, weight))
        return torch.cat(outputs, dim=1)

    out_first = process_chunk(x_first)
    out_second = process_chunk(x_second)
    return torch.cat([out_first, out_second], dim=1)


def _route_text_inference(x, anomaly_weight, product_weight):
    """AP-Routing for Text Token Split at inference, with source A-LoRA and target P-LoRA."""
    if x.ndim != 3 or x.shape[1] != 2 * TEXT_BLOCK_LENGTH:
        raise ValueError(
            "DeCo text routing requires a [batch, 154, channels] tensor "
            f"(77 CLIP + 77 T5 tokens); received {tuple(x.shape)}. "
            "Use max_sequence_length=77 and the configured DeCo prompt template."
        )
    weights = (anomaly_weight + product_weight, anomaly_weight,
               anomaly_weight + product_weight, product_weight,
               anomaly_weight + product_weight)
    blocks = torch.split(x, [TEXT_BLOCK_LENGTH, TEXT_BLOCK_LENGTH], dim=1)
    outputs = []
    for block in blocks:
        parts = torch.split(block, TEXT_SPLITS, dim=1)
        outputs.append(torch.cat([F.linear(part, weight) for part, weight in zip(parts, weights)], dim=1))
    return torch.cat(outputs, dim=1)


class AnomalyProductLoRALinear(nn.Module):
    """A-LoRA training projection with a trainable anomaly delta and a frozen product delta."""

    def __init__(self, base_layer, part="to_q"):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"DeCo routing requires nn.Linear, received {type(base_layer).__name__}.")
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.dtype = base_layer.weight.dtype
        self.part = part
        self.forward_type = "merge"
        options = {"device": base_layer.weight.device, "dtype": self.dtype}
        shape = (self.out_features, self.in_features)
        self.weight_anomaly = nn.Parameter(torch.randn(shape, **options) * 0.01)
        self.weight_product = nn.Parameter(torch.zeros(shape, **options), requires_grad=False)

    def set_forward_type(self, type="merge"):
        _validate_route(type)
        self.forward_type = type

    def get_merged_weight(self):
        return self.weight_anomaly + self.weight_product

    # The legacy name remains available to callers loading old experiments.
    get_ziplora_weight = get_merged_weight

    def forward(self, x):
        """Apply AP/QK routing for DR-Flow or a single adapter for PI-Flow.

        In QK-Routing the image query uses A-LoRA and image keys/values use P-LoRA.
        """
        base_output = self.base_layer(x)
        if self.forward_type == "merge" and self.part in TEXT_PROJECTIONS:
            lora_output = _route_text(x, self.weight_anomaly, self.weight_product).to(self.dtype)
        # QK-Routing for Structure Extraction
        elif self.forward_type == "merge" and self.part == "to_q":
            lora_output = F.linear(x, weight=self.weight_anomaly)
        elif self.forward_type == "merge" and self.part in {"to_k", "to_v"}:
            lora_output = F.linear(x, weight=self.weight_product)
        else:
            if self.forward_type == "merge":
                weight = self.get_merged_weight()
            elif self.forward_type == "weight_anomaly":
                weight = self.weight_anomaly
            elif self.forward_type == "weight_product":
                weight = self.weight_product
            else:
                raise ValueError(self.forward_type)
            lora_output = F.linear(x, weight=weight)

        return base_output + lora_output


class AnomalyProductLoRALinearInference(nn.Module):
    """DeCo inference projection with separate anomaly and product deltas.

    ``scale`` is retained as checkpoint/API metadata. PCC strength belongs to
    ``pipeline(..., pcc_scale=...)``; the released projection did not scale A/P.
    In the optional anomaly-only route, image keys and values use the base
    projection alone.
    """

    def __init__(self, base_layer, part="to_q", scale=1.0):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"DeCo routing requires nn.Linear, received {type(base_layer).__name__}.")
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.dtype = base_layer.weight.dtype
        self.part = part
        self.scale = scale
        self.forward_type = "merge"
        options = {"device": base_layer.weight.device, "dtype": self.dtype}
        shape = (self.out_features, self.in_features)
        self.weight_anomaly = nn.Parameter(torch.zeros(shape, **options), requires_grad=False)
        self.weight_product = nn.Parameter(torch.zeros(shape, **options), requires_grad=False)

    def set_forward_type(self, type="merge"):
        _validate_route(type)
        self.forward_type = type

    def get_merged_weight(self):
        return self.weight_anomaly + self.weight_product

    get_ziplora_weight = get_merged_weight

    def forward(self, x):
        """Apply hybrid AP/QK routing or the selected single adapter at inference."""
        base_output = self.base_layer(x)
        if self.forward_type == "merge" and self.part in TEXT_PROJECTIONS:
            lora_output = _route_text_inference(x, self.weight_anomaly, self.weight_product).to(self.dtype)
        # QK-Routing for Structure Extraction
        elif self.forward_type == "merge" and self.part == "to_q":
            lora_output = F.linear(x, weight=self.weight_anomaly)
        elif self.forward_type == "merge" and self.part in {"to_k", "to_v"}:
            lora_output = F.linear(x, weight=self.weight_product)
        elif self.forward_type == "weight_anomaly" and self.part in {"to_k", "to_v"}:
            lora_output = 0.0
        else:
            if self.forward_type == "merge":
                weight = self.get_merged_weight()
            elif self.forward_type == "weight_anomaly":
                weight = self.weight_anomaly
            elif self.forward_type == "weight_product":
                weight = self.weight_product
            else:
                raise ValueError(self.forward_type)
            lora_output = F.linear(x, weight=weight)
        return base_output + lora_output
