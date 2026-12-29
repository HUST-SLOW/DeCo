#!/usr/bin/env python
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Training entrypoint for Anomaly LoRA (A-LoRA) with DR-Flow and PI-Flow."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.load_config import json_arguments, load_yaml, project_path, read_anomaly_training_prompts, read_product_prompt
from utils.checkpoint import prepare_training


def get_args(argv=None):
    parser = argparse.ArgumentParser(
        description="DeCo A-LoRA training. Shared hyperparameters come from YAML; P-LoRA and text encoders stay frozen. Gradient checkpointing is disabled for the mutable training routes.")
    parser.add_argument("--config", default="configs/deco.yaml")
    parser.add_argument("--dataset", choices=("mvtec",), default="mvtec",
                        help="Anomaly adapters are trained from MVTec source products.")
    parser.add_argument("--product", required=True, help="Source-product key in configs/prompts/<dataset>.json.")
    parser.add_argument("--instance_data_dir", required=True, help="Source anomaly directories, one subdirectory per anomaly.")
    parser.add_argument("--mask_dir", required=True, help="Matching source anomaly ground-truth mask directories.")
    parser.add_argument("--product_lora_path", required=True, help="Source product-checkpoint directory or its adapter file.")
    parser.add_argument("--output_dir", required=True, help="Anomaly adapter directory, e.g. outputs/checkpoints/mvtec/bottle/anomaly-checkpoint.")
    parser.add_argument("--max_train_steps", type=int, required=True)
    parser.add_argument("--checkpointing_steps", type=int, required=True)
    parser.add_argument("--resume_from_checkpoint", help="Accelerate checkpoint directory, or latest.")
    parser.add_argument("--dry_run", action="store_true", help="Print resolved arguments without loading models or writing files.")
    parser.add_argument("--overwrite", action="store_true", help="Allow a fresh run in an existing adapter output directory.")

    # Advanced settings not owned by the YAML configuration.
    parser.add_argument("--revision", default=None)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--lora_layers", default=None, help="Reserved; omit this option. DeCo requires the full attention projection set.")
    parser.add_argument("--lora_blocks", default=None, help="Reserved; omit this option. DeCo requires all transformer blocks.")
    parser.add_argument("--optimizer", choices=("AdamW", "adamw", "prodigy"), default="AdamW")
    parser.add_argument("--scale_lr", action="store_true")
    parser.add_argument("--lr_num_cycles", type=int, default=1)
    parser.add_argument("--lr_power", type=float, default=1.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--prodigy_beta3", type=float, default=None)
    parser.add_argument("--prodigy_decouple", action="store_true", default=True)
    parser.add_argument("--no-prodigy_decouple", dest="prodigy_decouple", action="store_false")
    parser.add_argument("--prodigy_use_bias_correction", action="store_true", default=True)
    parser.add_argument("--no-prodigy_use_bias_correction", dest="prodigy_use_bias_correction", action="store_false")
    parser.add_argument("--prodigy_safeguard_warmup", action="store_true", default=True)
    parser.add_argument("--no-prodigy_safeguard_warmup", dest="prodigy_safeguard_warmup", action="store_false")
    parser.add_argument("--weighting_scheme", choices=("sigma_sqrt", "logit_normal", "mode", "cosmap"), default="logit_normal")
    parser.add_argument("--logit_mean", type=float, default=0.0)
    parser.add_argument("--logit_std", type=float, default=1.0)
    parser.add_argument("--mode_scale", type=float, default=1.29)
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--upcast_before_saving", action="store_true")
    parser.add_argument("--logging_dir", default="logs")
    parser.set_defaults(num_train_epochs=1, train_text_encoder=False, gradient_checkpointing=False)
    return parser.parse_args(argv)


def load_args(cfg, args):
    """Load the source product's training vocabulary and the weight for the PI-Flow loss."""
    if args.dataset != "mvtec":
        raise ValueError("Anomaly training supports only MVTec source products.")
    if args.lora_layers is not None or args.lora_blocks is not None:
        raise ValueError("DeCo adapter loading requires the full attention projection set and all transformer blocks; "
                         "--lora_layers and --lora_blocks overrides are not supported.")
    training = cfg["training"]
    datasets = training["datasets"]
    models = training["models"]
    optimizer = training["optimizer"]

    args.resolution = datasets["resolution"]
    args.dataloader_num_workers = datasets["dataloader_num_workers"]
    args.repeats = datasets["repeats"]
    args.center_crop = datasets["center_crop"]["anomaly"]
    args.random_flip = datasets["random_flip"]["anomaly"]
    args.train_batch_size = datasets["batch_size"]["anomaly"]
    args.pretrained_model_name_or_path = str(project_path(models["pretrained_model_name_or_path"]))
    args.max_sequence_length = models["max_sequence_length"]

    args.learning_rate = optimizer["learning_rate"]["anomaly"]
    args.gradient_accumulation_steps = optimizer["gradient_accumulation_steps"]["anomaly"]
    args.lr_scheduler = optimizer["lr_scheduler"]
    args.lr_warmup_steps = optimizer["lr_warmup_steps"]
    args.adam_beta1 = optimizer["adam_beta1"]
    args.adam_beta2 = optimizer["adam_beta2"]
    args.adam_weight_decay = optimizer["adam_weight_decay"]
    args.adam_epsilon = optimizer["adam_epsilon"]
    args.use_8bit_adam = optimizer["use_8bit_adam"]["anomaly"]
    args.mixed_precision = training["mixed_precision"]
    args.seed = training["seed"]
    args.report_to = training["report_to"]
    args.loss3_weight = training["pi_loss_weight"]

    prompt = read_product_prompt(args.dataset, args.product)
    args.instance_prompt = args.product
    args.product_prompt = prompt["prompt"]
    args.anomaly_prompts = read_anomaly_training_prompts(args.dataset, args.product)
    args.config = str(project_path(args.config))
    args.instance_data_dir = str(project_path(args.instance_data_dir))
    args.mask_dir = str(project_path(args.mask_dir))
    args.product_lora_path = str(project_path(args.product_lora_path))
    args.output_dir = str(project_path(args.output_dir))
    if args.resume_from_checkpoint and args.resume_from_checkpoint != "latest":
        args.resume_from_checkpoint = str(project_path(args.resume_from_checkpoint))

    if args.max_train_steps < 1 or args.checkpointing_steps < 1:
        raise ValueError("Training and checkpointing steps must be positive.")
    if args.train_batch_size < 1 or args.gradient_accumulation_steps < 1 or args.repeats < 1:
        raise ValueError("Batch size, accumulation steps and repeats must be positive.")
    if args.dataloader_num_workers < 0:
        raise ValueError("Dataloader workers must be nonnegative.")
    if args.resolution < 1 or args.resolution % 8:
        raise ValueError("Resolution must be a positive multiple of 8.")
    if args.max_sequence_length != 77:
        raise ValueError("AP-Routing expects 77 CLIP positions plus 77 T5 positions.")
    if args.mixed_precision not in ("no", "fp16", "bf16"):
        raise ValueError("mixed_precision must be no, fp16 or bf16.")
    if not args.anomaly_prompts:
        raise ValueError("Anomaly training requires registered anomaly directory prompts.")
    return args


def main(argv=None):
    """Launch A-LoRA training with the frozen P-LoRA of the same source product."""
    args = get_args(argv)
    cfg = load_yaml(args.config)
    args = load_args(cfg, args)
    if args.dry_run:
        print(json.dumps(json_arguments(args), ensure_ascii=False, indent=2))
        return args
    prepare_training(args)
    from models.deco_alora import DeCoAnomaly

    model = DeCoAnomaly(args)
    return model.main()


if __name__ == "__main__":
    main()
