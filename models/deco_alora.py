#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Anomaly LoRA (A-LoRA) training with Dual-Routing Flow and Product-Invariant Flow."""

import json
from datasets.deco_anomaly_dataset import DeCoAnomalyDataset, collate_fn
import copy
import logging
import math
import os
from pathlib import Path
import torch
import torch.utils.checkpoint
import torch.nn.functional as F
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from tqdm.auto import tqdm
from transformers import CLIPTokenizer, PretrainedConfig, T5TokenizerFast
from safetensors.torch import load_file
import diffusers
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel, StableDiffusion3Pipeline
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params, compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3
from diffusers.utils import check_min_version, is_wandb_available
from diffusers.utils.torch_utils import is_compiled_module
from models.modules._lora_io import get_lora_weights, inject_lora_weights_into_transformer, set_training_route
from models.modules._lora_routing import AnomalyProductLoRALinear
check_min_version('0.36.0.dev0')
logger = get_logger(__name__)

def load_text_encoders(args, class_one, class_two, class_three):
    text_encoder_one = class_one.from_pretrained(args.pretrained_model_name_or_path, subfolder='text_encoder', revision=args.revision, variant=args.variant)
    text_encoder_two = class_two.from_pretrained(args.pretrained_model_name_or_path, subfolder='text_encoder_2', revision=args.revision, variant=args.variant)
    text_encoder_three = class_three.from_pretrained(args.pretrained_model_name_or_path, subfolder='text_encoder_3', revision=args.revision, variant=args.variant)
    return (text_encoder_one, text_encoder_two, text_encoder_three)

def import_model_class_from_model_name_or_path(pretrained_model_name_or_path: str, revision: str, subfolder: str='text_encoder'):
    text_encoder_config = PretrainedConfig.from_pretrained(pretrained_model_name_or_path, subfolder=subfolder, revision=revision)
    model_class = text_encoder_config.architectures[0]
    if model_class == 'CLIPTextModelWithProjection':
        from transformers import CLIPTextModelWithProjection
        return CLIPTextModelWithProjection
    elif model_class == 'T5EncoderModel':
        from transformers import T5EncoderModel
        return T5EncoderModel
    else:
        raise ValueError(f'{model_class} is not supported.')

def _encode_prompt_with_t5(text_encoder, tokenizer, max_sequence_length, prompt=None, num_images_per_prompt=1, device=None, text_input_ids=None):
    """Return the T5 token block of the SD3 prompt embedding."""
    prompt = [prompt] if isinstance(prompt, str) else prompt
    batch_size = len(prompt)
    if tokenizer is not None:
        text_inputs = tokenizer(prompt, padding='max_length', max_length=max_sequence_length, truncation=True, add_special_tokens=True, return_tensors='pt')
        text_input_ids = text_inputs.input_ids
    elif text_input_ids is None:
        raise ValueError('text_input_ids must be provided when the tokenizer is not specified')
    prompt_embeds = text_encoder(text_input_ids.to(device))[0]
    dtype = text_encoder.dtype
    prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
    (_, seq_len, _) = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)
    return prompt_embeds

def _encode_prompt_with_clip(text_encoder, tokenizer, prompt: str, device=None, text_input_ids=None, num_images_per_prompt: int=1):
    """Return one CLIP encoder's penultimate token states and pooled text embedding."""
    prompt = [prompt] if isinstance(prompt, str) else prompt
    batch_size = len(prompt)
    if tokenizer is not None:
        text_inputs = tokenizer(prompt, padding='max_length', max_length=77, truncation=True, return_tensors='pt')
        text_input_ids = text_inputs.input_ids
    elif text_input_ids is None:
        raise ValueError('text_input_ids must be provided when the tokenizer is not specified')
    prompt_embeds = text_encoder(text_input_ids.to(device), output_hidden_states=True)
    pooled_prompt_embeds = prompt_embeds[0]
    prompt_embeds = prompt_embeds.hidden_states[-2]
    prompt_embeds = prompt_embeds.to(dtype=text_encoder.dtype, device=device)
    (_, seq_len, _) = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)
    return (prompt_embeds, pooled_prompt_embeds)

def encode_prompt(text_encoders, tokenizers, prompt: str, max_sequence_length, device=None, num_images_per_prompt: int=1, text_input_ids_list=None):
    """Assemble SD3 conditioning as a CLIP block followed by T5, with pooled CLIP features."""
    prompt = [prompt] if isinstance(prompt, str) else prompt
    clip_tokenizers = tokenizers[:2]
    clip_text_encoders = text_encoders[:2]
    clip_prompt_embeds_list = []
    clip_pooled_prompt_embeds_list = []
    for (i, (tokenizer, text_encoder)) in enumerate(zip(clip_tokenizers, clip_text_encoders)):
        (prompt_embeds, pooled_prompt_embeds) = _encode_prompt_with_clip(text_encoder=text_encoder, tokenizer=tokenizer, prompt=prompt, device=device if device is not None else text_encoder.device, num_images_per_prompt=num_images_per_prompt, text_input_ids=text_input_ids_list[i] if text_input_ids_list else None)
        clip_prompt_embeds_list.append(prompt_embeds)
        clip_pooled_prompt_embeds_list.append(pooled_prompt_embeds)
    clip_prompt_embeds = torch.cat(clip_prompt_embeds_list, dim=-1)
    pooled_prompt_embeds = torch.cat(clip_pooled_prompt_embeds_list, dim=-1)
    t5_prompt_embed = _encode_prompt_with_t5(text_encoders[-1], tokenizers[-1], max_sequence_length, prompt=prompt, num_images_per_prompt=num_images_per_prompt, text_input_ids=text_input_ids_list[-1] if text_input_ids_list else None, device=device if device is not None else text_encoders[-1].device)
    clip_prompt_embeds = torch.nn.functional.pad(clip_prompt_embeds, (0, t5_prompt_embed.shape[-1] - clip_prompt_embeds.shape[-1]))
    prompt_embeds = torch.cat([clip_prompt_embeds, t5_prompt_embed], dim=-2)
    return (prompt_embeds, pooled_prompt_embeds)

class DeCoAnomaly:
    """Anomaly LoRA (A-LoRA) trainer."""

    def __init__(self, args):
        self.args = args

        # Output and runtime settings.
        self.output_dir = args.output_dir
        self.logging_dir = args.logging_dir
        self.mixed_precision = args.mixed_precision
        self.report_to = args.report_to
        self.seed = args.seed
        self.allow_tf32 = args.allow_tf32
        self.upcast_before_saving = args.upcast_before_saving

        # Dataset settings.
        self.instance_data_dir = args.instance_data_dir
        self.instance_prompt = args.instance_prompt
        self.mask_dir = args.mask_dir
        self.resolution = args.resolution
        self.repeats = args.repeats
        self.center_crop = args.center_crop
        self.random_flip = args.random_flip
        self.dataloader_num_workers = args.dataloader_num_workers
        self.train_batch_size = args.train_batch_size

        # Model and prompt settings.
        self.pretrained_model_name_or_path = args.pretrained_model_name_or_path
        self.product_lora_path = args.product_lora_path
        self.revision = args.revision
        self.variant = args.variant
        self.product_prompt = args.product_prompt
        self.anomaly_prompts = args.anomaly_prompts
        self.lora_layers = args.lora_layers
        self.lora_blocks = args.lora_blocks
        self.max_sequence_length = args.max_sequence_length
        self.gradient_checkpointing = args.gradient_checkpointing

        # Optimizer and flow objective settings.
        self.learning_rate = args.learning_rate
        self.gradient_accumulation_steps = args.gradient_accumulation_steps
        self.optimizer = args.optimizer
        self.use_8bit_adam = args.use_8bit_adam
        self.adam_beta1 = args.adam_beta1
        self.adam_beta2 = args.adam_beta2
        self.adam_weight_decay = args.adam_weight_decay
        self.adam_epsilon = args.adam_epsilon
        self.prodigy_beta3 = args.prodigy_beta3
        self.prodigy_decouple = args.prodigy_decouple
        self.prodigy_use_bias_correction = args.prodigy_use_bias_correction
        self.prodigy_safeguard_warmup = args.prodigy_safeguard_warmup
        self.scale_lr = args.scale_lr
        self.lr_scheduler = args.lr_scheduler
        self.lr_warmup_steps = args.lr_warmup_steps
        self.lr_num_cycles = args.lr_num_cycles
        self.lr_power = args.lr_power
        self.max_grad_norm = args.max_grad_norm
        self.weighting_scheme = args.weighting_scheme
        self.logit_mean = args.logit_mean
        self.logit_std = args.logit_std
        self.mode_scale = args.mode_scale
        self.loss3_weight = args.loss3_weight

        # Training steps and optional prior preservation.
        self.max_train_steps = args.max_train_steps
        self.checkpointing_steps = args.checkpointing_steps
        self.resume_from_checkpoint = args.resume_from_checkpoint
        self.num_train_epochs = args.num_train_epochs

    def main(self):
        """Train A-LoRA with DR-Flow and PI-Flow using the frozen source product P-LoRA."""
        if torch.backends.mps.is_available() and self.mixed_precision == 'bf16':
            raise ValueError('Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead.')
        logging_dir = Path(self.output_dir, self.logging_dir)
        accelerator_project_config = ProjectConfiguration(project_dir=self.output_dir, logging_dir=logging_dir)
        kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        accelerator = Accelerator(gradient_accumulation_steps=self.gradient_accumulation_steps, mixed_precision=self.mixed_precision, log_with=self.report_to, project_config=accelerator_project_config, kwargs_handlers=[kwargs])
        if torch.backends.mps.is_available():
            accelerator.native_amp = False
        if self.report_to == 'wandb':
            if not is_wandb_available():
                raise ImportError('Make sure to install wandb if you want to use it for logging during training.')
        logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s - %(message)s', datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)
        logger.info(accelerator.state, main_process_only=False)
        if accelerator.is_local_main_process:
            transformers.utils.logging.set_verbosity_warning()
            diffusers.utils.logging.set_verbosity_info()
        else:
            transformers.utils.logging.set_verbosity_error()
            diffusers.utils.logging.set_verbosity_error()
        if self.seed is not None:
            set_seed(self.seed)
        if accelerator.is_main_process:
            if self.output_dir is not None:
                os.makedirs(self.output_dir, exist_ok=True)
        tokenizer_one = CLIPTokenizer.from_pretrained(self.pretrained_model_name_or_path, subfolder='tokenizer', revision=self.revision)
        tokenizer_two = CLIPTokenizer.from_pretrained(self.pretrained_model_name_or_path, subfolder='tokenizer_2', revision=self.revision)
        # Preserve the original loading call and the checkpoint tokenizer settings.
        tokenizer_three = T5TokenizerFast.from_pretrained(
            self.pretrained_model_name_or_path, subfolder='tokenizer_3', revision=self.revision,
        )
        text_encoder_cls_one = import_model_class_from_model_name_or_path(self.pretrained_model_name_or_path, self.revision)
        text_encoder_cls_two = import_model_class_from_model_name_or_path(self.pretrained_model_name_or_path, self.revision, subfolder='text_encoder_2')
        text_encoder_cls_three = import_model_class_from_model_name_or_path(self.pretrained_model_name_or_path, self.revision, subfolder='text_encoder_3')
        noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(self.pretrained_model_name_or_path, subfolder='scheduler')
        noise_scheduler_copy = copy.deepcopy(noise_scheduler)
        (text_encoder_one, text_encoder_two, text_encoder_three) = load_text_encoders(self, text_encoder_cls_one, text_encoder_cls_two, text_encoder_cls_three)
        vae = AutoencoderKL.from_pretrained(self.pretrained_model_name_or_path, subfolder='vae', revision=self.revision, variant=self.variant)
        transformer = SD3Transformer2DModel.from_pretrained(self.pretrained_model_name_or_path, subfolder='transformer', revision=self.revision, variant=self.variant)
        transformer.requires_grad_(False)
        vae.requires_grad_(False)
        text_encoder_one.requires_grad_(False)
        text_encoder_two.requires_grad_(False)
        text_encoder_three.requires_grad_(False)
        weight_dtype = torch.float32
        if accelerator.mixed_precision == 'fp16':
            weight_dtype = torch.float16
        elif accelerator.mixed_precision == 'bf16':
            weight_dtype = torch.bfloat16
        if torch.backends.mps.is_available() and weight_dtype == torch.bfloat16:
            raise ValueError('Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead.')
        vae.to(accelerator.device, dtype=torch.float32)
        transformer.to(accelerator.device, dtype=weight_dtype)
        text_encoder_one.to(accelerator.device, dtype=weight_dtype)
        text_encoder_two.to(accelerator.device, dtype=weight_dtype)
        text_encoder_three.to(accelerator.device, dtype=weight_dtype)
        if self.gradient_checkpointing:
            transformer.enable_gradient_checkpointing()
        if self.lora_layers is not None:
            target_modules = [layer.strip() for layer in self.lora_layers.split(',')]
        else:
            target_modules = ['attn.add_k_proj', 'attn.add_q_proj', 'attn.add_v_proj', 'attn.to_add_out', 'attn.to_k', 'attn.to_out.0', 'attn.to_q', 'attn.to_v']
        if self.lora_blocks is not None:
            target_blocks = [int(block.strip()) for block in self.lora_blocks.split(',')]
            target_modules = [f'transformer_blocks.{block}.{module}' for block in target_blocks for module in target_modules]
        lora_weights_product = get_lora_weights(self.product_lora_path)
        transformer = inject_lora_weights_into_transformer(lora_weights_product, transformer, target_modules=target_modules)

        def unwrap_model(model):
            model = accelerator.unwrap_model(model)
            model = model._orig_mod if is_compiled_module(model) else model
            return model

        def save_adapter(output_dir):
            """Export the learned dense A-LoRA deltas under the SD3 transformer adapter keys."""
            state = {
                f'{name}.lora.weight': module.weight_anomaly.detach().cpu().contiguous()
                for name, module in unwrap_model(transformer).named_modules()
                if isinstance(module, AnomalyProductLoRALinear)
            }
            if self.upcast_before_saving:
                state = {key: value.float() for key, value in state.items()}
            StableDiffusion3Pipeline.save_lora_weights(output_dir, transformer_lora_layers=state)

        def save_model_hook(models, weights, output_dir):
            if accelerator.is_main_process:
                save_adapter(output_dir)
                save_adapter(self.output_dir)
            for _ in models:
                if weights:
                    weights.pop()

        def load_model_hook(models, input_dir):
            """Restore the dense A-LoRA deltas into the routed projections for resumed training."""
            state = load_file(str(Path(input_dir) / 'pytorch_lora_weights.safetensors'))
            with torch.no_grad():
                for name, module in unwrap_model(transformer).named_modules():
                    if isinstance(module, AnomalyProductLoRALinear):
                        key = f'transformer.{name}.lora.weight'
                        module.weight_anomaly.copy_(state[key].to(module.weight_anomaly))
            models.clear()

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)
        if self.allow_tf32 and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
        if self.scale_lr:
            self.learning_rate = self.learning_rate * self.gradient_accumulation_steps * self.train_batch_size * accelerator.num_processes
        if self.mixed_precision == 'fp16':
            models = [transformer]
            cast_training_params(models, dtype=torch.float32)
        transformer_lora_parameters = list(filter(lambda p: p.requires_grad, transformer.parameters()))
        total_params = sum((p.numel() for p in transformer_lora_parameters))
        logger.info(f'Number of LoRA Trainable Parameters: {total_params * 1e-06:.2f} M')
        transformer_parameters_with_lr = {'params': transformer_lora_parameters, 'lr': self.learning_rate}
        params_to_optimize = [transformer_parameters_with_lr]
        if not (self.optimizer.lower() == 'prodigy' or self.optimizer.lower() == 'adamw'):
            logger.warning(f'Unsupported choice of optimizer: {self.optimizer}.Supported optimizers include [adamW, prodigy].Defaulting to adamW')
            self.optimizer = 'adamw'
        if self.use_8bit_adam and (not self.optimizer.lower() == 'adamw'):
            logger.warning(f"use_8bit_adam is ignored when optimizer is not set to 'AdamW'. Optimizer was set to {self.optimizer.lower()}")
        if self.optimizer.lower() == 'adamw':
            if self.use_8bit_adam:
                try:
                    import bitsandbytes as bnb
                except ImportError:
                    raise ImportError('To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`.')
                optimizer_class = bnb.optim.AdamW8bit
            else:
                optimizer_class = torch.optim.AdamW
            optimizer = optimizer_class(params_to_optimize, betas=(self.adam_beta1, self.adam_beta2), weight_decay=self.adam_weight_decay, eps=self.adam_epsilon)
        if self.optimizer.lower() == 'prodigy':
            try:
                import prodigyopt
            except ImportError:
                raise ImportError('To use Prodigy, please install the prodigyopt library: `pip install prodigyopt`')
            optimizer_class = prodigyopt.Prodigy
            if self.learning_rate <= 0.1:
                logger.warning("Learning rate is too low. When using prodigy, it's generally better to set learning rate around 1.0")
            optimizer = optimizer_class(params_to_optimize, betas=(self.adam_beta1, self.adam_beta2), beta3=self.prodigy_beta3, weight_decay=self.adam_weight_decay, eps=self.adam_epsilon, decouple=self.prodigy_decouple, use_bias_correction=self.prodigy_use_bias_correction, safeguard_warmup=self.prodigy_safeguard_warmup)
        train_dataset = DeCoAnomalyDataset(instance_data_root=self.instance_data_dir, instance_prompt=self.instance_prompt, mask_root=self.mask_dir, product_prompt=self.product_prompt, anomaly_prompts=self.anomaly_prompts, size=self.resolution, repeats=self.repeats, center_crop=self.center_crop, random_flip=self.random_flip)
        train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=self.train_batch_size, shuffle=True, collate_fn=collate_fn, num_workers=self.dataloader_num_workers)
        tokenizers = [tokenizer_one, tokenizer_two, tokenizer_three]
        text_encoders = [text_encoder_one, text_encoder_two, text_encoder_three]

        def compute_text_embeddings(prompt, text_encoders, tokenizers):
            """Encode the joint DR-Flow prompt or a product-only or anomaly-only PI-Flow prompt."""
            with torch.no_grad():
                (prompt_embeds, pooled_prompt_embeds) = encode_prompt(text_encoders, tokenizers, prompt, self.max_sequence_length)
                prompt_embeds = prompt_embeds.to(accelerator.device)
                pooled_prompt_embeds = pooled_prompt_embeds.to(accelerator.device)
            return (prompt_embeds, pooled_prompt_embeds)
        vae_config_shift_factor = vae.config.shift_factor
        vae_config_scaling_factor = vae.config.scaling_factor
        overrode_max_train_steps = False
        num_update_steps_per_epoch = math.ceil(len(train_dataloader) / self.gradient_accumulation_steps)
        if self.max_train_steps is None:
            self.max_train_steps = self.num_train_epochs * num_update_steps_per_epoch
            overrode_max_train_steps = True
        lr_scheduler = get_scheduler(self.lr_scheduler, optimizer=optimizer, num_warmup_steps=self.lr_warmup_steps * accelerator.num_processes, num_training_steps=self.max_train_steps * accelerator.num_processes, num_cycles=self.lr_num_cycles, power=self.lr_power)
        (transformer, optimizer, train_dataloader, lr_scheduler) = accelerator.prepare(transformer, optimizer, train_dataloader, lr_scheduler)
        num_update_steps_per_epoch = math.ceil(len(train_dataloader) / self.gradient_accumulation_steps)
        if overrode_max_train_steps:
            self.max_train_steps = self.num_train_epochs * num_update_steps_per_epoch
        self.num_train_epochs = math.ceil(self.max_train_steps / num_update_steps_per_epoch)
        if accelerator.is_main_process:
            tracker_name = 'deco-anomaly'
            training_config = {**vars(self.args), **vars(self)}
            training_config.pop('args')
            accelerator.init_trackers(tracker_name, config={key: json.dumps(value) if isinstance(value, (dict, list)) else value for key, value in training_config.items() if value is not None})
        total_batch_size = self.train_batch_size * accelerator.num_processes * self.gradient_accumulation_steps
        logger.info('***** Running training *****')
        logger.info(f'  Num examples = {len(train_dataset)}')
        logger.info(f'  Num batches each epoch = {len(train_dataloader)}')
        logger.info(f'  Num Epochs = {self.num_train_epochs}')
        logger.info(f'  Instantaneous batch size per device = {self.train_batch_size}')
        logger.info(f'  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}')
        logger.info(f'  Gradient Accumulation steps = {self.gradient_accumulation_steps}')
        logger.info(f'  Total optimization steps = {self.max_train_steps}')
        global_step = 0
        first_epoch = 0
        if self.resume_from_checkpoint:
            path = Path(self.output_dir) / 'checkpoint' if self.resume_from_checkpoint == 'latest' else Path(self.resume_from_checkpoint)
            if not path.is_dir():
                raise ValueError(f'Checkpoint does not exist: {path}')
            accelerator.print(f'Resuming from checkpoint {path}')
            accelerator.load_state(str(path))
            with (path / 'training_state.json').open(encoding='utf-8') as handle:
                global_step = json.load(handle)['global_step']
            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch
        else:
            initial_global_step = 0
        progress_bar = tqdm(range(0, self.max_train_steps), initial=initial_global_step, desc='Steps', disable=not accelerator.is_local_main_process)

        def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
            """Look up the flow-matching noise levels and shape them for latent interpolation."""
            sigmas = noise_scheduler_copy.sigmas.to(device=accelerator.device, dtype=dtype)
            schedule_timesteps = noise_scheduler_copy.timesteps.to(accelerator.device)
            timesteps = timesteps.to(accelerator.device)
            step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
            sigma = sigmas[step_indices].flatten()
            while len(sigma.shape) < n_dim:
                sigma = sigma.unsqueeze(-1)
            return sigma
            
        for epoch in range(first_epoch, self.num_train_epochs):
            if global_step >= self.max_train_steps:
                break
            transformer.train()
            # The source resumes from the beginning of first_epoch; it does not
            # skip batches within that epoch. Keep the same sample/RNG sequence.
            for (step, batch) in enumerate(train_dataloader):
                with accelerator.accumulate(transformer):
                    # 1. Encode the joint prompt for DR-Flow and the two single-concept prompts for PI-Flow.
                    prompts = batch['instance_prompt']
                    mask = batch['mask']
                    mask = mask.unsqueeze(1)
                    (anomaly_prompt_embeds, anomaly_pooled_prompt_embeds) = compute_text_embeddings(batch['anomaly_prompt'], text_encoders, tokenizers)
                    (product_prompt_embeds, product_pooled_prompt_embeds) = compute_text_embeddings(batch['product_prompt'], text_encoders, tokenizers)
                    product_prompt_embeds = product_prompt_embeds.detach()
                    product_pooled_prompt_embeds = product_pooled_prompt_embeds.detach()
                    (prompt_embeds, pooled_prompt_embeds) = compute_text_embeddings(prompts, text_encoders, tokenizers)

                    # 2. Encode the source anomaly image and scale its clean latent to SD3 coordinates.
                    pixel_values = batch['pixel_values'].to(dtype=vae.dtype)
                    model_input = vae.encode(pixel_values).latent_dist.sample()
                    model_input = (model_input - vae_config_shift_factor) * vae_config_scaling_factor
                    model_input = model_input.to(dtype=weight_dtype)

                    # 3. Sample noise and a timestep per image. All three predictions share this noisy latent.
                    noise = torch.randn_like(model_input)
                    bsz = model_input.shape[0]
                    u = compute_density_for_timestep_sampling(weighting_scheme=self.weighting_scheme, batch_size=bsz, logit_mean=self.logit_mean, logit_std=self.logit_std, mode_scale=self.mode_scale)
                    indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
                    timesteps = noise_scheduler_copy.timesteps[indices].to(device=model_input.device)
                    sigmas = get_sigmas(timesteps, n_dim=model_input.ndim, dtype=model_input.dtype)
                    noisy_model_input = (1.0 - sigmas) * model_input + sigmas * noise

                    # 4. Product-Invariant Flow (PI-Flow): predict the frozen P-LoRA velocity,
                    #    then the A-LoRA velocity, each with its own prompt.
                    with torch.no_grad():
                        transformer = set_training_route(transformer, type='weight_product')
                        product_model_pred = transformer(hidden_states=noisy_model_input, timestep=timesteps, encoder_hidden_states=product_prompt_embeds, pooled_projections=product_pooled_prompt_embeds, return_dict=False)[0]
                    transformer = set_training_route(transformer, type='weight_anomaly')
                    anomaly_model_pred = transformer(hidden_states=noisy_model_input, timestep=timesteps, encoder_hidden_states=anomaly_prompt_embeds, pooled_projections=anomaly_pooled_prompt_embeds, return_dict=False)[0]

                    # 5. Dual-Routing Flow (DR-Flow): predict the joint velocity with AP/QK routing.
                    transformer = set_training_route(transformer, type='merge')
                    model_pred = transformer(hidden_states=noisy_model_input, timestep=timesteps, encoder_hidden_states=prompt_embeds, pooled_projections=pooled_prompt_embeds, return_dict=False)[0]

                    # 6. DR-Flow loss: fit the joint velocity to noise minus clean latent
                    #    inside the resized anomaly mask, with the SD3 timestep weighting.
                    weighting = compute_loss_weighting_for_sd3(weighting_scheme=self.weighting_scheme, sigmas=sigmas)
                    target = noise - model_input
                    mask = mask.clone()
                    mask = mask.to(model_input.device)
                    mask = F.interpolate(mask, size=(model_pred.shape[-1], model_pred.shape[-1]), mode='bilinear', align_corners=False)
                    ground_truth = mask.repeat(1, model_pred.shape[1], 1, 1).bool()
                    pred_masked = model_pred[ground_truth]
                    target_masked = target[ground_truth]
                    dr_loss = torch.mean(
                        (weighting.float() * (pred_masked.float() - target_masked.float()) ** 2).reshape(target.shape[0], -1),
                        1,
                    )

                    # 7. PI-Flow loss: fit the A-LoRA velocity to the target velocity minus
                    #    the frozen product velocity at the same masked positions.
                    ground_truth = mask.squeeze(1).bool()
                    v_target = noise - model_input
                    residual_target = v_target - product_model_pred.detach()
                    anomaly_sel = anomaly_model_pred.permute(0, 2, 3, 1)[ground_truth]
                    residual_sel = residual_target.permute(0, 2, 3, 1)[ground_truth]
                    # Empty selections retain the source behavior (NaN), not zero loss.
                    pi_loss = F.mse_loss(anomaly_sel, residual_sel)

                    # 8. Backpropagate the joint loss. Update A-LoRA when gradient accumulation completes.
                    dr_loss = dr_loss.mean()
                    pi_loss_weight = self.loss3_weight
                    loss = dr_loss + pi_loss_weight * pi_loss
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(transformer_lora_parameters, self.max_grad_norm)
                        optimizer.step()
                        lr_scheduler.step()
                        optimizer.zero_grad()
                if accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1
                    if global_step % self.checkpointing_steps == 0:
                        save_path = Path(self.output_dir) / 'checkpoint'
                        accelerator.save_state(str(save_path))
                        if accelerator.is_main_process:
                            with (save_path / 'training_state.json').open('w', encoding='utf-8') as handle:
                                json.dump({'global_step': global_step}, handle)
                        logger.info(f'Saved state to {save_path}')
                logs = {'loss': loss.detach().item(), 'dr_loss': dr_loss.detach().item(), 'pi_loss': pi_loss.detach().item(), 'lr': lr_scheduler.get_last_lr()[0]}
                progress_bar.set_postfix(**logs)
                accelerator.log(logs, step=global_step)
                if global_step >= self.max_train_steps:
                    break
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            save_adapter(self.output_dir)
        accelerator.end_training()
