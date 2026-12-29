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

"""Product Information Binding with Product LoRA (P-LoRA)."""

import json
from datasets.deco_product_dataset import DeCoProductDataset, collate_fn, PromptDataset
import copy
import logging
import math
import os
from contextlib import nullcontext
from functools import partial
from pathlib import Path
import numpy as np
import torch
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from huggingface_hub.utils import insecure_hashlib
from peft import LoraConfig, set_peft_model_state_dict
from peft.utils import get_peft_model_state_dict
from tqdm.auto import tqdm
from transformers import CLIPTokenizer, PretrainedConfig, T5TokenizerFast
import diffusers
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel, StableDiffusion3Pipeline
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params, compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3, free_memory
from diffusers.utils import check_min_version, convert_unet_state_dict_to_peft, is_wandb_available
from diffusers.utils.torch_utils import is_compiled_module
if is_wandb_available():
    import wandb
check_min_version('0.36.0.dev0')
logger = get_logger(__name__)

def load_text_encoders(args, class_one, class_two, class_three):
    text_encoder_one = class_one.from_pretrained(args.pretrained_model_name_or_path, subfolder='text_encoder', revision=args.revision, variant=args.variant)
    text_encoder_two = class_two.from_pretrained(args.pretrained_model_name_or_path, subfolder='text_encoder_2', revision=args.revision, variant=args.variant)
    text_encoder_three = class_three.from_pretrained(args.pretrained_model_name_or_path, subfolder='text_encoder_3', revision=args.revision, variant=args.variant)
    return (text_encoder_one, text_encoder_two, text_encoder_three)

def log_validation(pipeline, args, accelerator, pipeline_args, epoch, torch_dtype, is_final_validation=False):
    """Generate P-LoRA validation samples for the configured experiment trackers."""
    logger.info(f'Running validation... \n Generating {args.num_validation_images} images with prompt: {args.validation_prompt}.')
    pipeline = pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)
    generator = torch.Generator(device=accelerator.device).manual_seed(args.seed) if args.seed is not None else None
    autocast_ctx = nullcontext()
    with autocast_ctx:
        images = [pipeline(**pipeline_args, generator=generator).images[0] for _ in range(args.num_validation_images)]
    for tracker in accelerator.trackers:
        phase_name = 'test' if is_final_validation else 'validation'
        if tracker.name == 'tensorboard':
            np_images = np.stack([np.asarray(img) for img in images])
            tracker.writer.add_images(phase_name, np_images, epoch, dataformats='NHWC')
        if tracker.name == 'wandb':
            tracker.log({phase_name: [wandb.Image(image, caption=f'{i}: {args.validation_prompt}') for (i, image) in enumerate(images)]})
    del pipeline
    free_memory()
    return images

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

class DeCoProduct:
    """Product LoRA (P-LoRA) trainer."""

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
        self.resolution = args.resolution
        self.max_train_images = args.max_train_images
        self.repeats = args.repeats
        self.center_crop = args.center_crop
        self.random_flip = args.random_flip
        self.dataloader_num_workers = args.dataloader_num_workers
        self.train_batch_size = args.train_batch_size
        self.class_data_dir = args.class_data_dir
        self.class_prompt = args.class_prompt
        self.num_class_images = args.num_class_images

        # Model and prompt settings.
        self.pretrained_model_name_or_path = args.pretrained_model_name_or_path
        self.revision = args.revision
        self.variant = args.variant
        self.product_prompt = args.product_prompt
        self.rank = args.rank
        self.lora_dropout = args.lora_dropout
        self.lora_layers = args.lora_layers
        self.lora_blocks = args.lora_blocks
        self.max_sequence_length = args.max_sequence_length
        self.gradient_checkpointing = args.gradient_checkpointing
        self.validation_prompt = args.validation_prompt
        self.num_validation_images = args.num_validation_images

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
        self.precondition_outputs = args.precondition_outputs

        # Training steps and optional prior preservation.
        self.max_train_steps = args.max_train_steps
        self.checkpointing_steps = args.checkpointing_steps
        self.resume_from_checkpoint = args.resume_from_checkpoint
        self.num_train_epochs = args.num_train_epochs
        self.with_prior_preservation = args.with_prior_preservation
        self.prior_loss_weight = args.prior_loss_weight
        self.sample_batch_size = args.sample_batch_size
        self.prior_generation_precision = args.prior_generation_precision

    def main(self):
        """Train P-LoRA on normal product images for Product Information Binding."""
        training_prompt = f"a {self.product_prompt}"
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
        if self.with_prior_preservation:
            class_images_dir = Path(self.class_data_dir)
            if not class_images_dir.exists():
                class_images_dir.mkdir(parents=True)
            cur_class_images = len(list(class_images_dir.iterdir()))
            if cur_class_images < self.num_class_images:
                has_supported_fp16_accelerator = torch.cuda.is_available() or torch.backends.mps.is_available()
                torch_dtype = torch.float16 if has_supported_fp16_accelerator else torch.float32
                if self.prior_generation_precision == 'fp32':
                    torch_dtype = torch.float32
                elif self.prior_generation_precision == 'fp16':
                    torch_dtype = torch.float16
                elif self.prior_generation_precision == 'bf16':
                    torch_dtype = torch.bfloat16
                pipeline = StableDiffusion3Pipeline.from_pretrained(self.pretrained_model_name_or_path, torch_dtype=torch_dtype, revision=self.revision, variant=self.variant)
                pipeline.set_progress_bar_config(disable=True)
                num_new_images = self.num_class_images - cur_class_images
                logger.info(f'Number of class images to sample: {num_new_images}.')
                sample_dataset = PromptDataset(self.class_prompt, num_new_images)
                sample_dataloader = torch.utils.data.DataLoader(sample_dataset, batch_size=self.sample_batch_size)
                sample_dataloader = accelerator.prepare(sample_dataloader)
                pipeline.to(accelerator.device)
                for example in tqdm(sample_dataloader, desc='Generating class images', disable=not accelerator.is_local_main_process):
                    images = pipeline(example['prompt']).images
                    for (i, image) in enumerate(images):
                        hash_image = insecure_hashlib.sha1(image.tobytes()).hexdigest()
                        image_filename = class_images_dir / f"{example['index'][i] + cur_class_images}-{hash_image}.jpg"
                        image.save(image_filename)
                del pipeline
                free_memory()
        if accelerator.is_main_process:
            if self.output_dir is not None:
                os.makedirs(self.output_dir, exist_ok=True)
        tokenizer_one = CLIPTokenizer.from_pretrained(self.pretrained_model_name_or_path, subfolder='tokenizer', revision=self.revision)
        tokenizer_two = CLIPTokenizer.from_pretrained(self.pretrained_model_name_or_path, subfolder='tokenizer_2', revision=self.revision)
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

        # ----------------------
        # Product LoRA (P-LoRA)
        # ----------------------
        if self.lora_layers is not None:
            target_modules = [layer.strip() for layer in self.lora_layers.split(',')]
        else:
            target_modules = ['attn.add_k_proj', 'attn.add_q_proj', 'attn.add_v_proj', 'attn.to_add_out', 'attn.to_k', 'attn.to_out.0', 'attn.to_q', 'attn.to_v']
        if self.lora_blocks is not None:
            target_blocks = [int(block.strip()) for block in self.lora_blocks.split(',')]
            target_modules = [f'transformer_blocks.{block}.{module}' for block in target_blocks for module in target_modules]
        transformer_lora_config = LoraConfig(r=self.rank, lora_alpha=self.rank, lora_dropout=self.lora_dropout, init_lora_weights='gaussian', target_modules=target_modules)
        transformer.add_adapter(transformer_lora_config)

        def unwrap_model(model):
            model = accelerator.unwrap_model(model)
            model = model._orig_mod if is_compiled_module(model) else model
            return model

        def save_adapter(output_dir):
            """Export the P-LoRA factors in the SD3 adapter checkpoint format."""
            state = get_peft_model_state_dict(unwrap_model(transformer))
            state = {key: value.detach().cpu().contiguous() for key, value in state.items()}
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
            """Restore the checkpoint into the transformer's P-LoRA adapter for resumed training."""
            transformer_ = unwrap_model(transformer)
            models.clear()
            lora_state_dict = StableDiffusion3Pipeline.lora_state_dict(input_dir)
            transformer_state_dict = {f"{k.replace('transformer.', '')}": v for (k, v) in lora_state_dict.items() if k.startswith('transformer.')}
            transformer_state_dict = convert_unet_state_dict_to_peft(transformer_state_dict)
            incompatible_keys = set_peft_model_state_dict(transformer_, transformer_state_dict, adapter_name='default')
            if incompatible_keys is not None:
                unexpected_keys = getattr(incompatible_keys, 'unexpected_keys', None)
                if unexpected_keys:
                    logger.warning(f'Loading adapter weights from state_dict led to unexpected keys not found in the model:  {unexpected_keys}. ')
            if self.mixed_precision == 'fp16':
                models = [transformer_]
                cast_training_params(models)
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
        train_dataset = DeCoProductDataset(instance_data_root=self.instance_data_dir, instance_prompt=training_prompt, class_prompt=self.class_prompt, class_data_root=self.class_data_dir if self.with_prior_preservation else None, class_num=self.num_class_images, size=self.resolution, repeats=self.repeats, center_crop=self.center_crop, random_flip=self.random_flip, max_train_images=self.max_train_images)
        train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=self.train_batch_size, shuffle=True, collate_fn=partial(collate_fn, with_prior_preservation=self.with_prior_preservation), num_workers=self.dataloader_num_workers)
        tokenizers = [tokenizer_one, tokenizer_two, tokenizer_three]
        text_encoders = [text_encoder_one, text_encoder_two, text_encoder_three]

        def compute_text_embeddings(prompt, text_encoders, tokenizers):
            with torch.no_grad():
                (prompt_embeds, pooled_prompt_embeds) = encode_prompt(text_encoders, tokenizers, prompt, self.max_sequence_length)
                prompt_embeds = prompt_embeds.to(accelerator.device)
                pooled_prompt_embeds = pooled_prompt_embeds.to(accelerator.device)
            return (prompt_embeds, pooled_prompt_embeds)
        if not train_dataset.custom_instance_prompts:
            (instance_prompt_hidden_states, instance_pooled_prompt_embeds) = compute_text_embeddings(training_prompt, text_encoders, tokenizers)
        if self.with_prior_preservation:
            (class_prompt_hidden_states, class_pooled_prompt_embeds) = compute_text_embeddings(self.class_prompt, text_encoders, tokenizers)
        if not train_dataset.custom_instance_prompts:
            del tokenizers, text_encoders
            del text_encoder_one, text_encoder_two, text_encoder_three
            free_memory()
        if not train_dataset.custom_instance_prompts:
            prompt_embeds = instance_prompt_hidden_states
            pooled_prompt_embeds = instance_pooled_prompt_embeds
            if self.with_prior_preservation:
                prompt_embeds = torch.cat([prompt_embeds, class_prompt_hidden_states], dim=0)
                pooled_prompt_embeds = torch.cat([pooled_prompt_embeds, class_pooled_prompt_embeds], dim=0)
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
            tracker_name = 'deco-product'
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
            resume_step = global_step % num_update_steps_per_epoch * self.gradient_accumulation_steps if epoch == first_epoch else 0
            epoch_dataloader = accelerator.skip_first_batches(train_dataloader, resume_step) if resume_step else train_dataloader
            for (step, batch) in enumerate(epoch_dataloader):
                with accelerator.accumulate(transformer):
                    # 1. Reuse the cached product prompt, or encode per-image prompts for this batch.
                    prompts = batch['prompts']
                    if train_dataset.custom_instance_prompts:
                        (prompt_embeds, pooled_prompt_embeds) = compute_text_embeddings(prompts, text_encoders, tokenizers)

                    # 2. Sample the clean latent z_0 from the VAE and apply SD3's latent shift and scale.
                    pixel_values = batch['pixel_values'].to(dtype=vae.dtype)
                    model_input = vae.encode(pixel_values).latent_dist.sample()
                    model_input = (model_input - vae_config_shift_factor) * vae_config_scaling_factor
                    model_input = model_input.to(dtype=weight_dtype)

                    # 3. Draw Gaussian noise z_1 and a timestep per image. Its sigma sets the
                    # position on the rectified-flow path: z_t = (1 - sigma) * z_0 + sigma * z_1.
                    noise = torch.randn_like(model_input)
                    bsz = model_input.shape[0]
                    u = compute_density_for_timestep_sampling(weighting_scheme=self.weighting_scheme, batch_size=bsz, logit_mean=self.logit_mean, logit_std=self.logit_std, mode_scale=self.mode_scale)
                    indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
                    timesteps = noise_scheduler_copy.timesteps[indices].to(device=model_input.device)
                    sigmas = get_sigmas(timesteps, n_dim=model_input.ndim, dtype=model_input.dtype)
                    noisy_model_input = (1.0 - sigmas) * model_input + sigmas * noise

                    # 4. Match the prompt embeddings to the batch and predict velocity with P-LoRA.
                    repeats = bsz // prompt_embeds.shape[0]
                    batch_prompt_embeds = prompt_embeds.repeat_interleave(repeats, dim=0)
                    batch_pooled_embeds = pooled_prompt_embeds.repeat_interleave(repeats, dim=0)
                    model_pred = transformer(hidden_states=noisy_model_input, timestep=timesteps, encoder_hidden_states=batch_prompt_embeds, pooled_projections=batch_pooled_embeds, return_dict=False)[0]

                    # 5. Choose the regression target. With preconditioning, z_t - sigma * v_pred
                    # estimates the clean latent z_0. Otherwise, fit the velocity z_1 - z_0 directly.
                    if self.precondition_outputs:
                        model_pred = model_pred * -sigmas + noisy_model_input
                    weighting = compute_loss_weighting_for_sd3(weighting_scheme=self.weighting_scheme, sigmas=sigmas)
                    if self.precondition_outputs:
                        target = model_input
                    else:
                        target = noise - model_input

                    # 6. Compute the weighted product-image MSE. With prior preservation enabled,
                    # the second half of the batch contributes a separate class-image loss.
                    if self.with_prior_preservation:
                        (model_pred, model_pred_prior) = torch.chunk(model_pred, 2, dim=0)
                        (target, target_prior) = torch.chunk(target, 2, dim=0)
                        weighting, prior_weighting = torch.chunk(weighting, 2, dim=0)
                        prior_loss = torch.mean((prior_weighting.float() * (model_pred_prior.float() - target_prior.float()) ** 2).reshape(target_prior.shape[0], -1), 1)
                        prior_loss = prior_loss.mean()
                    loss = torch.mean((weighting.float() * (model_pred.float() - target.float()) ** 2).reshape(target.shape[0], -1), 1)
                    loss = loss.mean()
                    if self.with_prior_preservation:
                        loss = loss + self.prior_loss_weight * prior_loss

                    # 7. Accumulate P-LoRA gradients. At the update boundary, clip and apply them.
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(transformer_lora_parameters, self.max_grad_norm)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                # 8. Count synchronized training steps for progress and checkpoint intervals.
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
                logs = {'loss': loss.detach().item(), 'lr': lr_scheduler.get_last_lr()[0]}
                progress_bar.set_postfix(**logs)
                accelerator.log(logs, step=global_step)
                if global_step >= self.max_train_steps:
                    break
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            save_adapter(self.output_dir)
            if self.validation_prompt and self.num_validation_images > 0:
                pipeline = StableDiffusion3Pipeline.from_pretrained(self.pretrained_model_name_or_path, revision=self.revision, variant=self.variant, torch_dtype=weight_dtype)
                pipeline.load_lora_weights(self.output_dir)
                pipeline_args = {'prompt': self.validation_prompt}
                log_validation(pipeline=pipeline, args=self, accelerator=accelerator, pipeline_args=pipeline_args, epoch=first_epoch, is_final_validation=True, torch_dtype=weight_dtype)
        accelerator.end_training()
