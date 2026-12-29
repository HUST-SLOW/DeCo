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

"""Local normal-product images for the P-LoRA training stage."""

import random
from pathlib import Path

import torch
from PIL import Image
from PIL.ImageOps import exif_transpose
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms.functional import crop

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def image_files(directory):
    """Sort numeric stems by value, followed by other filenames in case-insensitive order."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Image directory does not exist: {directory}")
    paths = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(paths, key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.name.lower()))


class DeCoProductDataset(Dataset):
    """Normal product images and prompts for Product Information Binding (P-LoRA)."""

    def __init__(self, instance_data_root, instance_prompt, class_prompt=None,
                 class_data_root=None, class_num=None, size=1024, repeats=1,
                 center_crop=False, random_flip=False, max_train_images=0):
        if repeats < 1:
            raise ValueError("repeats must be positive")
        paths = image_files(instance_data_root)
        if max_train_images > 0:
            paths = paths[:max_train_images]
        if not paths:
            raise ValueError(f"No training images found in {instance_data_root}")
        self.instance_prompt = instance_prompt
        self.custom_instance_prompts = None
        self.class_prompt = class_prompt
        self.pixel_values = []
        resize = transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR)
        normalize = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
        for path in paths:
            with Image.open(path) as source:
                source = exif_transpose(source).convert("RGB")
                for _ in range(repeats):
                    image = resize(source)
                    if random_flip and random.random() < 0.5:
                        image = transforms.functional.hflip(image)
                    if center_crop:
                        image = transforms.functional.center_crop(image, [size, size])
                    else:
                        top, left, height, width = transforms.RandomCrop.get_params(image, (size, size))
                        image = crop(image, top, left, height, width)
                    self.pixel_values.append(normalize(image))
        self.num_instance_images = len(self.pixel_values)
        self._length = self.num_instance_images
        self.class_images_path = []
        if class_data_root is not None:
            self.class_images_path = image_files(class_data_root)
            if class_num is not None:
                self.class_images_path = self.class_images_path[:class_num]
            if not self.class_images_path:
                raise ValueError(f"No prior-preservation images found in {class_data_root}")
            self._length = max(self._length, len(self.class_images_path))
        self.image_transforms = transforms.Compose([
            resize,
            transforms.CenterCrop(size) if center_crop else transforms.RandomCrop(size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        example = {
            "instance_images": self.pixel_values[index % self.num_instance_images],
            "instance_prompt": self.instance_prompt,
        }
        if self.class_images_path:
            with Image.open(self.class_images_path[index % len(self.class_images_path)]) as image:
                example["class_images"] = self.image_transforms(exif_transpose(image).convert("RGB"))
            example["class_prompt"] = self.class_prompt
        return example


def collate_fn(examples, with_prior_preservation=False):
    """Batch P-LoRA examples first, followed by class examples when prior preservation is enabled."""
    images = [example["instance_images"] for example in examples]
    prompts = [example["instance_prompt"] for example in examples]
    if with_prior_preservation:
        images += [example["class_images"] for example in examples]
        prompts += [example["class_prompt"] for example in examples]
    return {"pixel_values": torch.stack(images).contiguous().float(), "prompts": prompts}


class PromptDataset(Dataset):
    """Prompts used by the optional prior-image generation step."""

    def __init__(self, prompt, num_samples):
        self.prompt = prompt
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        return {"prompt": self.prompt, "index": index}
