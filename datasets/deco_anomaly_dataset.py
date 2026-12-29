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

"""Local anomaly images and their ground-truth masks for the A-LoRA training stage."""

import random
from pathlib import Path

import torch
from PIL import Image
from PIL.ImageOps import exif_transpose
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

class DeCoAnomalyDataset(Dataset):
    """Load source-product anomalies for the joint DR-Flow / PI-Flow objective."""

    def __init__(self, instance_data_root, instance_prompt, mask_root,
                 product_prompt, anomaly_prompts, size=1024, repeats=1,
                 center_crop=False, random_flip=False):
        if repeats < 1:
            raise ValueError("repeats must be positive")
        self.instance_data_root = Path(instance_data_root)
        self.mask_root = Path(mask_root)
        self.instance_prompt = instance_prompt
        self.product_prompt = product_prompt
        self.custom_instance_prompts = True
        if not self.instance_data_root.is_dir() or not self.mask_root.is_dir():
            raise ValueError("Anomaly image and ground-truth directories must both exist")
        if not product_prompt or not isinstance(anomaly_prompts, dict):
            raise ValueError("Explicit product_prompt and anomaly_prompts are required")
        self.pixel_values = []
        self.mask_values = []
        self.defect_prompts = []
        resize = transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR)
        normalize = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
        horizontal_flip = transforms.RandomHorizontalFlip(p=1.0)
        vertical_flip = transforms.RandomVerticalFlip(p=1.0)
        folders = sorted((p for p in self.instance_data_root.iterdir()
                          if p.is_dir() and p.name != "good"),
                         key=lambda path: path.name.lower())
        for folder in folders:
            defect_prompt = anomaly_prompts.get(folder.name)
            if not isinstance(defect_prompt, str) or not defect_prompt.strip():
                raise ValueError(f"Missing anomaly prompt for directory {folder.name!r}")
            for path, mask_path in self._source_pairs(folder):
                with Image.open(path) as image_source, Image.open(mask_path) as mask_source:
                    image_source = exif_transpose(image_source)
                    if image_source.mode != "RGB":
                        image_source = image_source.convert("RGB")
                    mask_source = exif_transpose(mask_source)
                    if image_source.size != mask_source.size:
                        raise ValueError(f"Image/mask dimensions differ: {path} and {mask_path}")
                    for _ in range(repeats):
                        image = resize(image_source)
                        # Preserve the released A trainer's native GT mask size
                        # and mode. Only the image is resized/cropped here; the
                        # loss resizes the mask directly to latent resolution.
                        # This is separate from inference mask preparation.
                        mask = mask_source
                        if random_flip and random.random() < 0.5:
                            # Even p=1 transforms consume a Torch RNG draw per
                            # call. Keep both calls to match the original stream.
                            flip = horizontal_flip if random.random() < 0.5 else vertical_flip
                            image, mask = flip(image), flip(mask)
                        if center_crop:
                            image = TF.center_crop(image, [size, size])
                        else:
                            top, left, height, width = transforms.RandomCrop.get_params(image, (size, size))
                            image = TF.crop(image, top, left, height, width)
                        self.pixel_values.append(normalize(image))
                        self.mask_values.append(TF.to_tensor(mask))
                        self.defect_prompts.append(defect_prompt.strip())
        if not self.pixel_values:
            raise ValueError(f"No anomaly images found in {instance_data_root}")

    def _source_pairs(self, folder):
        """Keep the original A trainer's sample count, order and mask selection.

        The source counts directory entries, then opens 000.png, 001.png, ...
        with their *_mask.png files. Do not silently filter extra entries or
        substitute a different mask: either can change the training samples.
        """
        count = len(list(folder.iterdir()))
        for index in range(count):
            stem = f"{index:03}"
            yield folder / f"{stem}.png", self.mask_root / folder.name / f"{stem}_mask.png"

    def __len__(self):
        return len(self.pixel_values)

    def __getitem__(self, index):
        """Return the source image, its anomaly mask and the three A-LoRA training prompts.

        DR-Flow uses "a <anomaly> on <product>". PI-Flow uses "a <product>"
        for the P-LoRA branch and "a <anomaly>" for the A-LoRA branch.
        """
        defect = self.defect_prompts[index]
        return {
            "instance_images": self.pixel_values[index],
            "mask": self.mask_values[index],
            "instance_prompt": f"a {defect} on {self.product_prompt}",
            "product_prompt": f"a {self.product_prompt}",
            "anomaly_prompt": f"a {defect}",
        }


def collate_fn(examples):
    return {
        "pixel_values": torch.stack([e["instance_images"] for e in examples]).contiguous().float(),
        "mask": torch.cat([e["mask"] for e in examples], dim=0),
        "instance_prompt": [e["instance_prompt"] for e in examples],
        "product_prompt": [e["product_prompt"] for e in examples],
        "anomaly_prompt": [e["anomaly_prompt"] for e in examples],
    }
