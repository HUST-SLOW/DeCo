"""Inference with Product Compatibility Correction for MVTec AD and VisA."""

from collections import defaultdict
from pathlib import Path

from datasets.deco_infer_dataset import DeCoInferenceDataset
from utils.data_io import option, prepare_output, write_json
from utils.load_config import TARGET_DATASETS


def _normal_prompt(value):
    """Format a normal-product prompt, e.g. `a carpet`."""
    if value is None:
        raise ValueError("Product prompts must not be empty")
    value = str(value).strip()
    if not value:
        raise ValueError("Product prompts must not be empty")
    return value if value.startswith(("a ", "an ")) else f"a {value}"


class DeCoInfer:
    def __init__(self, args):
        self.args = args

    def main(self):
        """Generate target-product images with the source A-LoRA and target P-LoRA."""
        args = self.args
        if option(args, "source_dataset") != "mvtec":
            raise ValueError("source_dataset must be mvtec")
        if option(args, "target_dataset") not in TARGET_DATASETS:
            raise ValueError("target_dataset must be mvtec or visa")
        resolution = int(option(args, "resolution", 1024))
        if resolution <= 0 or resolution % 16:
            raise ValueError("resolution must be a positive multiple of 16")
        batch_size = int(option(args, "batch_size", 1))
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        anomaly_prompts = option(args, "anomaly_prompts")
        if not isinstance(anomaly_prompts, dict) or not anomaly_prompts:
            raise ValueError("anomaly_prompts must map anomaly directory names to anomaly words")
        dataset = DeCoInferenceDataset(option(args, "pairs_dir"), resolution, anomaly_prompts)
        pair_metadata = dataset.manifest.get("metadata", {})
        for field in ("target_dataset", "target_product", "source_dataset", "source_product"):
            expected = option(args, field)
            actual = pair_metadata.get(field)
            if not expected or not actual:
                raise ValueError(f"Both inference arguments and pair manifest metadata must specify {field}")
            if str(expected) != str(actual):
                raise ValueError(f"Pair manifest {field} mismatch: expected {expected!r}, found {actual!r}")
        if (pair_metadata["source_dataset"].casefold(), pair_metadata["source_product"].casefold()) == (
                pair_metadata["target_dataset"].casefold(), pair_metadata["target_product"].casefold()):
            raise ValueError("Zero-shot inference cannot use the same product in the same dataset as source and target")
        requested = option(args, "num_images")
        count = len(dataset) if requested is None else int(requested)
        if count <= 0:
            raise ValueError("num_images must be positive or None")
        product_prompt = _normal_prompt(option(args, "product_prompt", ""))
        source_product_prompt = _normal_prompt(option(args, "source_product_prompt", ""))
        product_words = product_prompt.split(" ", 1)[1]
        output = Path(option(args, "output_dir")).resolve()
        if output == dataset.root or output in dataset.root.parents or dataset.root in output.parents:
            raise ValueError("Input pairs and inference output must be separate, non-nested directories")
        output = prepare_output(output, option(args, "overwrite", False))
        device = option(args, "device", "cuda:0")
        seed = int(option(args, "seed", 42))
        steps = int(option(args, "num_inference_steps", 25))
        guidance = float(option(args, "guidance_scale", 5.0))
        pcc_scale = float(option(args, "pcc_scale", 2.0))
        pcc_steps = int(option(args, "pcc_steps", 4))
        if steps <= 0 or not 0 <= pcc_steps <= steps:
            raise ValueError("num_inference_steps must be positive and pcc_steps must lie between 0 and num_inference_steps")

        # Load SD3 after checking the pair manifest and sampling settings.
        import torch
        from torchvision.transforms.functional import pil_to_tensor
        from models.modules._deco_pipeline import DeCoPipeline
        from models.modules._lora_io import (
            inject_lora_weights_into_transformer_for_inference,
            set_inference_route,
        )

        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        pipe = DeCoPipeline.from_pretrained(
            option(args, "model_path"), torch_dtype=dtype,
        ).to(device)

        # SD3 with hybrid LoRA injection
        pipe.transformer = inject_lora_weights_into_transformer_for_inference(
            pipe.transformer, option(args, "anomaly_lora_path"), option(args, "product_lora_path"), 1.0)
        set_inference_route(pipe.transformer, type="merge")
        metadata = dict(dataset.manifest.get("metadata", {}))
        metadata.update(model_path=str(option(args, "model_path")),
                        product_lora_path=str(option(args, "product_lora_path")),
                        anomaly_lora_path=str(option(args, "anomaly_lora_path")),
                        pairs_manifest=str(dataset.root / "manifest.json"),
                        seed=seed, resolution=resolution, num_inference_steps=steps,
                        guidance_scale=guidance, pcc_scale=pcc_scale, pcc_steps=pcc_steps,
                        product_prompt=product_prompt, source_product_prompt=source_product_prompt,
                        anomaly_prompts=anomaly_prompts, requested_images=count,
                        pair_sampling_strategy="manifest_order_cycle",
                        image_count_policy="once_per_prepared_pair" if requested is None else "explicit_task_total",
                        available_pairs=len(dataset))
        manifest = {"schema_version": 1, "kind": "generated_pairs", "complete": False,
                    "metadata": metadata, "samples": []}
        write_json(output / "manifest.json", manifest)
        counters = defaultdict(int)
        with torch.inference_mode():
            for start in range(0, count, batch_size):
                batch_indices = [index % len(dataset) for index in range(start, min(start + batch_size, count))]
                items = [dataset[index] for index in batch_indices]
                # Hybrid Text Prompt
                prompts = [f"a {anomaly_prompts[item['anomaly']]} on {product_words}" for item in items]
                images = torch.stack([pil_to_tensor(item["image"]).float().div(127.5).sub(1) for item in items]).to(device=device, dtype=dtype)
                masks = torch.stack([pil_to_tensor(item["mask"]).float().div(255) for item in items]).to(device=device, dtype=dtype)
                # Each image has its own diffusion noise seed. The VAE uses the global RNG.
                seeds = [seed + start + i for i in range(len(items))]
                generators = [torch.Generator(device=device).manual_seed(value) for value in seeds]
                generated = pipe(prompt=prompts, negative_prompt=[product_prompt] * len(items),
                                 negative_prompt2=[source_product_prompt] * len(items),
                                 generator=generators, height=resolution, width=resolution,
                                 ref_sample=images, ref_mask=masks, num_inference_steps=steps,
                                 guidance_scale=guidance, pcc_scale=pcc_scale, pcc_steps=pcc_steps,
                                 max_sequence_length=77).images
                if len(generated) != len(items):
                    raise RuntimeError("Pipeline returned a different number of images than paired inputs")
                for pair_index, item, image, item_seed, prompt in zip(batch_indices, items, generated, seeds, prompts):
                    anomaly = item["anomaly"]
                    sample_id = f"{counters[anomaly]:03d}"
                    paths = {field: (Path(anomaly) / directory / f"{sample_id}.png").as_posix()
                             for field, directory in (("image", "image"), ("mask", "mask"), ("ori_image", "ori_image"))}
                    for relative in paths.values():
                        (output / relative).parent.mkdir(parents=True, exist_ok=True)
                    image.save(output / paths["image"])
                    # The exported mask is the pixel-space input. Blending uses its latent-grid version.
                    item["mask"].save(output / paths["mask"])
                    item["image"].save(output / paths["ori_image"])
                    manifest["samples"].append({"id": sample_id, "anomaly": anomaly, **paths,
                                                "seed": item_seed, "prompt": prompt,
                                                "input_pair_id": item["id"],
                                                "input_pair_anomaly": item["anomaly"],
                                                "input_pair_index": pair_index,
                                                "input_pair": item["record"]})
                    counters[anomaly] += 1
                write_json(output / "manifest.json", manifest)
        manifest["complete"] = True
        write_json(output / "manifest.json", manifest)
        return manifest
