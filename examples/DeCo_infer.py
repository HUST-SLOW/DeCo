"""Zero-shot inference with a source A-LoRA and a target P-LoRA."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.checkpoint import resolve_lora, validate_weight_identity
from utils.load_config import (
    TARGET_DATASETS, json_arguments, load_yaml, project_path,
    read_anomaly_training_prompts, read_product_prompt,
)


def get_args_infer(argv=None):
    parser = argparse.ArgumentParser(description="Generate target-product anomalies from a reference product.")
    parser.add_argument("--config", default="configs/deco.yaml")
    parser.add_argument("--source_dataset", default="mvtec", choices=["mvtec"])
    parser.add_argument("--source_product", required=True)
    parser.add_argument("--target_dataset", default="mvtec", choices=TARGET_DATASETS)
    parser.add_argument("--target_product", required=True)
    # Each inference task pairs the target P-LoRA with the source A-LoRA.
    parser.add_argument("--product_lora_path", required=True)
    parser.add_argument("--anomaly_lora_path", required=True)
    parser.add_argument("--ref_data_dir", required=True, help="Prepared image/mask directory containing manifest.json")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--total_infer_num", type=int, default=None,
                        help="Total images for this source-to-target task; omitted means once per input pair")
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true", help="Print resolved settings without loading data or GPU libraries")
    parser.epilog = "Batch size, SD3 path, sampler and PCC settings are loaded from the inference section of --config."
    return parser.parse_args(argv)


def load_args(cfg, args):
    """Select source anomaly words and target product wording for the Hybrid Text Prompt."""
    if args.source_dataset != "mvtec":
        raise ValueError("source_dataset must be mvtec")
    cfg_inf = cfg["inference"]
    # Image resolution and batch size.
    args.resolution = cfg_inf["datasets"]["resolution"]
    args.batch_size = cfg_inf["datasets"]["batch_size"]
    # SD3 sampler and Product Compatibility Correction.
    args.model_path = str(project_path(cfg_inf["models"]["pretrained_model_name_or_path"]))
    args.num_inference_steps = cfg_inf["models"]["num_inference_steps"]
    args.guidance_scale = cfg_inf["models"]["guidance_scale"]
    args.pcc_scale = cfg_inf["models"]["pcc_scale"]
    args.pcc_steps = cfg_inf["models"]["pcc_steps"]
    args.device = cfg_inf["device"]
    # Within a dataset, the reference and target must be different products.
    if (args.source_dataset, args.source_product) == (args.target_dataset, args.target_product):
        raise ValueError("Source and target must be different products within the same dataset")
    source = read_product_prompt(args.source_dataset, args.source_product)
    target = read_product_prompt(args.target_dataset, args.target_product)
    if not source["anomalies"]:
        raise ValueError("The source product has no registered anomaly prompts")
    args.anomaly_prompts = source["anomalies"]
    args.training_anomaly_prompts = read_anomaly_training_prompts(args.source_dataset, args.source_product)
    args.source_product_prompt = source["prompt"]
    args.product_prompt = target["prompt"]
    args.pairs_dir = str(project_path(args.ref_data_dir))
    args.num_images = args.total_infer_num
    args.seed = args.seed_start
    for name in ("config", "ref_data_dir", "output_dir", "product_lora_path", "anomaly_lora_path"):
        setattr(args, name, str(project_path(getattr(args, name))))
    if args.resolution <= 0 or args.resolution % 16:
        raise ValueError("resolution must be a positive multiple of 16")
    if args.batch_size < 1 or args.num_inference_steps < 1 or (args.num_images is not None and args.num_images < 1):
        raise ValueError("batch_size, num_inference_steps and total_infer_num must be positive")
    if not 0 <= args.pcc_steps <= args.num_inference_steps:
        raise ValueError("pcc_steps must lie between zero and num_inference_steps")
    return args


def main(argv=None):
    """Run zero-shot inference with the source A-LoRA and the target P-LoRA."""
    args = get_args_infer(argv)
    cfg = load_yaml(args.config)
    args = load_args(cfg, args)
    if args.dry_run:
        print(json.dumps(json_arguments(args), ensure_ascii=False, indent=2))
        return args
    args.product_lora_path = str(resolve_lora(args.product_lora_path))
    args.anomaly_lora_path = str(resolve_lora(args.anomaly_lora_path))
    validate_weight_identity(args.product_lora_path, args.target_dataset, args.target_product, args.product_prompt)
    validate_weight_identity(args.anomaly_lora_path, args.source_dataset, args.source_product,
                             args.source_product_prompt, args.training_anomaly_prompts)
    from models.deco_infer import DeCoInfer
    model = DeCoInfer(args)
    return model.main()


if __name__ == "__main__":
    main()
