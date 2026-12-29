"""Resolve adapters and prepare training inputs/run records without loading torch."""
import json
from pathlib import Path

from utils.load_config import json_arguments, project_path


def resolve_lora(path):
    """Accept an explicit weights file, a trained adapter directory or its checkpoint."""
    path = project_path(path)
    if path.is_file():
        if path.suffix != ".safetensors":
            raise ValueError("LoRA weights must be a .safetensors file")
        return path
    name = "pytorch_lora_weights.safetensors"
    candidates = [path / name, path / "checkpoint" / name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Expected {name} in {path} or its checkpoint directory. "
                            "For other layouts, pass the .safetensors file directly.")


def validate_weight_identity(weight_path, dataset, product, prompt, anomalies=None):
    """Legacy weights without a sidecar remain accepted; present metadata must match."""
    weight_path = Path(weight_path).resolve()
    directories = [weight_path.parent]
    if weight_path.parent.name == "checkpoint":
        directories.append(weight_path.parent.parent)
    sidecar = next((directory / "prompt_map.json" for directory in directories
                    if (directory / "prompt_map.json").is_file()), None)
    if sidecar is None:
        return False
    with sidecar.open(encoding="utf-8") as handle:
        recorded = json.load(handle)
    expected = {"dataset": dataset, "product": product, "prompt": prompt}
    if anomalies is not None:
        expected["anomalies"] = anomalies
    for key, value in expected.items():
        if recorded.get(key) != value:
            raise ValueError("Weight metadata mismatch for {} in {}: expected {!r}, found {!r}".format(
                key, sidecar, value, recorded.get(key)))
    return True


def prepare_training(args):
    for name in ("pretrained_model_name_or_path", "instance_data_dir"):
        if not Path(getattr(args, name)).is_dir():
            raise FileNotFoundError("{} not found: {}".format(name, getattr(args, name)))
    anomalies = getattr(args, "anomaly_prompts", None)
    if anomalies is not None:
        if not Path(args.mask_dir).is_dir():
            raise FileNotFoundError(args.mask_dir)
        args.product_lora_path = str(resolve_lora(args.product_lora_path))
        validate_weight_identity(args.product_lora_path, args.dataset, args.product, args.product_prompt)
        folders = {path.name for path in Path(args.instance_data_dir).iterdir()
                   if path.is_dir() and path.name != "good" and not path.name.startswith(".")}
        if folders != set(anomalies):
            raise ValueError("Anomaly folders must match the prompt catalog; missing: {}; unregistered: {}".format(
                sorted(set(anomalies) - folders), sorted(folders - set(anomalies))))
    output = Path(args.output_dir)
    if args.resume_from_checkpoint:
        resume_dir = output / "checkpoint" if args.resume_from_checkpoint == "latest" else Path(args.resume_from_checkpoint)
        if not resume_dir.is_dir():
            raise FileNotFoundError("Training checkpoint not found: {}".format(resume_dir))
        for filename in ("pytorch_lora_weights.safetensors", "training_state.json"):
            if not (resume_dir / filename).is_file():
                raise FileNotFoundError("Training checkpoint is missing {}: {}".format(filename, resume_dir))
        with (resume_dir / "training_state.json").open(encoding="utf-8") as handle:
            state = json.load(handle)
        global_step = state.get("global_step") if isinstance(state, dict) else None
        if type(global_step) is not int or global_step < 0:
            raise ValueError("Training checkpoint must contain a nonnegative integer global_step: {}".format(resume_dir))
        for directory in (output, resume_dir):
            validate_weight_identity(directory / "pytorch_lora_weights.safetensors", args.dataset,
                                     args.product, args.product_prompt, anomalies)
    if (output / "pytorch_lora_weights.safetensors").exists() and not args.overwrite and not args.resume_from_checkpoint:
        raise FileExistsError("Weights already exist at {}; select another output, resume or use --overwrite".format(output))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(json_arguments(args), handle, ensure_ascii=False, indent=2)
    catalog = {"dataset": args.dataset, "product": args.product,
               "prompt": args.product_prompt, "anomalies": anomalies or {}}
    with (output / "prompt_map.json").open("w", encoding="utf-8") as handle:
        json.dump(catalog, handle, ensure_ascii=False, indent=2)
