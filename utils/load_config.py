"""YAML and prompt readers used explicitly by the DeCo example entrypoints."""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIRS = {"mvtec": "mvtec_anomaly_detection", "visa": "visa"}
TARGET_DATASETS = tuple(DATASET_DIRS)


def project_path(value):
    """Resolve experiment paths relative to this checkout, not the caller's cwd."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_yaml(config_path):
    import yaml

    with project_path(config_path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("The configuration must be a YAML mapping")
    return config


def read_prompt_catalog(dataset):
    if dataset not in TARGET_DATASETS:
        raise ValueError("Unknown dataset: {}".format(dataset))
    path = PROJECT_ROOT / "configs" / "prompts" / (dataset + ".json")
    with path.open(encoding="utf-8") as handle:
        catalog = json.load(handle)
    if catalog.get("schema_version") != 1 or catalog.get("dataset") != dataset:
        raise ValueError("Invalid prompt catalog: {}".format(path))
    return catalog


def read_product_prompt(dataset, product):
    products = read_prompt_catalog(dataset)["products"]
    if product not in products:
        raise ValueError("Unknown product {!r} in {}".format(product, dataset))
    entry = products[product]
    if not isinstance(entry.get("prompt"), str) or not entry["prompt"].strip():
        raise ValueError("Product prompt must be a nonempty string")
    anomalies = entry.get("anomalies")
    if not isinstance(anomalies, dict) or any(not isinstance(value, str) or not value.strip() for value in anomalies.values()):
        raise ValueError("Anomaly prompts must explicitly map directory names to words")
    training = entry.get("training_anomalies", anomalies)
    if (not isinstance(training, dict) or set(training) != set(anomalies)
            or any(not isinstance(value, str) or not value.strip() for value in training.values())):
        raise ValueError("Training anomaly prompts must map the same directories to nonempty words")
    return entry


def read_anomaly_training_prompts(dataset, product):
    """Use the original A trainer's words, which differ from inference in three products."""
    entry = read_product_prompt(dataset, product)
    return dict(entry.get("training_anomalies", entry["anomalies"]))


def json_arguments(args):
    return {key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items() if key not in {"hub_token", "token", "password"}}
