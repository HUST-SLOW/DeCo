"""Prepare anomaly-mask/normal-image pairs for all supported datasets."""

import argparse
import json
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.data_io import image_files, option, prepare_output, safe_component, write_json
from utils.load_config import DATASET_DIRS, TARGET_DATASETS, project_path

DEFAULT_RESOLUTION = 1024
DEFAULT_SEED = 42
DEFAULT_MAX_SKIP = 10


def _normal_foreground_pairs(normal_dir, foreground_dir):
    normals = {}
    for path in image_files(normal_dir):
        if path.stem in normals:
            raise ValueError(f"Duplicate normal-image stem: {path.stem}")
        normals[path.stem] = path
    foregrounds = {}
    for path in image_files(foreground_dir):
        # An exact filename stem takes precedence over the optional '_mask' suffix.
        stem = path.stem
        if stem not in normals and stem.endswith("_mask"):
            stem = stem[:-5]
        if stem not in normals:
            raise ValueError(f"Foreground has no matching normal image: {path.name}")
        if stem in foregrounds:
            raise ValueError(f"Duplicate foreground for normal image: {stem}")
        foregrounds[stem] = path
    if not foregrounds:
        raise ValueError("No matched normal images and foreground masks were found.")
    return [(normals[stem], foregrounds[stem]) for stem in sorted(foregrounds)]


def prepare_masks(args):
    """Write two-mask unions intersected with product foregrounds.

    ``target_data_dir`` points directly at ``train/good``; ``source_mask_dir``
    points at the source product's ``ground_truth`` directory. ``output_dir``
    already includes target dataset/product and source dataset/product.
    Returns the complete manifest, also written to ``output_dir/manifest.json``.
    """
    from PIL import Image, ImageChops

    metadata = {name: safe_component(option(args, name), name) for name in
                ("target_dataset", "target_product", "source_dataset", "source_product")}
    if metadata["source_dataset"] != "mvtec":
        raise ValueError("source_dataset must be mvtec")
    if metadata["target_dataset"] not in TARGET_DATASETS:
        raise ValueError("target_dataset must be mvtec or visa")
    if (metadata["target_dataset"].casefold(), metadata["target_product"].casefold()) == (
            metadata["source_dataset"].casefold(), metadata["source_product"].casefold()):
        raise ValueError("Zero-shot preparation requires a source product different from the target product within the same dataset.")
    resolution = int(option(args, "resolution", DEFAULT_RESOLUTION))
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    max_skip = int(option(args, "max_skip", DEFAULT_MAX_SKIP))
    if max_skip <= 0:
        raise ValueError("max_skip must be positive")
    seed = int(option(args, "seed", DEFAULT_SEED))
    rng = random.Random(seed)
    normal_dir = Path(option(args, "target_data_dir"))
    foreground_dir = Path(option(args, "foreground_dir"))
    source_root = Path(option(args, "source_mask_dir"))
    normal_pairs = _normal_foreground_pairs(normal_dir, foreground_dir)
    if not source_root.is_dir():
        raise FileNotFoundError(f"Source ground-truth directory does not exist: {source_root}")
    anomaly_masks = {safe_component(p.name, "anomaly"): image_files(p)
                     for p in sorted(source_root.iterdir()) if p.is_dir() and p.name != "good"}
    anomaly_masks = {name: paths for name, paths in anomaly_masks.items() if paths}
    if not anomaly_masks:
        raise ValueError(f"No anomaly mask files found beneath {source_root}")
    output = prepare_output(option(args, "output_dir"), option(args, "overwrite", False))
    size = (resolution, resolution)

    def binary(path):
        with Image.open(path) as source:
            return source.convert("L").resize(size, Image.Resampling.NEAREST).point(lambda value: 255 if value > 0 else 0)

    records = []
    rejected = []
    metadata.update(seed=seed, resolution=resolution, max_skip=max_skip,
                    mask_strategy="same_anomaly_union_intersect_foreground",
                    mask_sampling_strategy="first_mask_in_order_second_seeded_random_distinct",
                    foreground_selection_strategy="forward_only_no_wrap_per_anomaly",
                    trials_per_anomaly={name: len(paths) for name, paths in anomaly_masks.items()},
                    single_mask_fallback="reuse_the_only_mask_twice",
                    single_mask_fallback_anomalies=[name for name, paths in anomaly_masks.items() if len(paths) == 1])
    manifest = {"schema_version": 1, "kind": "prepared_pairs", "complete": False,
                "metadata": metadata, "samples": records, "rejected": rejected}
    # Invalidate an older completed manifest before replacing any of its images.
    write_json(output / "manifest.json", manifest)
    for anomaly, masks in anomaly_masks.items():
        fg_idx = 0
        accepted = 0
        for first_index, first in enumerate(masks):
            other_indices = [index for index in range(len(masks)) if index != first_index]
            second = masks[rng.choice(other_indices)] if other_indices else first
            union = ImageChops.lighter(binary(first), binary(second))
            selected = None
            tries = 0
            # Preserve the original forward-only cursor, with explicit stem pairs.
            while fg_idx < len(normal_pairs) and tries < max_skip:
                normal_path, foreground_path = normal_pairs[fg_idx]
                intersection = ImageChops.multiply(union, binary(foreground_path))
                fg_idx += 1
                if intersection.getbbox() is not None:
                    selected = normal_path, foreground_path, intersection
                    break
                tries += 1
            if selected is None:
                rejected.append({"anomaly": anomaly, "source_masks": [first.name, second.name],
                                 "reason": "max_skip reached" if tries >= max_skip else "Foreground list exhausted",
                                 "failed_foregrounds": tries})
                continue
            normal_path, foreground_path, intersection = selected
            sample_id = f"{accepted:03d}"
            image_relative = Path(anomaly) / "images" / f"{sample_id}.png"
            mask_relative = Path(anomaly) / "masks" / f"{sample_id}.png"
            (output / image_relative).parent.mkdir(parents=True, exist_ok=True)
            (output / mask_relative).parent.mkdir(parents=True, exist_ok=True)
            with Image.open(normal_path) as source:
                source.convert("RGB").resize(size, Image.Resampling.BILINEAR).save(output / image_relative)
            intersection.save(output / mask_relative)
            records.append({"id": sample_id, "anomaly": anomaly,
                            "image": image_relative.as_posix(), "mask": mask_relative.as_posix(),
                            "normal_image": str(normal_path.resolve()),
                            "foreground_mask": str(foreground_path.resolve()),
                            "source_masks": [str(first.resolve()), str(second.resolve())],
                            "single_mask_fallback": len(masks) == 1})
            accepted += 1
    manifest["complete"] = bool(records)
    write_json(output / "manifest.json", manifest)
    if not records:
        raise ValueError(f"No nonempty mask pairs were produced; see {output / 'manifest.json'} for rejected masks.")
    return manifest


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="For batch preparation, use --all [mvtec|visa|all].")
    parser.add_argument("--target_data_dir", required=True, help="Target product's normal image directory (train/good)")
    parser.add_argument("--foreground_dir", required=True, help="Target foreground masks paired to normal images by stem")
    parser.add_argument("--source_mask_dir", required=True, help="Reference product's ground_truth directory, containing anomaly subdirectories")
    parser.add_argument("--output_dir", required=True, help="Destination at target dataset/product/source dataset/product level")
    parser.add_argument("--target_dataset", choices=TARGET_DATASETS, required=True)
    parser.add_argument("--source_dataset", choices=("mvtec",), required=True)
    for field in ("target_product", "source_product"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max_skip", type=int, default=DEFAULT_MAX_SKIP,
                        help="Maximum non-overlapping foregrounds skipped per first mask; the cursor never wraps")
    parser.add_argument("--overwrite", action="store_true", help="Permit replacing files in an existing output directory")
    parser.add_argument("--dry_run", action="store_true", help="Print arguments without reading images or writing outputs")
    args = parser.parse_args(argv)
    if args.resolution <= 0:
        parser.error("resolution must be positive")
    if args.max_skip <= 0:
        parser.error("max_skip must be positive")
    for field in ("target_dataset", "target_product", "source_dataset", "source_product"):
        try:
            safe_component(getattr(args, field), field)
        except ValueError as error:
            parser.error(str(error))
    if (args.target_dataset.casefold(), args.target_product.casefold()) == (
            args.source_dataset.casefold(), args.source_product.casefold()):
        parser.error("Zero-shot preparation requires different source and target products within the same dataset")
    for field in ("target_data_dir", "foreground_dir", "source_mask_dir", "output_dir"):
        setattr(args, field, str(Path(getattr(args, field)).expanduser().resolve()))
    return args


def prepare_all(argv):
    from datasets.deco_infer_dataset import DeCoInferenceDataset
    from utils.generate_infer_sh import build_jobs

    parser = argparse.ArgumentParser(prog="prepare_masks.py --all", description="Prepare all source-to-target pairs.")
    parser.add_argument("dataset", nargs="?", default="mvtec", choices=(*TARGET_DATASETS, "all"))
    parser.add_argument("--data_root", default="data", help="Parent of mvtec_anomaly_detection and visa")
    parser.add_argument("--foreground_root", default="data/foreground", help="Parent of dataset foreground folders")
    parser.add_argument("--output_root", default="outputs/prepared_masks")
    parser.add_argument("--dry_run", action="store_true", help="List pairs without reading images or writing files")
    args = parser.parse_args(argv)
    data = project_path(args.data_root)
    foregrounds = project_path(args.foreground_root)
    out = project_path(args.output_root)
    settings = dict(resolution=DEFAULT_RESOLUTION, seed=DEFAULT_SEED, max_skip=DEFAULT_MAX_SKIP)
    datasets = TARGET_DATASETS if args.dataset == "all" else (args.dataset,)
    for dataset in datasets:
        jobs = build_jobs(target_dataset=dataset)
        print(f"MVTec -> {dataset}: {len(jobs)} product pairs", flush=True)
        target_data = data / DATASET_DIRS[dataset]
        for index, job in enumerate(jobs, 1):
            source, target = job["source_product"], job["target_product"]
            destination = out / dataset / target / "mvtec" / source
            label = f"[{index}/{len(jobs)}] mvtec/{source} -> {dataset}/{target}"
            if args.dry_run:
                print(label)
                continue
            identity = {key: job[key] for key in ("source_dataset", "source_product", "target_dataset", "target_product")}
            options = {**identity, **settings}
            if (destination / "manifest.json").is_file():
                pairs = DeCoInferenceDataset(destination)
                manifest = pairs.manifest
                if manifest.get("complete") is not True or any(manifest["metadata"].get(k) != v for k, v in options.items()):
                    raise ValueError(f"Existing manifest does not match this run: {destination}. Choose a fresh --output_root.")
                print(f"{label}: reused {len(pairs)} pairs", flush=True)
                continue
            print(f"{label}: preparing", flush=True)
            prepare_masks(dict(**options, target_data_dir=target_data / target / "train/good",
                               foreground_dir=foregrounds / dataset / target,
                               source_mask_dir=data / DATASET_DIRS["mvtec"] / source / "ground_truth",
                               output_dir=destination))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--all"]:
        return prepare_all(argv[1:])
    args = get_args(argv)
    if args.dry_run:
        print(json.dumps({"tool": "prepare_masks", "arguments": vars(args)}, indent=2, ensure_ascii=False))
        return vars(args)
    manifest = prepare_masks(args)
    print(json.dumps({"output_dir": args.output_dir, "samples": len(manifest["samples"]),
                      "rejected": len(manifest["rejected"])}, indent=2, ensure_ascii=False))
    return manifest


if __name__ == "__main__":
    main()
