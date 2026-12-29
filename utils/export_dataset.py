"""Export generated image/mask/normal-image triplets using their manifests."""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.data_io import option, prepare_output, read_manifest, resolve_record_path, safe_component, write_json


def natural_sort_key(value):
    return [(1, int(part)) if part.isdigit() else (0, part.lower())
            for part in re.split(r'(\d+)', str(value))]


def build_export_plan(args):
    """Validate selected source products for one target, without writing files.

    Supply either input_dir or input_dirs. All source manifests must describe
    the same target dataset/product. Files are numbered globally in the supplied
    directory order and manifest sample order by default. natural_order instead
    sorts each source by anomaly name and natural image filename. Provenance
    records retain the original source identity and sample id.
    """
    single = option(args, "input_dir")
    multiple = option(args, "input_dirs")
    if bool(single) == bool(multiple):
        raise ValueError("Specify exactly one of input_dir or input_dirs")
    requested = [single] if single else list(multiple)
    directories = [Path(directory).resolve() for directory in requested]
    if len(set(directories)) != len(directories):
        raise ValueError("Duplicate input directories would export the same samples twice")
    destination = Path(option(args, "output_dir")).resolve()
    filename_digits = int(option(args, "filename_digits", 3))
    if not 1 <= filename_digits <= 12:
        raise ValueError("filename_digits must be between 1 and 12")
    validated = []
    source_catalog = []
    target_identity = None
    first_metadata = None
    for source in directories:
        if source == destination or source in destination.parents or destination in source.parents:
            raise ValueError("Input and export directories must be separate, non-nested directories")
        manifest = read_manifest(source, "generated_pairs")
        metadata = manifest.get("metadata", {})
        identity = {field: safe_component(metadata.get(field), field) for field in
                    ("target_dataset", "target_product", "source_dataset", "source_product")}
        target = (identity["target_dataset"], identity["target_product"])
        if target_identity is not None and target != target_identity:
            raise ValueError(f"All inputs must describe the same target dataset/product: expected {target_identity}, found {target}")
        target_identity = target
        if first_metadata is None:
            first_metadata = metadata
        manifest_path = str(source / "manifest.json")
        source_catalog.append({"source_dataset": identity["source_dataset"],
                               "source_product": identity["source_product"],
                               "manifest": manifest_path, "metadata": metadata})
        if not manifest["samples"]:
            raise ValueError(f"The source manifest contains no generated samples: {manifest_path}")
        seen = set()
        samples = manifest["samples"]
        if option(args, "natural_order", False):
            samples = sorted(samples, key=lambda item: (str(item['anomaly']).lower(),
                                                        natural_sort_key(Path(item['image']).name)))
        for sample in samples:
            key = (sample["anomaly"], sample["id"])
            if key in seen:
                raise ValueError(f"Duplicate source sample identity in {manifest_path}: {key}")
            seen.add(key)
            files = {field: resolve_record_path(source, sample[field]) for field in ("image", "mask", "ori_image")}
            for path in files.values():
                if not path.is_file():
                    raise FileNotFoundError(f"Missing source file: {path}")
            validated.append((sample, files, identity, manifest_path))
    if destination.exists() and not destination.is_dir():
        raise FileExistsError(f"Output is not a directory: {destination}")
    if destination.exists() and any(destination.iterdir()) and not option(args, "overwrite", False):
        raise FileExistsError(f"Output directory is not empty: {destination}")
    if len(directories) == 1:
        metadata = {**first_metadata, "source_manifest": source_catalog[0]["manifest"]}
    else:
        metadata = {"target_dataset": target_identity[0], "target_product": target_identity[1]}
    metadata["sources"] = source_catalog
    result = {"schema_version": 1, "kind": "exported_pairs", "complete": False,
              "metadata": metadata, "samples": []}
    return {"destination": destination, "validated": validated, "manifest": result,
            "filename_digits": filename_digits, "overwrite": option(args, "overwrite", False)}


def write_export_plan(plan):
    """Copy an already validated target export; file bytes are unchanged."""
    destination = plan['destination']
    prepare_output(destination, plan['overwrite'])
    result = plan['manifest']
    write_json(destination / "manifest.json", result)
    for index, (sample, files, identity, manifest_path) in enumerate(plan['validated']):
        sample_id = f"{index:0{plan['filename_digits']}d}"
        record = {"id": sample_id, "anomaly": sample["anomaly"], "source_id": sample["id"],
                  "source_dataset": identity["source_dataset"], "source_product": identity["source_product"],
                  "source_manifest": manifest_path, "source_record": sample}
        for field, path in files.items():
            relative = Path(field) / f"{sample_id}.png"
            (destination / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination / relative)
            record[field] = relative.as_posix()
        result["samples"].append(record)
    result["complete"] = True
    write_json(destination / "manifest.json", result)
    return result


def export_dataset(args):
    return write_export_plan(build_export_plan(args))


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input_dir", help="One source-product directory containing a generated-pairs manifest")
    inputs.add_argument("--input_dirs", nargs="+", help="Multiple source-product directories for the same target")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--filename_digits", type=int, default=3, help="Minimum numeric filename width; does not limit sample count")
    parser.add_argument("--natural_order", action="store_true", help="Sort by anomaly name and natural image filename within each source")
    parser.add_argument("--overwrite", action="store_true", help="Permit replacing files in an existing output directory")
    parser.add_argument("--dry_run", action="store_true", help="Print arguments without reading manifests or copying files")
    args = parser.parse_args(argv)
    if args.input_dir:
        args.input_dir = str(Path(args.input_dir).expanduser().resolve())
    if args.input_dirs:
        args.input_dirs = [str(Path(directory).expanduser().resolve()) for directory in args.input_dirs]
    args.output_dir = str(Path(args.output_dir).expanduser().resolve())
    return args


def main(argv=None):
    args = get_args(argv)
    if args.dry_run:
        print(json.dumps({"tool": "export_dataset", "arguments": vars(args)}, indent=2, ensure_ascii=False))
        return vars(args)
    manifest = export_dataset(args)
    print(json.dumps({"output_dir": args.output_dir, "samples": len(manifest["samples"]),
                      "sources": len(manifest["metadata"]["sources"])}, indent=2, ensure_ascii=False))
    return manifest


if __name__ == "__main__":
    main()
