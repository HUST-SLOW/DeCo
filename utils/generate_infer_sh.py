"""Create complete, editable inference experiments following scripts/infer.sh.

Without --output_dir this tool only prints the planned source-to-target jobs.
With --output_dir it writes each pair's run.sh, one runall.sh per target,
and sampling_plan.json. By default every prepared pair is generated once,
in manifest order; image counts are only known when those pairs are loaded.
The generated scripts run examples/DeCo_infer.py directly; no job is executed.
An alternate catalog directory can select a subset of runtime products, but
cannot override their prompts or anomaly mappings in configs/prompts.
"""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import shlex
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.load_config import PROJECT_ROOT, TARGET_DATASETS, project_path

SOURCE_DATASETS = ("mvtec",)
SAMPLING_NOTE = (
    "By default each prepared pair is generated once in manifest order. Image counts "
    "are resolved from the prepared manifests at runtime, without a fixed target total. "
    "An explicit total_infer_num overrides the image count for each source-to-target task."
)


def _read_products(dataset, catalog_dir):
    with (catalog_dir / f"{dataset}.json").open(encoding="utf-8") as handle:
        catalog = json.load(handle)
    products = catalog.get("products")
    if not isinstance(products, dict) or not products:
        raise ValueError(f"No product catalog found for {dataset}")
    for product, entry in products.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", product):
            raise ValueError(f"Unsafe product directory name in {dataset}: {product!r}")
        if not isinstance(entry, dict) or not isinstance(entry.get("anomalies"), dict):
            raise ValueError(f"Product {dataset}/{product} must have an anomalies mapping")
    return products


def _select_products(dataset, entries, requested, require_anomalies=False):
    selected = list(dict.fromkeys(requested)) if requested else sorted(entries)
    unknown = sorted(set(selected) - set(entries))
    if unknown:
        raise ValueError(f"Unknown products in {dataset}: {', '.join(unknown)}")
    if require_anomalies:
        missing = [product for product in selected if not entries[product]["anomalies"]]
        if requested and missing:
            raise ValueError(f"Source products have no registered anomalies: {', '.join(missing)}")
        selected = [product for product in selected if entries[product]["anomalies"]]
    return selected


def _validate_runtime_products(dataset, entries, selected, catalog_dir):
    runtime_dir = project_path("configs/prompts")
    if catalog_dir == runtime_dir:
        return
    runtime = _read_products(dataset, runtime_dir)
    for product in selected:
        if product not in runtime:
            raise ValueError(f"Selected product {dataset}/{product} is absent from the runtime catalog configs/prompts/{dataset}.json")
        for field in ("prompt", "anomalies"):
            if entries[product].get(field) != runtime[product].get(field):
                raise ValueError(f"Catalog {field} for {dataset}/{product} must match the runtime catalog configs/prompts/{dataset}.json; --catalog_dir only selects product subsets")


def build_jobs(source_dataset="mvtec", target_dataset="mvtec", source_products=None,
               target_products=None, catalog_dir=None, config="configs/deco.yaml",
               seed_start=0, total_infer_num=None):
    """Resolve product pairs into explicit Python commands, without writing files.

    total_infer_num counts images for an entire source-to-target task, across
    its anomaly types. Omitted means every prepared pair once in manifest order.
    An explicit total uses the same order and cycles only if more images are requested.
    """
    if source_dataset not in SOURCE_DATASETS or target_dataset not in TARGET_DATASETS:
        raise ValueError("Source dataset must be mvtec and target dataset must be mvtec or visa")
    if total_infer_num is not None and total_infer_num < 1:
        raise ValueError("total_infer_num must be positive or omitted")
    catalogs = project_path(catalog_dir or "configs/prompts")
    source_entries = _read_products(source_dataset, catalogs)
    target_entries = _read_products(target_dataset, catalogs)
    sources = _select_products(source_dataset, source_entries, source_products, True)
    targets = _select_products(target_dataset, target_entries, target_products)
    _validate_runtime_products(source_dataset, source_entries, sources, catalogs)
    _validate_runtime_products(target_dataset, target_entries, targets, catalogs)
    jobs = []
    for target in targets:
        eligible = [source for source in sources if (source_dataset, source) != (target_dataset, target)]
        if not eligible:
            raise ValueError(f"No eligible source products for target {target_dataset}/{target}")
        for source in eligible:
            pair_path = f"{target_dataset}/{target}/{source_dataset}/{source}"
            command = [
                "python", "examples/DeCo_infer.py",
                "--config", str(config),
                "--source_dataset", source_dataset,
                "--source_product", source,
                "--target_dataset", target_dataset,
                "--target_product", target,
                "--product_lora_path", f"outputs/checkpoints/{target_dataset}/{target}/product-checkpoint",
                "--anomaly_lora_path", f"outputs/checkpoints/{source_dataset}/{source}/anomaly-checkpoint",
                "--ref_data_dir", f"outputs/prepared_masks/{pair_path}",
                "--output_dir", f"outputs/images/{pair_path}",
                "--seed_start", str(seed_start),
            ]
            if total_infer_num is not None:
                command.extend(["--total_infer_num", str(total_infer_num)])
            jobs.append({
                "source_dataset": source_dataset, "source_product": source,
                "target_dataset": target_dataset, "target_product": target,
                "script": f"{pair_path}/run.sh",
                "log": f"outputs/logs/infer/{pair_path}.log",
                "num_images": total_infer_num,
                "sampling": {"image_count_policy": "once_per_prepared_pair" if total_infer_num is None else "explicit_task_total",
                             "seed_start": seed_start},
                "command": command,
            })
    if not jobs:
        raise ValueError("No eligible jobs: choose distinct source and target products with registered source anomalies")
    return jobs


def build_sampling_plan(jobs):
    """Record task identities and unknown counts without imposing target totals."""
    grouped = defaultdict(list)
    for job in jobs:
        grouped[(job["target_dataset"], job["target_product"])].append(job)
    targets = []
    for (dataset, product), target_jobs in grouped.items():
        sampling = target_jobs[0]["sampling"]
        sources = [{"source_dataset": job["source_dataset"], "source_product": job["source_product"],
                    "num_images": job["num_images"]} for job in target_jobs]
        known_total = all(source["num_images"] is not None for source in sources)
        total = sum(source["num_images"] for source in sources) if known_total else None
        targets.append({"target_dataset": dataset, "target_product": product,
                        "image_count_policy": sampling["image_count_policy"],
                        "planned_target_total": total,
                        "sources": sources, "seed_start": sampling["seed_start"],
                        "rendered_task_count": len(target_jobs)})
    return {"schema_version": 2, "kind": "inference_sampling_plan",
            "implementation_note": SAMPLING_NOTE,
            "pair_sampling_strategy": "manifest_order_cycle",
            "targets": targets}


def _relative_path(path, directory):
    try:
        return os.path.relpath(path, directory).replace(os.sep, "/")
    except ValueError as error:
        raise ValueError("Generated scripts must reside on the project's filesystem for portable relative paths") from error


def _script_header(script_path):
    relative_root = _relative_path(PROJECT_ROOT, script_path.parent)
    return [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'cd -- "$(dirname -- "${BASH_SOURCE[0]}")"/' + shlex.quote(relative_root),
        "",
    ]


def render_infer_script(job, script_path, gpu=0):
    """Render a standalone experiment with paths, settings and its own log."""
    command = job["command"]
    lines = _script_header(Path(script_path))
    lines.extend([
        "# Edit this complete source-to-target experiment before running it.",
        f"export CUDA_VISIBLE_DEVICES={int(gpu)}",
        "mkdir -p " + shlex.quote(str(Path(job["log"]).parent).replace(os.sep, "/")),
        "",
        " ".join(shlex.quote(value) for value in command[:2]) + " \\",
    ])
    for index in range(2, len(command), 2):
        lines.append("  " + command[index] + " " + shlex.quote(command[index + 1]) + " \\")
    lines.append("  > " + shlex.quote(job["log"]) + " 2>&1")
    return "\n".join(lines) + "\n"


def write_scripts(jobs, output_dir, gpu=0, overwrite=False):
    """Write scripts and the sampling plan after checking destination collisions."""
    if gpu < 0:
        raise ValueError("gpu must be a non-negative visible GPU index")
    output = project_path(output_dir)
    contents = {output / "sampling_plan.json": json.dumps(build_sampling_plan(jobs), ensure_ascii=False, indent=2) + "\n"}
    targets = defaultdict(list)
    for job in jobs:
        script = output / job["script"]
        contents[script] = render_infer_script(job, script, gpu)
        targets[(job["target_dataset"], job["target_product"])].append(script)
    for (dataset, product), scripts in targets.items():
        runall = output / dataset / product / "runall.sh"
        lines = _script_header(runall)
        lines.append("# Run this target's source-product experiments sequentially.")
        for script in scripts:
            lines.append("bash " + shlex.quote(_relative_path(script, PROJECT_ROOT)))
        contents[runall] = "\n".join(lines) + "\n"
    collisions = [path for path in contents if path.exists()]
    if collisions and not overwrite:
        raise FileExistsError(f"Script already exists: {collisions[0]}; use --overwrite to replace generated scripts")
    if any(path.is_dir() for path in collisions):
        raise IsADirectoryError("A generated script destination is an existing directory")
    for path, content in contents.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    return list(contents)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dataset", choices=SOURCE_DATASETS, default="mvtec")
    parser.add_argument("--target_dataset", choices=TARGET_DATASETS, default="mvtec")
    parser.add_argument("--source_products", nargs="+", help="Default: every source product with registered anomalies")
    parser.add_argument("--target_products", nargs="+", help="Default: every target product")
    parser.add_argument("--config", default="configs/deco.yaml", help="Configuration used by every generated experiment")
    parser.add_argument("--catalog_dir", default="configs/prompts",
                        help="Dataset JSON catalogs; alternate directories may select product subsets but must match runtime prompts and anomaly mappings")
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--total_infer_num", type=int,
                        help="Optional total per source-to-target task; omitted means every prepared pair once")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA_VISIBLE_DEVICES for generated experiments")
    parser.add_argument("--output_dir", help="Write scripts here; omitted means print the plan without writing")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing generated scripts")
    args = parser.parse_args(argv)
    if args.gpu < 0:
        parser.error("--gpu must be non-negative")
    if args.total_infer_num is not None and args.total_infer_num < 1:
        parser.error("--total_infer_num must be positive")
    jobs = build_jobs(args.source_dataset, args.target_dataset, args.source_products, args.target_products,
                      args.catalog_dir, args.config, args.seed_start, args.total_infer_num)
    if args.output_dir is None:
        print(json.dumps({"sampling_plan": build_sampling_plan(jobs), "jobs": jobs}, ensure_ascii=False, indent=2))
    else:
        written = write_scripts(jobs, args.output_dir, args.gpu, args.overwrite)
        print(f"Wrote {len(jobs)} complete inference scripts, {len(written) - len(jobs) - 1} runall scripts and sampling_plan.json to {project_path(args.output_dir)}. No jobs were executed.")
    return jobs


if __name__ == "__main__":
    main()
