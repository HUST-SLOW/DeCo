"""Compute pairwise VGG LPIPS for generated anomalies in a DeCo UNet export.

    python utils/metrics/metrics_lpips.py
    python utils/metrics/metrics_lpips.py --input_root outputs/unet/visa --gpus 0 1

Each product forms one cluster of generated images. Numeric filename order
determines membership. The script takes the first 800 images per product
or all images if fewer are available.

Images are resized to 256 × 256. The product score is the mean VGG LPIPS
over all unordered pairs in the cluster. The final mean gives each product
equal weight.
"""

import argparse
import csv
import json
import math
import multiprocessing as mp
import signal
import sys
from multiprocessing.connection import wait
from pathlib import Path
from tempfile import NamedTemporaryFile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_io import image_files, read_manifest, safe_component


DEFAULT_INPUT = PROJECT_ROOT / "outputs/unet/mvtec"
CLUSTER_LIMIT = 800
CSV_HEADER = ["Category", "LPIPS_Diversity"]


def collect_products(root):
    """Form a single cluster per product before decoding images or running VGG."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Missing UNet export: {root}")
    summary_path = root / "export_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    if summary.get("complete", True) is not True:
        raise ValueError(f"Incomplete export: {summary_path}")
    if "products" in summary:
        products = [safe_component(row["product"], "product") for row in summary["products"]]
    else:
        products = [folder.name for folder in root.iterdir() if (folder / "image").is_dir()]
    if not products or len(set(products)) != len(products):
        raise ValueError(f"Expected a nonempty list of distinct products in {root}")

    jobs = {}
    for product in sorted(products):
        directory = root / product
        paths = [path for path in image_files(directory / "image") if path.stem.isdecimal()]
        if not paths:
            raise ValueError(f"No numbered images in {directory / 'image'}")
        if (directory / "manifest.json").is_file():
            manifest = read_manifest(directory, "exported_pairs")
            recorded = sorted(row["image"] for row in manifest["samples"])
            if recorded != sorted("image/" + path.name for path in paths):
                raise ValueError(f"Generated images disagree with the manifest for {product}")

        # The first 800 IDs in a standard export are 0000 through 0799.
        paths.sort(key=lambda path: (int(path.stem), path.name))
        cluster = paths[:CLUSTER_LIMIT]
        jobs[product] = cluster
        print(f"{product}: {len(cluster)}/{len(paths)} images ({cluster[0].name} to {cluster[-1].name}), "
              f"{math.comb(len(cluster), 2):,} pairs", flush=True)
    return jobs


def assign_products(jobs, gpus):
    """Place the most expensive products first, using the number of image pairs as cost."""
    groups = {gpu: {} for gpu in gpus}
    loads = {gpu: 0 for gpu in gpus}
    for product in sorted(jobs, key=lambda name: (-len(jobs[name]), name)):
        gpu = min(gpus, key=lambda index: (loads[index], len(groups[index])))
        groups[gpu][product] = jobs[product]
        loads[gpu] += math.comb(len(jobs[product]), 2)
    for gpu, group in groups.items():
        print(f"GPU {gpu}: {loads[gpu]:,} pairs, products: {', '.join(group) or '(idle)'}", flush=True)
    return {gpu: group for gpu, group in groups.items() if group}


def compute_diversity(paths, metric, device, resolution, batch_size, position=0):
    """Average VGG LPIPS over all unordered pairs, returning 0.0 for fewer than two images."""
    if len(paths) < 2:
        return 0.0

    import torch
    from PIL import Image
    from torchvision import transforms
    from tqdm import tqdm

    transform = transforms.Compose([
        transforms.Resize((resolution, resolution)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    # Keep one product in CPU memory and transfer only the current comparison batch.
    images = torch.empty((len(paths), 3, resolution, resolution), dtype=torch.float32, device="cpu")
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            images[index] = transform(image.convert("RGB"))

    total = 0.0
    with torch.no_grad():
        label = f"{device} {paths[0].parent.parent.name}"
        for i in tqdm(range(len(paths) - 1), desc=label, unit="anchor", position=position):
            anchor = images[i:i + 1].to(device)
            for start in range(i + 1, len(paths), batch_size):
                batch = images[start:start + batch_size].to(device)
                total += metric(anchor.expand_as(batch), batch).sum().item()
    if not math.isfinite(total):
        raise ValueError(f"Nonfinite LPIPS distance in {paths[0].parent}")
    return total / math.comb(len(paths), 2)


def write_scores(destination, rows):
    """Publish a CSV only after all rows are written."""
    stream = NamedTemporaryFile("w", dir=destination.parent, encoding="utf-8", newline="", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.writer(stream)
            writer.writerow(CSV_HEADER)
            writer.writerows((product, f"{score:.6f}") for product, score in rows)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_result(directory, product, score):
    destination = directory / f"result_{product}.csv"
    write_scores(destination, [(product, score)])
    print(f"{product}: LPIPS_Diversity={score:.6f} -> {destination}", flush=True)


def summarize(directory, products):
    """Average the per-product scores stored to six decimal places in the CSV files."""
    scores = []
    for product in products:
        with (directory / f"result_{product}.csv").open(encoding="utf-8", newline="") as stream:
            row, = csv.DictReader(stream)
        scores.append((product, float(row["LPIPS_Diversity"])))
    average = math.fsum(score for _, score in scores) / len(scores)
    destination = directory / "lpips_summary.csv"
    write_scores(destination, [*scores, ("average", average)])
    print(f"Mean LPIPS_Diversity across {len(scores)} products: {average:.6f}")
    print(f"Summary: {destination}")


def load_metric(gpu):
    """Load one VGG model on the assigned GPU."""
    import lpips
    import torch
    from PIL import ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    metric = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
    return device, metric


def evaluate_products(gpu, jobs, output, batch_size, position=0):
    """Reuse one VGG across all products assigned to this GPU."""
    device, metric = load_metric(gpu)
    for product, paths in jobs.items():
        print(f"Computing {product} on {device}", flush=True)
        score = compute_diversity(paths, metric, device, 256, batch_size, position)
        write_result(output, product, score)


def gpu_worker(gpu, jobs, output, batch_size, position):
    # The parent handles Ctrl+C and terminates only the workers from this run.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    evaluate_products(gpu, jobs, output, batch_size, position)


def run_groups(groups, output, batch_size):
    """Start a fresh CUDA process per GPU and propagate failures to the caller."""
    if len(groups) == 1:
        gpu, jobs = next(iter(groups.items()))
        evaluate_products(gpu, jobs, output, batch_size)
        return
    context = mp.get_context("spawn")
    pending = {}
    stop_signal = None

    def request_stop(signum, frame):
        nonlocal stop_signal
        stop_signal = signum

    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for position, (gpu, jobs) in enumerate(groups.items()):
            if stop_signal:
                break
            worker = context.Process(target=gpu_worker, name=f"LPIPS-GPU-{gpu}",
                                     args=(gpu, jobs, output, batch_size, position))
            worker.start()
            pending[worker.sentinel] = worker
        while pending and not stop_signal:
            for handle in wait(list(pending), timeout=0.25):
                worker = pending.pop(handle)
                worker.join()
                if worker.exitcode:
                    raise SystemExit(f"{worker.name} failed (exit {worker.exitcode}). See the traceback above.")
        if stop_signal:
            raise SystemExit(128 + stop_signal)
    finally:
        for worker in pending.values():
            if worker.is_alive():
                worker.terminate()
        for worker in pending.values():
            worker.join(timeout=3)
            if worker.is_alive():
                worker.kill()
                worker.join()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_root", type=Path, default=DEFAULT_INPUT,
                        help="UNet export with <product>/image/ folders (default: outputs/unet/mvtec)")
    parser.add_argument("--output_dir", type=Path, help="Directory for product scores and lpips_summary.csv")
    parser.add_argument("--gpus", nargs="+", type=int, default=[0], help="Visible GPU indices (default: 0)")
    parser.add_argument("--batch_size", type=int, default=16, help="Image pairs per VGG batch (default: 16)")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch_size must be positive")
    if min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus):
        parser.error("GPU indices must be distinct and nonnegative")

    args.input_root = args.input_root.expanduser().resolve()
    if args.output_dir is None:
        args.output_dir = PROJECT_ROOT / "outputs/metrics" / f"{args.input_root.name}-lpips-first{CLUSTER_LIMIT}"
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.output_dir == args.input_root or args.input_root in args.output_dir.parents:
        parser.error("Choose a results directory outside the generated dataset")
    return args


def main(argv=None):
    args = get_args(argv)
    print(f"Generated images: {args.input_root}", flush=True)
    jobs = collect_products(args.input_root)
    groups = assign_products(jobs, args.gpus)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_groups(groups, args.output_dir, args.batch_size)
    summarize(args.output_dir, jobs)


if __name__ == "__main__":
    main()
