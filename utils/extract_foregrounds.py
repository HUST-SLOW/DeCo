"""Extract U2-Net foregrounds for the target normal images used by prepare_masks.py."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.data_io import image_files
from utils.load_config import DATASET_DIRS, TARGET_DATASETS, project_path, read_prompt_catalog


def image_tensor(path):
    """Inference path of SalObjDataset, RescaleT(320) and ToTensorLab(flag=0)."""
    import numpy as np
    import torch
    from skimage import io, transform

    image = io.imread(str(path))
    if image.ndim == 2:
        image = image[:, :, None]
    if image.ndim != 3 or image.shape[2] not in (1, 3, 4):
        raise ValueError(f"Expected a grayscale or RGB image: {path}")
    image = transform.resize(image[:, :, :3], (320, 320), mode="constant")
    maximum = image.max()
    if maximum <= 0:
        raise ValueError(f"Cannot normalize an entirely black image: {path}")
    image = image / maximum
    if image.shape[2] == 1:
        # The original grayscale branch applies the first channel's statistics to all three.
        image = np.repeat((image - 0.485) / 0.229, 3, axis=2)
    else:
        image = (image - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)).unsqueeze(0)


def foreground(net, path, device):
    import cv2
    import numpy as np

    prediction = net(image_tensor(path).to(device))[0][0, 0]
    low, high = prediction.aminmax()
    if not (high > low):
        raise ValueError(f"No usable saliency range for {path}")
    saliency = ((prediction - low) / (high - low)).cpu().numpy()
    gray = cv2.resize((saliency * 255).astype(np.uint8), (512, 512), interpolation=cv2.INTER_CUBIC)
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=TARGET_DATASETS)
    parser.add_argument("--products", nargs="+", help="Default: all products in this dataset's prompt catalog")
    parser.add_argument("--data_root", help="Dataset root containing <product>/train/good")
    parser.add_argument("--output_root", help="Dataset-specific foreground root, default data/foreground/<dataset>")
    parser.add_argument("--weights", default="model_hub/u2net/u2net.pth")
    parser.add_argument("--device", help="Torch device, e.g. cuda:0 or cpu (default: CUDA if available)")
    args = parser.parse_args(argv)
    catalog = read_prompt_catalog(args.dataset)["products"]
    products = args.products or list(catalog)
    if set(products) - catalog.keys() or len(products) != len(set(products)):
        parser.error(f"Choose distinct products from: {', '.join(catalog)}")
    data = project_path(args.data_root or Path("data") / DATASET_DIRS[args.dataset])
    output = project_path(args.output_root or f"data/foreground/{args.dataset}")
    weights = project_path(args.weights)
    if not weights.is_file():
        parser.error(f"Full U2-Net checkpoint missing: {weights}. See README, Product foreground masks.")
    jobs = {}
    for product in products:
        paths = image_files(data / product / "train/good")
        stems = {p.stem for p in paths}
        if not paths or len(stems) != len(paths):
            parser.error(f"{product}/train/good must contain images with unique filename stems")
        if (output / product).exists():
            parser.error(f"Foreground directory already exists: {output / product}. Reuse it or choose a fresh output root.")
        # The consumer checks exact stems first. Use exact names when a normal
        # image already has the name that another image's mask would receive.
        suffix = ".png" if any(stem + "_mask" in stems for stem in stems) else "_mask.png"
        jobs[product] = (paths, suffix)

    import torch
    from PIL import Image
    from models.modules._u2net import U2NET

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    net = U2NET(3, 1)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    net.to(device).eval()
    output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for product, (paths, suffix) in jobs.items():
            destination = output / product
            # Publish the whole product together so a failed run cannot leave a partial mask set.
            with TemporaryDirectory(dir=output) as temporary:
                stage = Path(temporary) / product
                stage.mkdir()
                for path in paths:
                    mask = foreground(net, path, device)
                    Image.fromarray(mask).save(stage / (path.stem + suffix))
                stage.rename(destination)
            print(f"{product}: {len(paths)} masks -> {destination}", flush=True)


if __name__ == "__main__":
    main()
