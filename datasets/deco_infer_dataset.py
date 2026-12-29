"""Manifest-based inference input with explicit image-to-mask correspondence."""

from pathlib import Path

from utils.data_io import read_manifest, resolve_record_path, safe_component


class DeCoInferenceDataset:
    """Prepared target images and anomaly masks for zero-shot inference, in manifest order."""

    def __init__(self, pairs_dir, resolution=1024, anomaly_prompts=None):
        self.root = Path(pairs_dir).resolve()
        self.resolution = int(resolution)
        if self.resolution <= 0:
            raise ValueError("resolution must be positive")
        self.manifest = read_manifest(self.root, "prepared_pairs")
        self.records = self.manifest["samples"]
        self.samples = self.records
        self.anomaly_prompts = anomaly_prompts
        seen = set()
        for record in self.records:
            anomaly = safe_component(record["anomaly"], "anomaly")
            sample_id = safe_component(record["id"], "sample id")
            key = (anomaly, sample_id)
            if key in seen:
                raise ValueError(f"Duplicate sample identity in manifest: {key}")
            seen.add(key)
            for field in ("image", "mask"):
                path = resolve_record_path(self.root, record[field])
                if not path.is_file():
                    raise FileNotFoundError(f"Missing {field} for {key}: {path}")
            if anomaly_prompts is not None and not anomaly_prompts.get(anomaly):
                raise ValueError(f"Missing configured prompt for anomaly: {anomaly}")
        if not self.records:
            raise ValueError(f"No inference pairs found in {self.root / 'manifest.json'}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        """Load the target's normal RGB image and the binary mask of the region to synthesize."""
        from PIL import Image

        record = self.records[index]
        size = (self.resolution, self.resolution)
        with Image.open(resolve_record_path(self.root, record["image"])) as source:
            image = source.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        with Image.open(resolve_record_path(self.root, record["mask"])) as source:
            mask = source.convert("L").resize(size, Image.Resampling.NEAREST).point(lambda value: 255 if value > 0 else 0)
        if mask.getbbox() is None:
            raise ValueError(f"Empty anomaly mask: {record['mask']}")
        return {"id": record["id"], "anomaly": record["anomaly"],
                "image": image, "mask": mask, "record": dict(record)}
