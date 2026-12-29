"""Small, dependency-free helpers shared by dataset preparation and export."""

import json
from collections.abc import Mapping
from pathlib import Path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def option(args, name, default=None):
    return args.get(name, default) if isinstance(args, Mapping) else getattr(args, name, default)


def image_files(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {directory}")
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def safe_component(value, name="path component"):
    if value is None:
        raise ValueError(f"Missing {name}")
    value = str(value)
    if not value or value in {".", ".."} or value.endswith((" ", ".")) or any(c in value for c in '/\\:*?"<>|'):
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def resolve_record_path(root, relative_path):
    """Accept only a manifest-relative path that stays inside its dataset."""
    root = Path(root).resolve()
    relative_path = Path(relative_path)
    if relative_path.is_absolute() or relative_path.drive:
        raise ValueError(f"Manifest path must be relative: {relative_path}")
    path = (root / relative_path).resolve()
    if path == root or root not in path.parents:
        raise ValueError(f"Manifest path escapes its root: {relative_path}")
    return path


def prepare_output(directory, overwrite=False):
    directory = Path(directory)
    if directory.exists() and not directory.is_dir():
        raise FileExistsError(f"Output is not a directory: {directory}")
    if directory.exists() and any(directory.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory is not empty: {directory}. Use a new directory or explicitly enable overwrite.")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_json(path, payload):
    """Replace a manifest atomically; image writes remain individually visible."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    temporary.replace(path)


def read_manifest(directory, expected_kind=None):
    path = Path(directory) / "manifest.json"
    with path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("samples"), list):
        raise ValueError(f"Unsupported manifest schema: {path}")
    if expected_kind is not None and manifest.get("kind") != expected_kind:
        raise ValueError(f"Expected {expected_kind} manifest, got {manifest.get('kind')!r}: {path}")
    if manifest.get("complete", True) is not True:
        raise ValueError(f"Dataset generation is incomplete: {path}")
    return manifest
