"""Prepare UNet training triplets from DeCo inference or merged PNG folders.

With inference manifests, pool MVTec sources except those sharing the
target product's name. With --merged, match image, mask and ori_image
by filename. Merged folders lack the source labels needed for filtering.
Draw up to 1,000 triplets without replacement and number them in draw order.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_io import image_files, safe_component, write_json
from utils.export_dataset import build_export_plan, write_export_plan
from utils.load_config import TARGET_DATASETS, read_prompt_catalog


SAMPLE_LIMIT = 1000
DEFAULT_SEED = 42
TRIPLET_FIELDS = ('image', 'mask', 'ori_image')


def product_names(dataset):
    catalog = read_prompt_catalog(dataset)
    return sorted((safe_component(name, 'product') for name in catalog['products']), key=str.lower)


def selection(requested, available, label):
    chosen = list(requested) if requested is not None else list(available)
    if not chosen or len(set(chosen)) != len(chosen):
        raise ValueError(label + ' must be nonempty and contain no duplicates')
    unknown = set(chosen) - set(available)
    if unknown:
        raise ValueError('Unknown {}: {}'.format(label, sorted(unknown)))
    return sorted(chosen, key=str.lower)


def source_fingerprints(directories):
    return {str(path / 'manifest.json'): hashlib.sha256((path / 'manifest.json').read_bytes()).hexdigest()
            for path in directories}


def merged_names(directory):
    """Check the complete set of triplets, including files outside the eventual sample."""
    names = {field: {path.name for path in image_files(directory / field)} for field in TRIPLET_FIELDS}
    if not names['image']:
        raise ValueError(f'No generated images in {directory / "image"}')
    for field in TRIPLET_FIELDS[1:]:
        mismatch = names['image'] ^ names[field]
        if mismatch:
            raise ValueError(f'{directory}: image and {field} filenames differ, e.g. {min(mismatch)}')
    for name in names['image']:
        if not name.lower().endswith('.png') or not Path(name).stem.isdecimal():
            raise ValueError(f'Expected numbered PNG triplets in {directory}, found {name}')

    return sorted(names['image'], key=lambda n: (int(Path(n).stem), n))


def merged_plan(directory, destination, dataset, names):
    """Plan an export from merged triplets with source_product and anomaly set to None."""
    identity = {'source_dataset': 'mvtec', 'source_product': None}
    validated = []
    for name in names:
        files = {field: directory / field / name for field in TRIPLET_FIELDS}
        sample = {'id': Path(name).stem, 'anomaly': None,
                  **{field: f'{field}/{name}' for field in TRIPLET_FIELDS}}
        validated.append((sample, files, identity, None))
    metadata = {'target_dataset': dataset, 'target_product': directory.name,
                'source_dataset': 'mvtec', 'merged_input_dir': str(directory)}
    manifest = {'schema_version': 1, 'kind': 'exported_pairs', 'complete': False,
                'metadata': metadata, 'samples': []}
    return {'destination': destination, 'validated': validated, 'manifest': manifest,
            'filename_digits': 4, 'overwrite': False}


def target_plan(task, dataset):
    plan = build_export_plan(task['arguments'])
    metadata = plan['manifest']['metadata']
    for source in metadata['sources']:
        identity = source['metadata']
        if (identity['target_dataset'], identity['target_product']) != (dataset, task['product']):
            raise ValueError('Target identity does not match its input directory: ' + source['manifest'])
    actual = [(row['source_dataset'], row['source_product']) for row in metadata['sources']]
    expected = [('mvtec', name) for name in task['sources']]
    if actual != expected:
        raise ValueError('Source identities do not match the selected MVTec source directories')
    return plan


def prepare_unet_dataset(args):
    root = Path(args.input_root).expanduser().resolve()
    output = Path(args.output_root).expanduser().resolve()
    seed = getattr(args, 'seed', DEFAULT_SEED)
    if root == output or root in output.parents or output in root.parents:
        raise ValueError('Input and output roots must be separate, non-nested directories')
    if not root.is_dir():
        raise FileNotFoundError('Inference root does not exist: ' + str(root))
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError('Use an empty/new UNet output root: ' + str(output))
    products = selection(args.products, product_names(args.dataset), 'target products')
    merged = getattr(args, 'merged', False)
    if merged and args.source_products is not None:
        raise ValueError('--source_products cannot filter already merged triplets')
    sources = [] if merged else selection(args.source_products, product_names('mvtec'), 'source products')
    tasks = []
    summary = {'schema_version': 1, 'kind': 'unet_training_dataset', 'complete': False,
               'dataset': args.dataset, 'input_root': str(root), 'output_root': str(output),
               'source_dataset': 'mvtec', 'excluded_same_name': [], 'products': [],
               'filename_digits': 4, 'sample_limit': SAMPLE_LIMIT, 'seed': seed,
               'selection': 'uniform without replacement per target product',
               'ordering': 'random draw order',
               'pairing': 'generated manifest image/mask/ori_image records; copy without transformation'}
    if merged:
        summary['pairing'] = 'merged image/mask/ori_image by filename; copy without transformation'
        source_summary = root / 'export_summary.json'
        if source_summary.is_file() and not json.loads(source_summary.read_text(encoding='utf-8')).get('complete', True):
            raise ValueError('Incomplete merged dataset: ' + str(root))
    # Check all products before copying. Merged inputs only need their filenames
    # here. Load large inference manifests one target at a time.
    for product in products:
        selected = [source for source in sources if source != product]
        if product in sources:
            summary['excluded_same_name'].append({'source': product, 'target': product})
        task = {'product': product, 'sources': selected}
        if merged:
            task['merged_names'] = merged_names(root / product)
            task['input_samples'] = len(task['merged_names'])
            before = {}
        else:
            if not selected:
                raise ValueError('No source remains after same-name exclusion for ' + product)
            directories = [root / product / 'mvtec' / source for source in selected]
            task['arguments'] = {'input_dirs': directories, 'output_dir': output / product,
                                 'filename_digits': 4, 'natural_order': True}
            before = source_fingerprints(directories)
            plan = target_plan(task, args.dataset)
            if source_fingerprints(directories) != before:
                raise ValueError('Input manifests changed during validation for ' + product)
            task['fingerprints'] = before
            task['input_samples'] = len(plan['validated'])
            del plan
        task['samples'] = min(task['input_samples'], SAMPLE_LIMIT)
        summary['products'].append({'product': product, 'sources': selected,
                                    'input_samples': task['input_samples'], 'samples': task['samples'],
                                    'output_dir': str(output / product), 'source_manifest_sha256': before})
        tasks.append(task)
    summary['total_samples'] = sum(task['samples'] for task in tasks)
    summary['dry_run'] = args.dry_run
    if args.dry_run:
        return summary
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'export_summary.json', summary)
    for task in tasks:
        if merged:
            product = task['product']
            names = merged_names(root / product)
            if names != task['merged_names']:
                raise ValueError('Merged triplets changed after validation for ' + product)
            plan = merged_plan(root / product, output / product, args.dataset, names)
        else:
            directories = task['arguments']['input_dirs']
            if source_fingerprints(directories) != task['fingerprints']:
                raise ValueError('Input manifests changed after validation for ' + task['product'])
            plan = target_plan(task, args.dataset)
            if source_fingerprints(directories) != task['fingerprints']:
                raise ValueError('Input manifests changed while preparing export for ' + task['product'])
        # Derive an independent random stream from the seed and product name.
        key = f"{seed}\0{task['product']}".encode('utf-8')
        rng = random.Random(int.from_bytes(hashlib.sha256(key).digest(), 'big'))
        # Draw complete triplets without replacement. Export IDs follow the draw
        # order even when every candidate fits within the sample limit.
        plan['validated'] = rng.sample(plan['validated'], task['samples'])
        write_export_plan(plan)
        print('{}: {}/{} triplets copied'.format(task['product'], task['samples'], task['input_samples']), flush=True)
        del plan
    summary['complete'] = True
    write_json(output / 'export_summary.json', summary)
    return summary


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=TARGET_DATASETS, required=True,
                        help='Target dataset for anomalies transferred from MVTec AD')
    parser.add_argument('--input_root', help='Inference or merged root (default: outputs/images/<dataset>)')
    parser.add_argument('--merged', action='store_true',
                        help='Sample already merged <target>/{image,mask,ori_image}/0000.png triplets')
    parser.add_argument('--output_root', help='New or empty UNet root (default: outputs/unet/<dataset>)')
    parser.add_argument('--products', nargs='+', help='Selected target products; default all products in the target catalog')
    parser.add_argument('--source_products', nargs='+', help='Selected MVTec sources; default all except same-name products')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED, help='Per-product sampling seed (default: 42)')
    parser.add_argument('--dry_run', action='store_true', help='Validate all selected manifests/files and report counts; copy nothing')
    args = parser.parse_args(argv)
    if args.input_root is None:
        args.input_root = f'outputs/images/{args.dataset}'
    if args.output_root is None:
        args.output_root = f'outputs/unet/{args.dataset}'
    return parser, args


def main(argv=None):
    parser, args = get_args(argv)
    try:
        summary = prepare_unet_dataset(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, 'UNet dataset preparation failed: {}\n'.format(error))
    report = {key: summary[key] for key in ('dataset', 'input_root', 'output_root', 'complete',
                                           'seed', 'sample_limit', 'dry_run', 'total_samples', 'excluded_same_name')}
    report['products'] = [{key: row[key] for key in ('product', 'sources', 'input_samples', 'samples')}
                          for row in summary['products']]
    if not args.dry_run:
        report['summary_file'] = str(Path(summary['output_root']) / 'export_summary.json')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return summary


if __name__ == '__main__':
    main()
