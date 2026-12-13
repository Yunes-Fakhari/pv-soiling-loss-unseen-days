from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import hashlib
import inspect
import json
import platform
import time

import cv2
import numpy as np
import pandas as pd
import PIL
from PIL import Image

from .config import write_json
from .data import CELL_COLUMNS
from .metrics import regression_metrics
from .model import design, sun_factor
from .pipeline import fit_corners, regional_index
from .protocols import make_folds

_WORKER = {}


def feature_specs(grid):
    specs = []
    for clip in grid['clip_limits']:
        for tiles in grid['tile_sizes']:
            specs.append({'id': f'clahe_c{clip:g}_t{tiles}_m0.7', 'clahe': True,
                          'clip': clip, 'tiles': tiles, 'mask': 0.7})
    for mask in grid['mask_thresholds']:
        if mask != 0.7:
            specs.append({'id': f'mask_{mask:g}', 'clahe': True,
                          'clip': 2.0, 'tiles': 4, 'mask': mask})
    specs.append({'id': 'without_clahe', 'clahe': False, 'clip': None, 'tiles': None, 'mask': 0.7})
    if not any(s['id'] == 'clahe_c2_t4_m0.7' for s in specs):
        raise ValueError('The grid must include the manuscript configuration')
    return specs


def _init_worker(root, processing, specs):
    cv2.setNumThreads(1)
    _WORKER.update(root=Path(root), processing=processing, specs=specs)
    _WORKER['operators'] = {(s['clip'], s['tiles']): cv2.createCLAHE(
        clipLimit=s['clip'], tileGridSize=(s['tiles'], s['tiles'])) for s in specs if s['clahe']}


def _extract_variants(relpath):
    cfg, specs = _WORKER['processing'], _WORKER['specs']
    root = _WORKER['root'].resolve()
    path = (root/relpath).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Path leaves the dataset root: {relpath}')
    payload = path.read_bytes()
    with Image.open(BytesIO(payload)) as image:
        if image.size != (192, 192):
            raise ValueError(f'Expected a full 192x192 frame: {relpath}')
        rgb = np.asarray(image.convert('RGB'))
    corners, fallback = fit_corners(rgb, cfg['corners'])
    target = np.array([[0, 0], [191, 0], [191, 191], [0, 191]], np.float32)
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    crop = cv2.warpPerspective(rgb, matrix, (192, 192), flags=cv2.INTER_LINEAR)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
    valid = np.zeros((192, 192), dtype=bool)
    margin = cfg['margin']
    valid[margin:192-margin, margin:192-margin] = True
    counts = valid.reshape(12, 16, 6, 32).sum(axis=(1, 3)).ravel()
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    maps, rows, references = {}, [], []
    for spec in specs:
        key = (spec['clahe'], spec['clip'], spec['tiles'])
        if key not in maps:
            if spec['clahe']:
                enhanced_lab = lab.copy()
                enhanced_lab[..., 0] = _WORKER['operators'][(spec['clip'], spec['tiles'])].apply(lab[..., 0])
                enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
            else:
                enhanced = crop
            pixels = enhanced.astype(np.float32)
            beta = (pixels[..., 2]-np.maximum(pixels[..., 0], pixels[..., 1]))/(pixels.max(-1)+1)
            reference = float(np.percentile(beta[valid], 95))
            if reference <= 0 or not np.isfinite(reference):
                raise ValueError(f'Invalid blueness reference: {relpath}, {spec["id"]}')
            degree = np.clip(1-beta/reference, 0, 1)
            maps[key] = (cv2.morphologyEx(degree, cv2.MORPH_OPEN, kernel), reference)
        opened, reference = maps[key]
        mask = (opened >= spec['mask']) & valid
        shares = mask.reshape(12, 16, 6, 32).sum(axis=(1, 3)).ravel()/counts
        rows.append(shares.astype(np.float16))
        references.append(reference)
    return np.stack(rows), np.asarray(references, np.float32), fallback, hashlib.sha256(payload).hexdigest()


def extract_variant_cache(frame, data_root, processing, specs, cache, workers=4, part_size=400):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    root = Path(data_root).resolve()
    stamps = []
    for rel in frame.relpath:
        info = (root/rel).stat()
        stamps.append(f'{rel}:{info.st_size}:{info.st_mtime_ns}')
    manifest = {'paths_sha256': hashlib.sha256('\n'.join(frame.relpath).encode()).hexdigest(),
                'source_file_stats_sha256': hashlib.sha256('\n'.join(stamps).encode()).hexdigest(),
                'processing': processing, 'specs': specs, 'n': len(frame),
                'versions': {'numpy': np.__version__, 'pandas': pd.__version__,
                             'opencv': cv2.__version__, 'pillow': PIL.__version__},
                'extractor_sha256': hashlib.sha256((''.join(inspect.getsource(f) for f in
                    (_init_worker, _extract_variants, fit_corners))).encode()).hexdigest()}
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    identity = cache/'cache_identity.json'
    if identity.exists():
        if json.loads(identity.read_text())['signature'] != signature:
            raise ValueError('Cache settings or sources changed; select a new cache directory')
    else:
        write_json(identity, {'signature': signature, **manifest})
    _init_worker(root, processing, specs)
    all_shares, all_refs, all_fallbacks, all_hashes = [], [], [], []
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(str(root), processing, specs)) as pool:
        for start in range(0, len(frame), part_size):
            end = min(start+part_size, len(frame))
            part = cache/f'part_{start:05d}.npz'
            if not part.exists():
                results = list(pool.map(_extract_variants, frame.relpath.iloc[start:end], chunksize=16))
                values = {'shares': np.stack([r[0] for r in results]),
                          'references': np.stack([r[1] for r in results]),
                          'fallback': np.asarray([r[2] for r in results]),
                          'image_sha256': np.asarray([r[3] for r in results]),
                          'relpath': frame.relpath.iloc[start:end].to_numpy(dtype=str)}
                temporary = part.with_suffix('.tmp')
                with temporary.open('wb') as stream:
                    np.savez_compressed(stream, **values)
                temporary.replace(part)
            with np.load(part, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['relpath'], frame.relpath.iloc[start:end])
                if saved['shares'].shape != (end-start, len(specs), 72):
                    raise ValueError(f'Unexpected feature-cache dimensions: {part}')
                all_shares.append(saved['shares'])
                all_refs.append(saved['references'])
                all_fallbacks.append(saved['fallback'])
                all_hashes.append(saved['image_sha256'])
            print(f'Feature variants: {end}/{len(frame)} frames; elapsed {time.monotonic()-started:.1f} s', flush=True)
    shares = np.concatenate(all_shares)
    references = np.concatenate(all_refs)
    if not np.isfinite(shares).all() or not (references > 0).all():
        raise ValueError('Incomplete or invalid image features')
    audit = {'n': len(frame), 'feature_variants': len(specs),
             'minimum_reference': float(references.min()),
             'corner_fallback_count': int(np.concatenate(all_fallbacks).sum()),
             'source_images_sha256': hashlib.sha256(''.join(np.concatenate(all_hashes)).encode()).hexdigest(),
             'source_paths_sha256': manifest['paths_sha256'], 'cache_signature': signature,
             'versions': manifest['versions'], 'python': platform.python_version()}
    return shares, audit


def candidates_and_designs(shares, specs, frame, config, grid):
    positions = {spec['id']: i for i, spec in enumerate(specs)}
    sun = sun_factor(frame.hour_decimal.to_numpy(), config['model']['sun_start'], config['model']['sun_duration'])
    candidates, matrices, unique = [], [], {}

    def add(spec_id, blockage, groups):
        key = (spec_id, float(blockage))
        if key in unique:
            unique[key]['groups'] = sorted(set(unique[key]['groups']) | set(groups))
            return unique[key]['id']
        spec = specs[positions[spec_id]]
        candidate = {'id': f'{spec_id}_b{blockage:g}', 'spec_id': spec_id,
                     'blockage': blockage, 'clahe_clip': spec['clip'], 'clahe_tiles': spec['tiles'],
                     'mask_threshold': spec['mask'], 'clahe': spec['clahe'], 'groups': list(groups)}
        index = regional_index(shares[:, positions[spec_id]].astype(float), blockage, config['processing']['top_cells'])
        candidates.append(candidate)
        matrices.append(design(index, sun, config['model']['exponent']))
        unique[key] = candidate
        return candidate['id']

    default_spec = 'clahe_c2_t4_m0.7'
    fixed_blockage = config['processing']['full_blockage']
    default_id = add(default_spec, fixed_blockage, ['reference', 'blockage', 'clahe', 'mask', 'joint'])
    for value in grid['blockage']:
        add(default_spec, value, ['blockage', 'joint'])
    for spec in specs:
        if spec['mask'] != 0.7:
            add(spec['id'], fixed_blockage, ['mask'])
        elif not spec['clahe']:
            add(spec['id'], fixed_blockage, ['clahe_control'])
        else:
            for value in grid['blockage']:
                add(spec['id'], value, ['joint'] + (['clahe'] if value == fixed_blockage else []))
    return candidates, np.stack(matrices), default_id


def _fit_predict(matrix, labels, train, test):
    coefficients, _, rank, _ = np.linalg.lstsq(matrix[train], labels[train], rcond=None)
    if rank != 3:
        raise ValueError('Rank-deficient coefficient fit')
    return np.clip(matrix[test]@coefficients, 0, 1), coefficients


def evaluate_sensitivity(candidates, matrices, frame, grid, output):
    output = Path(output)
    labels = frame.loss.to_numpy()
    stable = frame.stable.to_numpy(bool)
    folds = {'lodo': [(None, list(make_folds(frame, 'lodo')))],
             'random_days': [(s, list(make_folds(frame, 'random_days', s))) for s in grid['seeds']],
             'images': [(s, list(make_folds(frame, 'images', s))) for s in grid['seeds']]}
    metrics, per_day = [], []
    lodo_predictions = np.empty((len(candidates), len(frame)))
    for ci, candidate in enumerate(candidates):
        for protocol, runs in folds.items():
            for seed, split in runs:
                predictions = np.full(len(frame), np.nan)
                tested = np.zeros(len(frame), bool)
                for fold, train, test in split:
                    predictions[test], _ = _fit_predict(matrices[ci], labels, train, test)
                    tested[test] = True
                for subset, mask in [('all', tested), ('clean_diagnostic', tested & stable)]:
                    metrics.append({'candidate_id': candidate['id'], 'protocol': protocol,
                                    'seed': seed, 'subset': subset,
                                    **regression_metrics(labels[mask], predictions[mask])})
                if protocol == 'lodo':
                    lodo_predictions[ci] = predictions
                    for day in sorted(frame.date.unique()):
                        mask = frame.date.to_numpy() == day
                        per_day.append({'candidate_id': candidate['id'], 'date': day,
                                        **regression_metrics(labels[mask], predictions[mask])})
        print(f'Evaluated {ci+1}/{len(candidates)}: {candidate["id"]}', flush=True)
    raw = pd.DataFrame(metrics)
    rows = []
    for (candidate, protocol, subset), group in raw.groupby(['candidate_id', 'protocol', 'subset'], sort=False):
        row = {'candidate_id': candidate, 'protocol': protocol, 'subset': subset, 'runs': len(group)}
        for key in ('MSE', 'RMSE', 'MAE', 'R2'):
            row[key] = float(group[key].mean())
            row[key+'_SD'] = float(group[key].std(ddof=1)) if len(group) > 1 else None
        rows.append(row)
    raw.to_csv(output/'metrics_per_run.csv', index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(output/'metrics_summary.csv', index=False)
    pd.DataFrame(per_day).to_csv(output/'lodo_metrics_per_day.csv', index=False)
    np.savez_compressed(output/'lodo_predictions.npz', predictions=lodo_predictions,
                        candidate_ids=np.asarray([c['id'] for c in candidates]),
                        relpath=frame.relpath.to_numpy(dtype=str))
    return summary, lodo_predictions


def choose_on_training_days(matrices, labels, dates, train_indices, candidate_positions):
    train_dates = dates[train_indices]
    errors = np.zeros(len(candidate_positions), dtype=float)
    for day in sorted(set(train_dates)):
        inner_train = train_indices[train_dates != day]
        inner_test = train_indices[train_dates == day]
        if set(dates[inner_train]) & set(dates[inner_test]):
            raise ValueError('Inner day split overlaps')
        for j, ci in enumerate(candidate_positions):
            prediction, _ = _fit_predict(matrices[ci], labels, inner_train, inner_test)
            errors[j] += float(np.sum((prediction-labels[inner_test])**2))
    return int(candidate_positions[int(np.argmin(errors))]), errors/len(train_indices)


def nested_lodo(candidates, matrices, frame, grid, output, reference_predictions):
    output = Path(output)
    labels, dates = frame.loss.to_numpy(), frame.date.to_numpy()
    stable = frame.stable.to_numpy(bool)
    selections, metrics, comparisons = [], [], []
    for family in ('blockage', 'clahe', 'joint'):
        allowed = [i for i, c in enumerate(candidates) if family in c['groups']]
        predictions = np.empty(len(frame))
        for fold, train, test in make_folds(frame, 'lodo'):
            chosen, scores = choose_on_training_days(matrices, labels, dates, train, allowed)
            predictions[test], coefficients = _fit_predict(matrices[chosen], labels, train, test)
            selections.append({'family': family, 'outer_test_day': fold,
                               'candidate_id': candidates[chosen]['id'],
                               'inner_training_day_mse': float(scores[allowed.index(chosen)]),
                               'outer_test_n': len(test), 'train_days': ';'.join(sorted(set(dates[train]))),
                               'blockage': candidates[chosen]['blockage'],
                               'clahe_clip': candidates[chosen]['clahe_clip'],
                               'clahe_tiles': candidates[chosen]['clahe_tiles'],
                               **dict(zip(('a', 'b', 'c'), coefficients))})
            print(f'Nested {family}: held-out {fold}, selected {candidates[chosen]["id"]}', flush=True)
        for subset, mask in [('all', np.ones(len(frame), bool)), ('clean_diagnostic', stable)]:
            metrics.append({'selection': family, 'subset': subset,
                            **regression_metrics(labels[mask], predictions[mask])})
        pd.DataFrame({'relpath': frame.relpath, 'date': frame.date, 'loss': labels,
                      'prediction': predictions, 'stable': stable}).to_csv(output/f'nested_{family}_predictions.csv.gz', index=False)
        delta = (predictions-labels)**2 - (reference_predictions-labels)**2
        sums = np.array([delta[dates == day].sum() for day in sorted(set(dates))])
        counts = np.array([(dates == day).sum() for day in sorted(set(dates))])
        rng = np.random.default_rng(grid['bootstrap_seed'])
        picks = rng.integers(0, len(counts), size=(grid['bootstrap_repeats'], len(counts)))
        bootstrap = sums[picks].sum(1)/counts[picks].sum(1)
        low, high = np.quantile(bootstrap, [0.025, 0.975])
        comparisons.append({'selection': family, 'delta_MSE_selected_minus_fixed': float(delta.mean()),
                            'day_cluster_bootstrap_95_low': float(low),
                            'day_cluster_bootstrap_95_high': float(high),
                            'bootstrap_repeats': grid['bootstrap_repeats']})
    pd.DataFrame(selections).to_csv(output/'nested_selections.csv', index=False)
    pd.DataFrame(metrics).to_csv(output/'nested_metrics.csv', index=False)
    pd.DataFrame(comparisons).to_csv(output/'nested_paired_comparisons.csv', index=False)
