import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pbi_loss.config import load_config, write_json
from pbi_loss.data import CELL_COLUMNS, feature_signature, load_features
from pbi_loss.sensitivity import (
    candidates_and_designs, evaluate_sensitivity, extract_variant_cache,
    feature_specs, nested_lodo,
)


def load_reference_shares(path, frame, specs, processing):
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['relpath'], frame.relpath)
        np.testing.assert_array_equal(archive['spec_ids'], [spec['id'] for spec in specs])
        cached = json.loads(archive['processing'].item())
        if feature_signature(cached) != feature_signature(processing):
            raise ValueError('The reference features do not match these image-processing settings')
        shares = archive['shares']
    if shares.shape != (len(frame), len(specs), 72) or not np.isfinite(shares).all():
        raise ValueError('The reference feature matrix is incomplete')
    return shares


def main():
    parser = argparse.ArgumentParser(description='Reproduce the paper sensitivity analysis and nested LODO')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/paper.json')
    parser.add_argument('--grid', type=Path, default=ROOT / 'configs/sensitivity.json')
    parser.add_argument('--features', type=Path, default=ROOT / 'data/reference/paper_features.csv.gz')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--data-root', type=Path, help='Re-extract the full-camera image features')
    source.add_argument('--reference-shares', type=Path, default=ROOT / 'data/reference/sensitivity_shares.npz')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/sensitivity')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    config = load_config(args.config)
    processing = config['processing']
    grid = json.loads(args.grid.read_text(encoding='utf-8'))
    frame = load_features(args.features, processing)
    if 'stable' not in frame or not frame.stable.any():
        raise ValueError('Supply features with the temporal-consistency flag from dataset preparation')
    if not (processing['clahe'] and processing['clahe_clip'] == 2 and
            processing['clahe_tiles'] == [4, 4] and processing['mask_threshold'] == 0.7):
        raise ValueError('This analysis requires the paper baseline CLAHE and mask settings')
    args.output.mkdir(parents=True, exist_ok=True)
    specs = feature_specs(grid)
    if args.data_root:
        shares, provenance = extract_variant_cache(frame, args.data_root, processing, specs,
                                                   args.output / 'cache', args.workers)
    else:
        shares = load_reference_shares(args.reference_shares, frame, specs, processing)
        provenance = {'source': 'supplied cell shares', 'images': len(frame)}
    fixed_pos = next(i for i, spec in enumerate(specs) if spec['id'] == 'clahe_c2_t4_m0.7')
    np.testing.assert_allclose(
        shares[:, fixed_pos].astype(float), frame[CELL_COLUMNS].to_numpy(),
        atol=1e-12, rtol=0, err_msg='Baseline shares differ. Use features from the same preprocessing run.'
    )
    candidates, matrices, fixed_id = candidates_and_designs(shares, specs, frame, config, grid)
    write_json(args.output / 'provenance.json', {**provenance, 'fixed_candidate': fixed_id})
    write_json(args.output / 'candidates.json', candidates)
    _, predictions = evaluate_sensitivity(candidates, matrices, frame, grid, args.output)
    fixed_position = next(i for i, candidate in enumerate(candidates) if candidate['id'] == fixed_id)
    nested_lodo(candidates, matrices, frame, grid, args.output, predictions[fixed_position])
    print(f'Nested results: {args.output / "nested_metrics.csv"}')


if __name__ == '__main__':
    main()
