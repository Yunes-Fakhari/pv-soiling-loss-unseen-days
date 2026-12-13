import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'results/paper'


def verify(actual_path, reference_path, keys, atol, subset=False):
    actual = pd.read_csv(actual_path).set_index(keys)
    reference = pd.read_csv(reference_path).set_index(keys)
    if not actual.index.is_unique or not reference.index.is_unique or reference.empty:
        raise ValueError(f'Empty reference or duplicate rows for {actual_path}')
    if not reference.index.isin(actual.index).all() or (not subset and len(actual) != len(reference)):
        raise ValueError(f'Unexpected identifiers in {actual_path}')
    matched = actual.loc[reference.index, reference.columns]
    for name in reference.columns:
        if name in ('n', 'images', 'runs'):
            np.testing.assert_array_equal(matched[name], reference[name], err_msg=name)
        else:
            np.testing.assert_allclose(matched[name], reference[name], atol=atol, rtol=0,
                                       equal_nan=True, err_msg=f'{actual_path}: {name}')
    print(f'PASS: {len(reference)} rows match {reference_path.name} (atol={atol:g})')


def main():
    parser = argparse.ArgumentParser(description='Verify reproduced PBI-Loss results')
    parser.add_argument('--summary', type=Path, default=ROOT / 'outputs/paper/metrics_summary.csv')
    parser.add_argument('--reference', type=Path, default=PAPER / 'expected_metrics.csv')
    parser.add_argument('--nested', type=Path, help='Nested evaluation metrics CSV')
    parser.add_argument('--all-tables', action='store_true', help='Check all four tables using the standard output files')
    parser.add_argument('--atol', type=float, default=1e-10)
    args = parser.parse_args()
    if not np.isfinite(args.atol) or args.atol < 0:
        parser.error('Tolerance must be finite and nonnegative')
    verify(args.summary, args.reference, ['protocol', 'subset'], args.atol)
    output = ROOT / 'outputs'
    if args.nested or args.all_tables:
        verify(args.nested or output / 'sensitivity/nested_metrics.csv', PAPER / 'nested_metrics.csv',
               ['selection', 'subset'], args.atol)
    if args.all_tables:
        verify(output / 'ablation.csv', PAPER / 'ablation.csv', ['variant'], args.atol)
        verify(output / 'sensitivity/metrics_summary.csv', PAPER / 'sensitivity.csv',
               ['candidate_id', 'protocol', 'subset'], args.atol, subset=True)
        verify(output / 'mobilenet_comparison.csv', PAPER / 'mobilenet_comparison.csv',
               ['test_day'], args.atol)


if __name__ == '__main__':
    main()
