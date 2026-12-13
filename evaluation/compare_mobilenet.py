"""Fit PBI-Loss on the benchmark split and compare with stored CNN outputs."""
import argparse
import gzip
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pbi_loss.config import load_config
from pbi_loss.data import extract_dataset, load_features, normalize_metadata
from pbi_loss.metrics import regression_metrics
from pbi_loss.model import LossModel

REF = ROOT / 'data/reference'
TRAIN_SHA256 = '6b64c10b7e72ccd0e440e7ae664e6095bb2b4dee544aefdb60fb3817f0cd1630'


def _read_split(train_manifest, predictions):
    raw = train_manifest.read_bytes()
    if train_manifest.suffix == '.gz':
        raw = gzip.decompress(raw)
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA256:
        raise ValueError('The training list differs from the original benchmark file')
    train = normalize_metadata(pd.read_csv(train_manifest))
    test = normalize_metadata(pd.read_csv(predictions))
    expected = normalize_metadata(pd.read_csv(REF / 'paired_test_predictions.csv.gz'))
    for column in ('relpath', 'datetime'):
        np.testing.assert_array_equal(test[column], expected[column], err_msg=column)
    np.testing.assert_allclose(test.loss, expected.loss, rtol=0, atol=1e-12)
    if (len(train) != 9596 or len(test) != 2526 or train.date.nunique() != 12
            or set(test.date) != {'2017-06-13', '2017-06-15', '2017-06-22'}
            or set(train.date) & set(test.date) or set(train.relpath) & set(test.relpath)):
        raise ValueError('Invalid split for the paired comparison')
    for column in ('mobilenet_v1', 'pbi_loss'):
        test[column] = pd.to_numeric(test[column], errors='raise')
        if not test[column].between(0, 1).all():
            raise ValueError(f'Invalid predictions in {column}')
    return train, test


def _align_index(frame, features):
    aligned = features.loc[frame.relpath]
    np.testing.assert_array_equal(aligned.datetime, frame.datetime)
    np.testing.assert_allclose(aligned.loss, frame.loss, atol=1e-12, rtol=0)
    return aligned.pbi.to_numpy()


def refit(train_manifest, predictions, dataset_root=None, workers=4,
          main_features=REF / 'paper_features.csv.gz',
          extra_features=REF / 'paired_extra_features.csv.gz'):
    config = load_config(ROOT / 'configs/paper.json')
    train, test = _read_split(train_manifest, predictions)
    settings = config['processing']
    if dataset_root is None:
        columns = ['relpath', 'datetime', 'loss', 'pbi']
        features = pd.concat([load_features(path, settings)[columns]
                              for path in (main_features, extra_features)], ignore_index=True)
        features = features.set_index('relpath')
        if not features.index.is_unique:
            raise ValueError('The feature files contain overlapping image paths')
        train_index = _align_index(train, features)
        test_index = _align_index(test, features)
    else:
        train_index = extract_dataset(train, dataset_root, settings, workers).pbi.to_numpy()
        test_index = extract_dataset(test, dataset_root, settings, workers).pbi.to_numpy()
    model = LossModel.fit(train_index, train.hour_decimal, train.loss, **config['model'])
    fresh = model.predict(test_index, test.hour_decimal)
    difference = float(np.max(np.abs(fresh - test.pbi_loss)))
    if dataset_root is None and main_features == REF / 'paper_features.csv.gz' and extra_features == REF / 'paired_extra_features.csv.gz':
        np.testing.assert_allclose(fresh, test.pbi_loss, rtol=0, atol=1e-10)
    test['pbi_loss'] = fresh
    return test, model, difference


def run_comparison(reference, output, train_manifest=REF / 'paired_train.csv.gz',
                   dataset_root=None, workers=4, main_features=REF / 'paper_features.csv.gz',
                   extra_features=REF / 'paired_extra_features.csv.gz'):
    paired, model, difference = refit(train_manifest, reference, dataset_root, workers,
                                      main_features, extra_features)
    print(f'PBI-Loss fitted on 9,596 images. Max difference from saved predictions: {difference:.3g}')
    rows = []
    for day, frames in [*paired.groupby('date'), ('Pooled', paired)]:
        row = {'test_day': day, 'images': len(frames)}
        for column in ('pbi_loss', 'mobilenet_v1'):
            row[column + '_MSE'] = regression_metrics(frames.loss, frames[column])['MSE']
        rows.append(row)
    table = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    paired.to_csv(output.with_name(output.stem + '_predictions.csv.gz'), index=False)
    config = load_config(ROOT / 'configs/paper.json')
    model.save(output.with_name(output.stem + '_model.json'), config['processing'],
               {'protocol': 'paired_comparison', 'train_n': 9596, 'test_n': len(paired),
                'train_csv_sha256': TRAIN_SHA256, 'test_days': sorted(paired.date.unique())})
    print(table.to_string(index=False))
    pooled = table.iloc[-1]
    print(f'Pooled MSE reduction: {100 * (1 - pooled.pbi_loss_MSE / pooled.mobilenet_v1_MSE):.2f}%')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, default=REF / 'paired_test_predictions.csv.gz')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/mobilenet_comparison.csv')
    parser.add_argument('--train-manifest', type=Path, default=REF / 'paired_train.csv.gz')
    parser.add_argument('--data-root', type=Path, help='Re-extract all 12,122 images from the full camera frames')
    parser.add_argument('--features', type=Path, default=REF / 'paper_features.csv.gz')
    parser.add_argument('--extra-features', type=Path, default=REF / 'paired_extra_features.csv.gz')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.data_root and (args.features != REF / 'paper_features.csv.gz' or
                           args.extra_features != REF / 'paired_extra_features.csv.gz'):
        parser.error('Choose either --data-root or precomputed features')
    run_comparison(args.predictions, args.output, args.train_manifest, args.data_root, args.workers,
                   args.features, args.extra_features)


if __name__ == '__main__':
    main()
