#!/usr/bin/env python
"""
Improved data processor: multi-feature inputs + bug fixes.

Fixes vs original DataProcessor.py:
  - Line 33 bug: `times` was reading 'Close' instead of 'Timestamp'
  - Adds 7 technical-indicator features via features.compute_features()
  - Normalizes outputs with MinMaxScaler; stores originals for inverse transform
  - Creates output directory automatically

Usage:
    python DataProcessor_v2.py \\
        --csv  data/bitstampUSD_1-min_data_2012-01-01_to_2017-05-31.csv \\
        --out  data/bitcoin_multifeature_256_16.h5 \\
        --input_steps 256 --output_steps 16
"""

import argparse
import os

import h5py
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from features import compute_features


def process(csv_path: str, output_path: str,
            input_steps: int = 256, output_steps: int = 16,
            sliding: bool = False) -> None:

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(csv_path).dropna().tail(1_000_000)
    df['Datetime'] = pd.to_datetime(df['Timestamp'], unit='s')

    prices = df['Close'].values.astype(float)
    timestamps = df['Timestamp'].values           # fixed: was using 'Close'

    feature_matrix = compute_features(prices)     # (N, 7) normalized features

    # Normalize close prices for labels [0, 1]
    scaler = MinMaxScaler()
    prices_scaled = scaler.fit_transform(prices.reshape(-1, 1)).ravel()

    inputs, outputs, orig_outputs = [], [], []
    input_times, output_times = [], []

    step = 1 if sliding else input_steps
    for i in range(0, len(prices) - input_steps - output_steps, step):
        end = i + input_steps
        inputs.append(feature_matrix[i:end])
        input_times.append(timestamps[i:end])
        outputs.append(prices_scaled[end:end + output_steps])
        orig_outputs.append(prices[end:end + output_steps])
        output_times.append(timestamps[end:end + output_steps])

    inputs = np.array(inputs, dtype=np.float32)
    outputs = np.array(outputs, dtype=np.float32).reshape(-1, output_steps, 1)
    orig_outputs = np.array(orig_outputs, dtype=np.float64).reshape(-1, output_steps, 1)
    input_times = np.array(input_times)
    output_times = np.array(output_times)

    # Store scaler parameters so predictions can be inverse-transformed
    scale_params = np.array([scaler.data_min_[0], scaler.data_max_[0]])

    with h5py.File(output_path, 'w') as f:
        f.create_dataset('inputs', data=inputs)
        f.create_dataset('outputs', data=outputs)
        f.create_dataset('original_outputs', data=orig_outputs)
        f.create_dataset('input_times', data=input_times)
        f.create_dataset('output_times', data=output_times)
        f.create_dataset('scale_params', data=scale_params)

    print(f"Saved {len(inputs)} samples -> {output_path}")
    print(f"  Input shape : {inputs.shape}")
    print(f"  Output shape: {outputs.shape}")
    print(f"  Price range : {scaler.data_min_[0]:.2f} – {scaler.data_max_[0]:.2f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='data/bitstampUSD_1-min_data_2012-01-01_to_2017-05-31.csv')
    parser.add_argument('--out', default='data/bitcoin_multifeature_256_16.h5')
    parser.add_argument('--input_steps', type=int, default=256)
    parser.add_argument('--output_steps', type=int, default=16)
    parser.add_argument('--sliding', action='store_true', help='Use sliding window (slower, more samples)')
    args = parser.parse_args()
    process(args.csv, args.out, args.input_steps, args.output_steps, args.sliding)
