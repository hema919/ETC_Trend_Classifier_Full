"""
Evaluation metrics for time-series price prediction.

Metrics
-------
RMSE  – Root Mean Squared Error (penalises large errors heavily)
MAE   – Mean Absolute Error (interpretable in the same units as prices)
MAPE  – Mean Absolute Percentage Error (scale-free, in %)
DA    – Directional Accuracy: fraction of steps where the predicted
        direction (up/down vs last known price) matches the actual direction

Usage as a module
-----------------
    from evaluate import report
    report(model, x_val, y_val, label='BiLSTM_Attention')

Usage as a script
-----------------
    python evaluate.py --model weights/bilstm_attention-best.keras \\
                       --data  data/bitcoin_multifeature_256_16.h5
"""

import argparse

import numpy as np


# ── metric functions ────────────────────────────────────────────────────────

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray,
                          last_input: np.ndarray) -> float:
    """
    Percentage of samples where the predicted first-step direction
    (up / down / flat from last_input) matches the actual direction.

    Parameters
    ----------
    y_true, y_pred : (N, T) arrays of future prices (or normalised prices)
    last_input     : (N,) array – last value from the input window
    """
    true_dir = np.sign(y_true[:, 0] - last_input)
    pred_dir = np.sign(y_pred[:, 0] - last_input)
    return float((true_dir == pred_dir).mean() * 100)


# ── convenience wrapper ──────────────────────────────────────────────────────

def report(model, x_val: np.ndarray, y_val: np.ndarray,
           label: str = 'Model') -> dict:
    """
    Predict on x_val, compute all metrics, and print a formatted table.

    Returns the metrics dict for downstream use.
    """
    y_pred = model.predict(x_val, verbose=0)

    # Last timestep of each input window (first feature = normalised close)
    last_close = x_val[:, -1, 0]

    metrics = {
        'RMSE': rmse(y_val, y_pred),
        'MAE': mae(y_val, y_pred),
        'MAPE (%)': mape(y_val, y_pred),
        'Directional Accuracy (%)': directional_accuracy(y_val, y_pred, last_close),
    }

    width = 40
    print(f"\n{'=' * width}")
    print(f"  {label}")
    print(f"{'=' * width}")
    for name, val in metrics.items():
        print(f"  {name:<28} {val:>8.4f}")
    print(f"{'=' * width}\n")

    return metrics


# ── standalone script ────────────────────────────────────────────────────────

if __name__ == '__main__':
    import tensorflow as tf
    from utils import load_data, train_val_split

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Path to saved .keras model')
    parser.add_argument('--data', default='data/bitcoin_multifeature_256_16.h5')
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)
    inputs, outputs = load_data(args.data)
    labels = outputs[:, :, 0]
    _, _, x_val, y_val = train_val_split(inputs, labels)

    report(model, x_val, y_val, label=args.model)
