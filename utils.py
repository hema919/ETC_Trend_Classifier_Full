"""Shared utilities: seeds, GPU setup (TF2), data I/O, and directory helpers."""

import os
import random

import h5py
import numpy as np
import tensorflow as tf

SEED = 42


def set_seeds(seed: int = SEED) -> None:
    """Pin all RNGs for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def configure_gpu(device: str = '0') -> None:
    """Select GPU and enable dynamic memory growth (TF2 API)."""
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = device
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    for gpu in tf.config.list_physical_devices('GPU'):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass  # already initialized


def load_data(filepath: str):
    """Load inputs and outputs from an HDF5 file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Data file not found: {filepath}\n"
            "Run DataProcessor_v2.py first to generate it."
        )
    with h5py.File(filepath, 'r') as hf:
        inputs = hf['inputs'][:]
        outputs = hf['outputs'][:]
    return inputs, outputs


def train_val_split(inputs: np.ndarray, outputs: np.ndarray, ratio: float = 0.8):
    """Time-ordered 80/20 split (no shuffling to avoid leakage)."""
    split = int(ratio * inputs.shape[0])
    return inputs[:split], outputs[:split], inputs[split:], outputs[split:]


def make_dirs(*dirs: str) -> None:
    """Create directories, silently ignoring existing ones."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)
