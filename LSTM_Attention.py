#!/usr/bin/env python
"""
Bidirectional LSTM with Multi-Head Self-Attention.

Architecture improvements over baseline LSTM:
  - Bidirectional LSTM captures both forward and backward temporal patterns
  - Multi-head self-attention lets the model focus on the most informative
    timesteps, not just the final hidden state
  - Residual connection + LayerNorm for stable gradient flow
  - Second BiLSTM layer for higher-level abstractions
  - ReduceLROnPlateau + EarlyStopping instead of fixed 50-epoch training
  - Gradient clipping (clipnorm=1.0) prevents RNN exploding gradients
  - Deterministic seeds so results are reproducible

Usage:
    python LSTM_Attention.py --data data/bitcoin_multifeature_256_16.h5
    python LSTM_Attention.py --data data/bitcoin_multifeature_256_16.h5 \\
                             --epochs 100 --units 64 --num_heads 4 --batch_size 32
"""

import argparse

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (CSVLogger, EarlyStopping,
                                         ModelCheckpoint, ReduceLROnPlateau)
from tensorflow.keras.layers import (Add, Bidirectional, Dense, Dropout,
                                      GlobalAveragePooling1D, Input,
                                      LayerNormalization, LSTM,
                                      MultiHeadAttention)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from evaluate import report
from utils import configure_gpu, load_data, make_dirs, set_seeds, train_val_split


def build_model(step_size: int, nb_features: int, output_size: int,
                units: int = 64, num_heads: int = 4, dropout: float = 0.2) -> Model:
    inputs = tf.keras.Input(shape=(step_size, nb_features))

    # Layer 1: BiLSTM — forward + backward context
    x = Bidirectional(LSTM(units, return_sequences=True))(inputs)
    x = Dropout(dropout)(x)

    # Layer 2: multi-head self-attention — which timesteps matter most
    attn = MultiHeadAttention(num_heads=num_heads, key_dim=units // num_heads)(x, x)
    attn = Dropout(dropout)(attn)
    x = Add()([x, attn])                       # residual
    x = LayerNormalization(epsilon=1e-6)(x)

    # Layer 3: second BiLSTM for higher-level patterns
    x = Bidirectional(LSTM(units // 2, return_sequences=True))(x)
    x = Dropout(dropout)(x)

    # Aggregate the whole sequence into a fixed-size vector
    x = GlobalAveragePooling1D()(x)

    # Prediction head
    x = Dense(64, activation='relu')(x)
    x = Dropout(dropout)(x)
    outputs = Dense(output_size)(x)

    return Model(inputs, outputs, name='BiLSTM_Attention')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/bitcoin_multifeature_256_16.h5')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--units', type=int, default=64)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seeds(args.seed)
    configure_gpu(args.gpu)
    make_dirs('weights', 'result')

    inputs, outputs = load_data(args.data)
    output_size = outputs.shape[1]
    labels = outputs[:, :, 0]  # close-price channel

    x_train, y_train, x_val, y_val = train_val_split(inputs, labels)
    print(f"Train : {x_train.shape}  Val : {x_val.shape}")

    model = build_model(
        step_size=inputs.shape[1],
        nb_features=inputs.shape[2],
        output_size=output_size,
        units=args.units,
        num_heads=args.num_heads,
        dropout=args.dropout,
    )
    model.summary()

    model.compile(
        optimizer=Adam(learning_rate=args.lr, clipnorm=1.0),
        loss='mse',
        metrics=['mae'],
    )

    name = 'bilstm_attention'
    model.fit(
        x_train, y_train,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_data=(x_val, y_val),
        callbacks=[
            CSVLogger(f'result/{name}_training.csv', append=True),
            ModelCheckpoint(f'weights/{name}-best.keras',
                            monitor='val_loss', save_best_only=True, verbose=1),
            EarlyStopping(monitor='val_loss', patience=15,
                          restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7,
                              min_lr=1e-6, verbose=1),
        ],
        verbose=1,
    )

    report(model, x_val, y_val, label='BiLSTM_Attention')


if __name__ == '__main__':
    main()
