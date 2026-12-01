#!/usr/bin/env python
"""
Transformer Encoder model for crypto price prediction.

Architecture:
  - Linear projection of raw features into embedding space
  - Sinusoidal positional encoding (order-awareness without learned embeddings)
  - Stacked Transformer encoder blocks (attention + FFN + residual + LayerNorm)
  - Global average pooling → dense prediction head

The Transformer's global attention allows every timestep to directly attend
to any other, unlike LSTMs where information must flow sequentially.

Usage:
    python Transformer_Model.py --data data/bitcoin_multifeature_256_16.h5
    python Transformer_Model.py --data data/bitcoin_multifeature_256_16.h5 \\
                                --embed_dim 64 --num_heads 4 --num_blocks 4
"""

import argparse

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (CSVLogger, EarlyStopping,
                                         ModelCheckpoint, ReduceLROnPlateau)
from tensorflow.keras.layers import (Dense, Dropout, GlobalAveragePooling1D,
                                      Input, LayerNormalization,
                                      MultiHeadAttention)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from evaluate import report
from utils import configure_gpu, load_data, make_dirs, set_seeds, train_val_split


def _positional_encoding(length: int, depth: int) -> tf.Tensor:
    """Sinusoidal positional encoding (Vaswani et al., 2017)."""
    pos = np.arange(length)[:, np.newaxis]
    d = (np.arange(depth)[np.newaxis, :] // 2) * 2
    angles = pos / np.power(10000.0, d / depth)
    angles[:, 0::2] = np.sin(angles[:, 0::2])
    angles[:, 1::2] = np.cos(angles[:, 1::2])
    return tf.cast(angles[np.newaxis], dtype=tf.float32)  # (1, length, depth)


class TransformerBlock(tf.keras.layers.Layer):
    """Attention → add+norm → FFN → add+norm."""

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int,
                 dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.attn = MultiHeadAttention(num_heads=num_heads,
                                       key_dim=embed_dim // num_heads)
        self.ffn = tf.keras.Sequential([Dense(ff_dim, activation='relu'),
                                        Dense(embed_dim)])
        self.norm1 = LayerNormalization(epsilon=1e-6)
        self.norm2 = LayerNormalization(epsilon=1e-6)
        self.drop1 = Dropout(dropout)
        self.drop2 = Dropout(dropout)

    def call(self, x, training=False):
        attn_out = self.attn(x, x, training=training)
        x = self.norm1(x + self.drop1(attn_out, training=training))
        return self.norm2(x + self.drop2(self.ffn(x), training=training))

    def get_config(self):
        return super().get_config()


def build_model(step_size: int, nb_features: int, output_size: int,
                embed_dim: int = 64, num_heads: int = 4, ff_dim: int = 128,
                num_blocks: int = 4, dropout: float = 0.1) -> Model:
    inputs = Input(shape=(step_size, nb_features))

    # Project raw features into embedding space
    x = Dense(embed_dim)(inputs)
    x = x + _positional_encoding(step_size, embed_dim)
    x = Dropout(dropout)(x)

    # Encoder stack
    for _ in range(num_blocks):
        x = TransformerBlock(embed_dim, num_heads, ff_dim, dropout)(x)

    # Aggregate sequence
    x = GlobalAveragePooling1D()(x)

    # Prediction head
    x = Dense(64, activation='relu')(x)
    x = Dropout(dropout)(x)
    outputs = Dense(output_size)(x)

    return Model(inputs, outputs, name='Transformer_Encoder')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/bitcoin_multifeature_256_16.h5')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--embed_dim', type=int, default=64)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--ff_dim', type=int, default=128)
    parser.add_argument('--num_blocks', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seeds(args.seed)
    configure_gpu(args.gpu)
    make_dirs('weights', 'result')

    inputs, outputs = load_data(args.data)
    output_size = outputs.shape[1]
    labels = outputs[:, :, 0]

    x_train, y_train, x_val, y_val = train_val_split(inputs, labels)
    print(f"Train : {x_train.shape}  Val : {x_val.shape}")

    model = build_model(
        step_size=inputs.shape[1],
        nb_features=inputs.shape[2],
        output_size=output_size,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        ff_dim=args.ff_dim,
        num_blocks=args.num_blocks,
        dropout=args.dropout,
    )
    model.summary()

    model.compile(
        optimizer=Adam(learning_rate=args.lr, clipnorm=1.0),
        loss='mse',
        metrics=['mae'],
    )

    name = 'transformer'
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

    report(model, x_val, y_val, label='Transformer_Encoder')


if __name__ == '__main__':
    main()
