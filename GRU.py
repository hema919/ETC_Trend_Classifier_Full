#!/usr/bin/env python
"""
Baseline GRU model (modernised to TF2 + reproducible seeds).

Changes from original:
  - Removed deprecated TF1 Session / set_session / ConfigProto API
  - Replaced CuDNNGRU with GRU (auto-uses cuDNN when GPU is available)
  - Unified data path via utils.py
  - Added reproducibility seed
  - Added ModelCheckpoint + EarlyStopping callbacks

Usage:
    python GRU.py --data data/bitcoin2015to2017_close.h5
"""

import argparse

from tensorflow.keras.callbacks import (CSVLogger, EarlyStopping,
                                         ModelCheckpoint, ReduceLROnPlateau)
from tensorflow.keras.layers import Activation, Dense, Dropout, GRU
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from utils import configure_gpu, load_data, make_dirs, set_seeds, train_val_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/bitcoin2015to2017_close.h5')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--units', type=int, default=50)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seeds(args.seed)
    configure_gpu(args.gpu)
    make_dirs('weights', 'result')

    datas, labels = load_data(args.data)
    output_size = labels.shape[1]
    x_train, y_train, x_val, y_val = train_val_split(datas, labels[:, :, 0])

    model = Sequential([
        GRU(units=args.units,
            input_shape=(datas.shape[1], datas.shape[2]),
            return_sequences=False),
        Activation('tanh'),
        Dropout(0.2),
        Dense(output_size),
        Activation('relu'),
    ])
    model.compile(loss='mse', optimizer=Adam(clipnorm=1.0))

    name = 'bitcoin2015to2017_close_GRU_1_tanh_relu'
    model.fit(
        x_train, y_train,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_data=(x_val, y_val),
        callbacks=[
            CSVLogger(f'result/{name}.csv', append=True),
            ModelCheckpoint(f'weights/{name}-best.keras',
                            monitor='val_loss', save_best_only=True, verbose=1),
            EarlyStopping(monitor='val_loss', patience=10,
                          restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5,
                              min_lr=1e-6, verbose=1),
        ],
        verbose=1,
    )


if __name__ == '__main__':
    main()
