#!/usr/bin/env python
"""
Baseline CNN model (modernised to TF2 + reproducible seeds).

Changes from original:
  - Removed deprecated TF1 Session / set_session / ConfigProto API
  - Unified data path via utils.py
  - Added reproducibility seed
  - Added ModelCheckpoint + EarlyStopping callbacks
  - Removed commented-out alternative architectures (use git history instead)

Usage:
    python CNN.py --data data/bitcoin2015to2017_close.h5
"""

import argparse

from tensorflow.keras.callbacks import (CSVLogger, EarlyStopping,
                                         ModelCheckpoint, ReduceLROnPlateau)
from tensorflow.keras.layers import Conv1D, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from utils import configure_gpu, load_data, make_dirs, set_seeds, train_val_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/bitcoin2015to2017_close.h5')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seeds(args.seed)
    configure_gpu(args.gpu)
    make_dirs('weights', 'result')

    datas, labels = load_data(args.data)
    x_train, y_train, x_val, y_val = train_val_split(datas, labels)

    model = Sequential([
        Conv1D(activation='relu',
               input_shape=(datas.shape[1], datas.shape[2]),
               strides=3, filters=8, kernel_size=20),
        Dropout(0.5),
        Conv1D(strides=4, filters=datas.shape[2], kernel_size=16),
    ])
    model.compile(loss='mse', optimizer=Adam(clipnorm=1.0))

    name = 'bitcoin2015to2017_close_CNN_2_relu'
    model.fit(
        x_train, y_train,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_data=(x_val, y_val),
        callbacks=[
            CSVLogger(f'result/{name}.csv', append=True),
            ModelCheckpoint(f'weights/{name}-best.keras',
                            monitor='val_loss', save_best_only=True, verbose=1),
            EarlyStopping(monitor='val_loss', patience=15,
                          restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7,
                              min_lr=1e-6, verbose=1),
        ],
        verbose=1,
    )


if __name__ == '__main__':
    main()
