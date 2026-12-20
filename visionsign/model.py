from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf


@dataclass(frozen=True)
class TrainerConfig:
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 1e-3
    validation_split: float = 0.2
    early_stopping_patience: int = 6
    seed: int = 42
    normalize_features: bool = True


class LSTMClassifier:
    def __init__(self, config: Optional[TrainerConfig] = None) -> None:
        self.config = config or TrainerConfig()

    def build_model(self, sequence_length: int, feature_dim: int, num_classes: int) -> tf.keras.Model:
        inputs = tf.keras.Input(shape=(sequence_length, feature_dim), name="sequence")

        x = tf.keras.layers.LSTM(128, return_sequences=True)(inputs)
        x = tf.keras.layers.Dropout(0.3)(x)
        x = tf.keras.layers.LSTM(64)(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        x = tf.keras.layers.Dense(64, activation="relu")(x)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probs")(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="visionsign_lstm")
        opt = tf.keras.optimizers.Adam(learning_rate=self.config.learning_rate)
        model.compile(
            optimizer=opt,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def compute_mean_std(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # X: (N, T, F) -> compute stats across samples and time.
        mean = X.mean(axis=(0, 1), keepdims=False)
        std = X.std(axis=(0, 1), keepdims=False)
        std = std + 1e-8
        return mean.astype(np.float32), std.astype(np.float32)

    def standardize(self, X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        return ((X - mean) / std).astype(np.float32)

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_out_path: Path,
        preprocess_out_path: Path,
    ) -> None:
        """
        Trains and saves:
         - model_out_path (Keras .h5)
         - preprocess_out_path (.npz containing mean/std)
        """
        if X.ndim != 3:
            raise ValueError(f"X must be 3D (N, T, F). Got shape={X.shape}")
        if y.ndim != 1:
            raise ValueError(f"y must be 1D (N,). Got shape={y.shape}")

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.config.seed)

        sequence_length = int(X.shape[1])
        feature_dim = int(X.shape[2])
        num_classes = int(np.max(y)) + 1

        mean = np.zeros((feature_dim,), dtype=np.float32)
        std = np.ones((feature_dim,), dtype=np.float32)
        if self.config.normalize_features:
            mean, std = self.compute_mean_std(X)
            X_train = self.standardize(X, mean, std)
        else:
            X_train = X.astype(np.float32)

        model = self.build_model(sequence_length, feature_dim, num_classes)

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=self.config.early_stopping_patience,
                restore_best_weights=True,
            )
        ]

        model.fit(
            X_train,
            y,
            validation_split=self.config.validation_split,
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            shuffle=True,
            callbacks=callbacks,
            verbose=1,
        )

        model_out_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(model_out_path))

        preprocess_out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(preprocess_out_path, mean=mean, std=std)

