from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass
class DatasetConfig:
    n_samples: int = 600
    n_features: int = 8
    noise: float = 0.4
    test_size: float = 0.25
    random_state: int = 42


def make_splits(config=DatasetConfig()):
    rng = np.random.default_rng(config.random_state)
    X = rng.normal(size=(config.n_samples, config.n_features))

    signal = (
        2.0 * np.sin(X[:, 0])
        + 1.5 * (X[:, 1] ** 2)
        - 1.2 * X[:, 2] * X[:, 3]
        + 0.8 * np.tanh(X[:, 4])
    )
    if config.n_features > 5:
        signal = signal + 0.5 * np.cos(X[:, 5])

    y = signal + rng.normal(scale=config.noise, size=config.n_samples)

    return train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
    )


def get_data(random_state=42, n_samples=600, n_features=8, noise=0.4, test_size=0.25):
    config = DatasetConfig(
        n_samples=n_samples,
        n_features=n_features,
        noise=noise,
        test_size=test_size,
        random_state=random_state,
    )
    X_train, X_test, y_train, y_test = make_splits(config)
    return X_train, y_train, X_test, y_test


# Splits par défaut importables directement : from benchmarks.dataset import X_train, X_test, y_train, y_test
X_train, X_test, y_train, y_test = make_splits()

