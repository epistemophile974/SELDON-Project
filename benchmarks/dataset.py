import numpy as np

rng = np.random.default_rng(42)

n_samples, n_features = 400, 8
X = rng.normal(size=(n_samples, n_features))
y = (
    3.0 * np.sin(X[:, 0])
    + 2.0 * (X[:, 1] ** 2)
    - 1.5 * X[:, 2]
    + rng.normal(scale=0.5, size=n_samples)
)
