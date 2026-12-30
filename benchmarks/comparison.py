from dataclasses import dataclass
import time
import numpy as np


@dataclass
class BenchRow:
    model: str
    rmse_train: float | None
    rmse_test: float
    fit_s: float
    predict_s: float


def run_benchmark(models: dict, X_train, y_train, X_test, y_test, *, skip_train_eval=()):
    rows = []
    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        preds_test = np.asarray(model.predict(X_test), dtype=float)
        predict_s = time.perf_counter() - t0

        rmse_test = float(np.sqrt(np.mean((y_test - preds_test) ** 2)))

        if name in skip_train_eval:
            rmse_train = None
        else:
            preds_train = np.asarray(model.predict(X_train), dtype=float)
            rmse_train = float(np.sqrt(np.mean((y_train - preds_train) ** 2)))

        rows.append(BenchRow(name, rmse_train, rmse_test, fit_duration, predict_duration))
    return rows
