import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import root_mean_squared_error

from benchmarks.dataset import X_test, X_train, y_test, y_train
from models.xgboosting import XGBoost


def evaluate_param(X_train, y_train, X_test, y_test, base_params, param_name, values, seed=42):
    train_rmse = []
    test_rmse = []
    fit_times = []

    for val in values:
        params = dict(base_params)
        params[param_name] = val
        model = XGBoost(**params, random_state=seed)

        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_times.append(time.perf_counter() - t0)

        pred_train = np.asarray(model.predict(X_train), dtype=float)
        pred_test = np.asarray(model.predict(X_test), dtype=float)

        train_rmse.append(float(root_mean_squared_error(y_train, pred_train)))
        test_rmse.append(float(root_mean_squared_error(y_test, pred_test)))

    return {
        "values": values,
        "train_rmse": train_rmse,
        "test_rmse": test_rmse,
        "fit_times": fit_times,
    }


def plot_hyperparameters_analysis(results, baseline_rmse, out_path="xgboost_hyperparameters_analysis.png"):
    n = len(results)
    fig, axes = plt.subplots(n, 2, figsize=(12, 3.5 * n), constrained_layout=True)
    if n == 1:
        axes = np.array([axes])

    for i, (param_name, res) in enumerate(results):
        values = res["values"]
        x = np.arange(len(values))
        labels = [str(v) for v in values]

        ax_rmse = axes[i, 0]
        ax_rmse.plot(x, res["train_rmse"], marker="o", label="Train RMSE")
        ax_rmse.plot(x, res["test_rmse"], marker="s", label="Test RMSE")
        ax_rmse.axhline(
            baseline_rmse,
            linestyle="--",
            color="gray",
            label=f"Baseline moyenne ({baseline_rmse:.3f})",
        )
        ax_rmse.set_title(f"{param_name} — RMSE")
        ax_rmse.set_xlabel(param_name)
        ax_rmse.set_ylabel("RMSE")
        ax_rmse.set_xticks(x)
        ax_rmse.set_xticklabels(labels)
        ax_rmse.grid(True, alpha=0.3)
        ax_rmse.legend()

        ax_time = axes[i, 1]
        ax_time.bar(x, res["fit_times"], width=0.55)
        ax_time.set_title(f"{param_name} — Temps d'entraînement")
        ax_time.set_xlabel(param_name)
        ax_time.set_ylabel("Secondes")
        ax_time.set_xticks(x)
        ax_time.set_xticklabels(labels)
        ax_time.grid(True, axis="y", alpha=0.3)

    if out_path:
        fig.savefig(out_path, dpi=150)
    plt.show()


def main():
    y_train_arr = np.asarray(y_train, dtype=float)
    y_test_arr = np.asarray(y_test, dtype=float)

    baseline_pred = np.full(len(y_test_arr), np.mean(y_train_arr), dtype=float)
    baseline_rmse = float(root_mean_squared_error(y_test_arr, baseline_pred))

    base_params = {
        "alpha": 0.05,
        "n_estimators": 80,
        "max_depth": 2,
        "reg_lambda": 1.0,
        "gamma": 0.0,
        "colsample": 0.75,
    }

    grids = [
        ("alpha", [0.01, 0.03, 0.05, 0.1, 0.2]),
        ("n_estimators", [20, 40, 80, 120, 180]),
        ("max_depth", [1, 2, 3, 4]),
        ("reg_lambda", [0.0, 1.0, 5.0, 10.0, 25.0]),
        ("gamma", [0.0, 0.1, 0.5, 1.0, 2.0]),
        ("colsample", [0.25, 0.5, 0.75, 1.0]),
    ]

    results = []
    print(f"Baseline moyenne (Test RMSE) : {baseline_rmse:.4f}\n")

    for param_name, values in grids:
        res = evaluate_param_curve(
            X_train, y_train_arr, X_test, y_test_arr, base_params, param_name, values
        )
        results.append((param_name, res))

        best_idx = int(np.argmin(res["test_rmse"]))
        print(
            f"{param_name:<14} meilleur={values[best_idx]} "
            f"(test_rmse={res['test_rmse'][best_idx]:.4f}, "
            f"train_rmse={res['train_rmse'][best_idx]:.4f}, "
            f"fit={res['fit_times'][best_idx]:.2f}s)"
        )

    plot_hyperparameters_analysis(results, baseline_rmse)
