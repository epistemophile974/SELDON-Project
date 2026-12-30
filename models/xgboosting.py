from enum import IntEnum
import numpy as np


class Inequality(IntEnum):
    LT = 0  # <
    LE = 1  # <=
    GT = 2  # >
    GE = 3  # >=


def verify_constraint(components, inequalities, x, thetas):
    # Vérifie qu'un point x satisfait une liste de contraintes (component, inequality, theta)
    for comp, ineq, th in zip(components, inequalities, thetas):
        val = x[comp]
        if ineq == Inequality.LT and not (val < th):
            return False
        if ineq == Inequality.LE and not (val <= th):
            return False
        if ineq == Inequality.GT and not (val > th):
            return False
        if ineq == Inequality.GE and not (val >= th):
            return False
    return True


def apply_split(X, Y, g, h, component, inequality, theta):
    # Sépare (X, y, g, h) en deux sous-ensembles selon une contrainte unique
    X = np.asarray(X)
    Y = np.asarray(Y, dtype=float)
    g = np.asarray(g, dtype=float)
    h = np.asarray(h, dtype=float)
    col = X[:, component]

    if inequality == Inequality.LT:
        mask = col < theta
    elif inequality == Inequality.LE:
        mask = col <= theta
    elif inequality == Inequality.GT:
        mask = col > theta
    elif inequality == Inequality.GE:
        mask = col >= theta
    else:
        raise ValueError(f"Inégalité inconnue : {inequality}")

    return (X[mask], Y[mask], g[mask], h[mask]), (X[~mask], Y[~mask], g[~mask], h[~mask])


def xgb_leaf_weight(g, h, reg_lambda):
    return -np.sum(g) / (np.sum(h) + reg_lambda)


def xgb_split_gain(g_p, h_p, g_l, h_l, g_r, h_r, reg_lambda, gamma):
    return 0.5 * (
        (np.sum(g_l)) ** 2 / (np.sum(h_l) + reg_lambda)
        + (np.sum(g_r)) ** 2 / (np.sum(h_r) + reg_lambda)
        - (np.sum(g_p)) ** 2 / (np.sum(h_p) + reg_lambda)
    ) - gamma


class DecisionTreeNode:
    def __init__(
        self,
        datapoints,
        targets,
        g,
        h,
        reg_lambda,
        gamma,
        feature_indices=None,
        theta=None,
        component=None,
        inequality=None,
        left=None,
        right=None,
    ):
        self.datapoints = np.asarray(datapoints)
        self.targets = np.asarray(targets, dtype=float)
        self.theta = theta
        self.component = component
        self.inequality = inequality
        self.left = left
        self.right = right
        self.g = np.asarray(g, dtype=float)
        self.h = np.asarray(h, dtype=float)
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.feature_indices = (
            np.arange(self.datapoints.shape[1])
            if feature_indices is None
            else np.asarray(feature_indices, dtype=int)
        )
        self.prediction = xgb_leaf_weight(self.g, self.h, self.reg_lambda)

    def is_leaf(self):
        return self.left is None and self.right is None

    def best_split(self, inequality=Inequality.LE):
        # Recherche (component, theta) maximisant le gain sur les colonnes tirées pour l'arbre
        X, y = self.datapoints, self.targets
        if len(y) < 2:
            return None

        best_gain = 0.0
        best = None

        for comp in self.feature_indices:
            values = np.unique(X[:, comp])
            if len(values) < 2:
                continue
            thresholds = (values[:-1] + values[1:]) / 2.0
            for th in thresholds:
                (_, y_l, g_l, h_l), (_, y_r, g_r, h_r) = apply_split(
                    X, y, self.g, self.h, comp, inequality, th
                )
                if len(y_l) == 0 or len(y_r) == 0:
                    continue
                gain = xgb_split_gain(
                    self.g, self.h, g_l, h_l, g_r, h_r, self.reg_lambda, self.gamma
                )
                if gain > best_gain:
                    best_gain = gain
                    best = (int(comp), inequality, float(th), gain)

        return best

    def predict_one(self, x):
        current = self

        while not current.is_leaf():
            if verify_constraint(
                [current.component], [current.inequality], x, [current.theta]
            ):
                current = current.left
            else:
                current = current.right

        return current.prediction

    def predict(self, X):
        return [self.predict_one(x) for x in X]


def build_xgb_tree(
    X,
    y,
    g,
    h,
    gamma,
    reg_lambda,
    feature_indices=None,
    depth=0,
    max_depth=3,
    min_samples_split=2,
):
    X = np.asarray(X)
    y = np.asarray(y, dtype=float)

    node = DecisionTreeNode(
        datapoints=X,
        targets=y,
        g=g,
        h=h,
        reg_lambda=reg_lambda,
        gamma=gamma,
        feature_indices=feature_indices,
    )

    if depth >= max_depth or len(y) < min_samples_split:
        return node

    split = node.best_split(inequality=Inequality.LE)
    if split is None:
        return node

    comp, ineq, th, _ = split
    (X_l, y_l, g_l, h_l), (X_r, y_r, g_r, h_r) = apply_split(
        X, y, g, h, comp, ineq, th
    )

    node.component = comp
    node.inequality = ineq
    node.theta = th
    node.left = build_xgb_tree(
        X_l,
        y_l,
        g_l,
        h_l,
        gamma,
        reg_lambda,
        feature_indices=feature_indices,
        depth=depth + 1,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
    )
    node.right = build_xgb_tree(
        X_r,
        y_r,
        g_r,
        h_r,
        gamma,
        reg_lambda,
        feature_indices=feature_indices,
        depth=depth + 1,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
    )
    return node


class XGBoost:
    def __init__(
        self,
        alpha=0.01,
        n_estimators=10,
        max_depth=3,
        gamma=0.0,
        colsample=1.0,
        reg_lambda=0.1,
        random_state=None,
    ):
        self.alpha = alpha
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.gamma = gamma
        self.colsample = colsample
        self.reg_lambda = reg_lambda
        self.random_state = random_state

    def fit(self, X, y):
        self.X = np.asarray(X)
        self.y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)

        n_features = self.X.shape[1]
        k = max(1, int(np.ceil(self.colsample * n_features)))

        self.f0 = float(np.mean(self.y))
        self.trees = []
        self.f_curr = np.full(len(self.y), self.f0, dtype=float)

        while len(self.trees) < self.n_estimators:
            gradient = self.f_curr - self.y  # MSE
            hessien = np.ones_like(self.y)  # MSE

            tree_features = rng.choice(n_features, size=k, replace=False)
            tree = build_xgb_tree(
                self.X,
                self.y,
                gradient,
                hessien,
                self.gamma,
                self.reg_lambda,
                feature_indices=tree_features,
                depth=0,
                max_depth=self.max_depth,
            )
            self.trees.append(tree)

            self.f_curr += self.alpha * np.asarray(tree.predict(self.X), dtype=float)

        return self

    def predict(self, X):
        if not hasattr(self, "trees") or not hasattr(self, "f0"):
            raise RuntimeError(
                "Le modèle doit être entraîné avec fit(X, y) avant predict(X)."
            )

        X = np.asarray(X)
        predictions = np.full(len(X), self.f0, dtype=float)

        for tree in self.trees:
            predictions += self.alpha * np.asarray(tree.predict(X), dtype=float)

        return predictions
