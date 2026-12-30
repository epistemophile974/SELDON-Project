from enum import IntEnum
import numpy as np


class Inequality(IntEnum):
    LT = 0  # <
    LE = 1  # <=
    GT = 2  # >
    GE = 3  # >=


def verify_constraint(components, inequalities, x, thetas):
    #Verifie qu'un point x satisfait une liste de contraintes (component, inequality, theta)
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


def apply_split(X, Y, component, inequality, theta):
    #Sépare (X, y) en deux sous-ensembles selon une contrainte unique
    X = np.asarray(X)
    Y = np.asarray(Y, dtype=float)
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

    return (X[mask], Y[mask]), (X[~mask], Y[~mask])

def mse_cost(y, predictions=None):
    y = np.asarray(y, dtype=float)
    if len(y) == 0:
        return 0.0
    pred = np.mean(y) if predictions is None else np.asarray(predictions, dtype=float)
    return float(np.mean((y - pred) ** 2))


def split_gain(y_parent, y_left, y_right, cost=mse_cost):
    n = len(y_parent)
    n_l, n_r = len(y_left), len(y_right)
    if n == 0 or n_l == 0 or n_r == 0:
        return 0.0

    parent_c = cost(y_parent)
    child_c = (n_l / n) * cost(y_left) + (n_r / n) * cost(y_right)
    return float(parent_c - child_c)


class DecisionTreeNode:
    def __init__(self, datapoints, targets, theta=None, component=None, inequality=None, left=None, right=None):
        self.datapoints = np.asarray(datapoints)
        self.targets = np.asarray(targets, dtype=float)
        self.theta = theta
        self.component = component
        self.inequality = inequality
        self.left = left
        self.right = right
        self.prediction = float(np.mean(self.targets)) if len(self.targets) > 0 else 0.0

    def is_leaf(self):
        return self.left is None and self.right is None

    def best_split(self, inequality=Inequality.LE):
        #Recherche exhaustive (component, theta) maximisant le gain
        X, y = self.datapoints, self.targets
        if len(y) < 2:
            return None

        n_samples, n_features = X.shape
        best_gain = 0.0
        best = None

        for comp in range(n_features):
            values = np.unique(X[:, comp])
            if len(values) < 2:
                continue
            thresholds = (values[:-1] + values[1:]) / 2.0
            for th in thresholds:
                (_, y_l), (_, y_r) = apply_split(X, y, comp, inequality, th)
                if len(y_l) == 0 or len(y_r) == 0:
                    continue
                g = split_gain(y, y_l, y_r)
                if g > best_gain:
                    best_gain = g
                    best = (comp, inequality, float(th), g)

        return best

    def predict_one(self, x):
        current = self

        while not current.is_leaf():
            if verify_constraint([current.component], [current.inequality], x, [current.theta]):
                current = current.left
            else:
                current = current.right

        return current.prediction

    def predict(self, X):
        return [self.predict_one(x) for x in X]


def build_tree(X, y, depth=0, max_depth=3, min_samples_split=2): #max_depth très important -> prendre en compte le noise dans les data et par de surapprentissage
    X = np.asarray(X)
    y = np.asarray(y, dtype=float)
    node = DecisionTreeNode(datapoints=X, targets=y)

    if depth >= max_depth or len(y) < min_samples_split:
        return node

    split = node.best_split(inequality=Inequality.LE)
    if split is None:
        return node

    comp, ineq, th, _ = split
    (X_l, y_l), (X_r, y_r) = apply_split(X, y, comp, ineq, th)

    node.component = comp
    node.inequality = ineq
    node.theta = th
    node.left = build_tree(X_l, y_l, depth + 1, max_depth, min_samples_split)
    node.right = build_tree(X_r, y_r, depth + 1, max_depth, min_samples_split)
    return node

T = build_tree([[4], [5]], [8,7])
print(T.predict([[4], [5]]))

#Bootstrap Aggregating -> environ seulement 63,2% des des datapoints apparaissent dans un tirage de taille n pour n grand
#Permet d'éviter la grande variance que procure un unique arbre...

class GradientBoosting():
    def __init__(self, alpha = 0.01, n_estimators = 10, max_depth = 3):
        self.alpha = alpha
        self.n_estimators = n_estimators
        self.max_depth = max_depth

    def fit(self, X, y):
        self.X = np.asarray(X)
        self.y = np.asarray(y, dtype=float)

        self.f0 = float(np.mean(self.y))
        self.trees = []
        self.f_curr = np.asarray([self.f0 for _ in range(len(self.y))])

        while len(self.trees) < self.n_estimators:
            gradient = self.f_curr - self.y #en choisissant une MSE
            tree = build_tree(self.X, -gradient, 0, self.max_depth)
            self.trees.append(tree)

            self.f_curr += self.alpha * np.asarray(tree.predict(self.X))

        return self

    def predict(self, X):
        if not hasattr(self, "trees") or not hasattr(self, "f0"):
            raise RuntimeError("Le modèle doit être entraîné avec fit(X, y) avant predict(X).")

        X = np.asarray(X)
        predictions = np.asarray([self.f0 for _ in range(len(X))], dtype=float)

        for tree in self.trees:
            predictions += self.alpha * np.asarray(tree.predict(X), dtype=float)

        return predictions
