# SELDON-Project

Implémentations **from scratch** (Python/NumPy) de modèles tabulaires classiques et modernes — **Gradient Boosting**, **XGBoost**, **LightGBM** et un **PFN (Prior-Fitted Network)** — dans le but de comprendre leurs mécanismes internes en profondeur et de les comparer à des baselines modernes, dont **Seldon** (Neuralk AI).

Projet réalisé dans le cadre de la préparation de mon stage chez **Neuralk AI**.

## Objectifs

- Implémenter les algorithmes de boosting par gradient sans boîtes noires (splits, gradients/hessiennes, régularisation, sous-échantillonnage).
- Construire une version minimale et pédagogique d'un **PFN** pour le tabulaire.
- Établir un protocole de benchmark commun (`fit(X, y)` / `predict(X)`) avec des métriques et temps d'exécution comparables.

## État d'avancement

- [x] **Gradient Boosting (GBM)** — régression MSE, arbres de décision maison
- [x] **XGBoost** — ordre 2 (gradients/hessiennes), régularisation $\lambda$ et $\gamma$, `colsample_bytree`, `random_state`
- [ ] **LightGBM** — à venir (histogrammes / stratégie *leaf-wise*)
- [ ] **PFN** — à venir (inférence en contexte)
- [ ] **Benchmarks** — comparaison synthétique vs `scikit-learn` et **Seldon** (Neuralk AI)

