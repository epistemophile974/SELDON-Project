# SELDON-Project

Implémentations **from scratch** en Python de modèles tabulaires classiques et modernes — **Gradient Boosting**, **XGBoost**, **LightGBM** et un **PFN (Prior-Fitted Network)** — dans le but de comprendre leurs mécanismes internes en profondeur et de les comparer à des baselines modernes, dont **Seldon** (Neuralk AI).

Projet réalisé en vu d'une candidature pour un stage chez **Neuralk AI**.

## Objectifs

- Implémenter les algorithmes de boosting par gradient sans boîtes noires (splits, gradients/hessiennes, régularisation, sous-échantillonnage).
- Construire une version minimale et pédagogique d'un **PFN** pour le tabulaire.
- Établir un protocole de benchmark commun (`fit(X, y)` / `predict(X)`) avec des métriques et temps d'exécution comparables.

## État d'avancement

- [x] **Gradient Boosting (GBM)**
- [x] **XGBoost**
- [ ] **LightGBM**
- [ ] **PFN**

## Limites du projet
- Benchmarks comprend des données propres, loin de la réalité :
-  

## Références & Ressources

#### GBDT & Arbres de décision
- Stanford CS229 — Lecture notes on Decision Trees
- Chen & Guestrin (2016) — "XGBoost: A Scalable Tree Boosting System" (arXiv:1603.02754)
- Ke et al. (2017) — "LightGBM: A Highly Efficient Gradient Boosting Decision Tree" (NeurIPS 2017)

#### PFN & Deep Learning
- Zhang et al. — "Dive into Deep Learning (d2l.ai)"
- Hollmann et al. — "TabPFN"
