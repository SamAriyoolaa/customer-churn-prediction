"""Candidate models and hyperparameter search spaces.

Each algorithm is trained twice so the two imbalance strategies can be compared on equal
terms: (a) class weights / scale_pos_weight, (b) SMOTENC oversampling inside the pipeline
(applied to training folds only). Search spaces are deliberately small and documented;
the search uses stratified 3-fold CV scored by average precision.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from . import config
from .preprocessing import build_pipeline, transformed_feature_names

# Ratio of non-churners to churners in the data (73.5% / 26.5%), used by XGBoost's
# scale_pos_weight in the class-weight variant.
SCALE_POS_WEIGHT = 2.77


@dataclass
class ModelSpec:
    name: str
    factory: Callable[[], object]
    param_grid: dict = field(default_factory=dict)
    sampler: str | None = None
    search: str = "random"
    n_iter: int = 8
    imbalance: str = "class weights"

    def build(self):
        return build_pipeline(self.factory(), sampler=self.sampler)


def _lr(weighted: bool):
    return lambda: LogisticRegression(solver="liblinear", max_iter=2000, random_state=config.RANDOM_STATE,
                                      class_weight="balanced" if weighted else None)


def _rf(weighted: bool):
    return lambda: RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=config.RANDOM_STATE,
                                          class_weight="balanced_subsample" if weighted else None)


def _xgb(weighted: bool):
    return lambda: XGBClassifier(n_estimators=300, tree_method="hist", eval_metric="logloss", n_jobs=1,
                                 random_state=config.RANDOM_STATE,
                                 scale_pos_weight=SCALE_POS_WEIGHT if weighted else 1.0)


def _hgb(weighted: bool):
    return lambda: HistGradientBoostingClassifier(random_state=config.RANDOM_STATE, early_stopping=False,
                                                  class_weight="balanced" if weighted else None)


LR_GRID = {"model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0], "model__l1_ratio": [0.0, 1.0]}  # 0 = ridge (L2), 1 = lasso (L1)
RF_GRID = {"model__max_depth": [6, 10, 16, None], "model__min_samples_leaf": [1, 5, 10, 20],
           "model__max_features": ["sqrt", 0.3, 0.5]}
XGB_GRID = {"model__max_depth": [2, 3, 4, 6], "model__learning_rate": [0.02, 0.05, 0.1],
            "model__subsample": [0.7, 0.85, 1.0], "model__colsample_bytree": [0.6, 0.8, 1.0],
            "model__min_child_weight": [1, 5, 10], "model__reg_lambda": [1.0, 5.0, 10.0]}
HGB_GRID = {"model__learning_rate": [0.03, 0.06, 0.1], "model__max_iter": [100, 200, 300],
            "model__max_leaf_nodes": [7, 15, 31], "model__l2_regularization": [0.0, 1.0, 5.0],
            "model__min_samples_leaf": [20, 50, 100]}


def get_model_specs(fitted: dict | None = None) -> list[ModelSpec]:
    specs = []
    for weighted, tag, sampler in ((True, "class weights", None), (False, "SMOTENC", "smote")):
        specs += [
            ModelSpec(f"Logistic Regression ({tag})", _lr(weighted), LR_GRID, sampler, "grid", imbalance=tag),
            ModelSpec(f"Random Forest ({tag})", _rf(weighted), RF_GRID, sampler, "random", 10, tag),
            ModelSpec(f"XGBoost ({tag})", _xgb(weighted), XGB_GRID, sampler, "random", 12, tag),
            ModelSpec(f"HistGradientBoosting ({tag})", _hgb(weighted), HGB_GRID, sampler, "random", 10, tag),
        ]
    return specs


COMPLEXITY = {"Logistic Regression": 0, "HistGradientBoosting": 1, "XGBoost": 1, "Random Forest": 2}


def complexity_rank(name: str) -> int:
    """Lower is simpler: used by the one-standard-error selection rule."""
    return next((rank for prefix, rank in COMPLEXITY.items() if name.startswith(prefix)), 9)


def native_importance(pipeline) -> pd.Series | None:
    """Model-based importance on the encoded features (impurity/gain, or |coef| for linear models)."""
    model = pipeline.named_steps["model"]
    names = transformed_feature_names(pipeline)
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=names).sort_values(ascending=False)
    if hasattr(model, "coef_"):
        return pd.Series(abs(model.coef_.ravel()), index=names).sort_values(ascending=False)
    return None


def linear_coefficients(pipeline) -> pd.DataFrame | None:
    """Signed coefficients and odds ratios (per standard deviation for numeric inputs)."""
    model = pipeline.named_steps["model"]
    if not hasattr(model, "coef_"):
        return None
    import numpy as np
    coef = pd.Series(model.coef_.ravel(), index=transformed_feature_names(pipeline))
    out = pd.DataFrame({"coefficient": coef, "odds_ratio": np.exp(coef)})
    return out.reindex(coef.abs().sort_values(ascending=False).index)
