"""Preprocessing pipeline (fitted on training folds only).

Step order:  features -> impute -> [sampler] -> encode -> model

* Imputation: median for numeric (robust to skew), most frequent for categorical.
* Sampler slot: SMOTENC for the SMOTE variants (it needs imputed but not yet one-hot
  encoded data so synthetic customers get real category values), "passthrough" otherwise.
  imblearn applies samplers only during fit, never at predict time.
* Encoding: one-hot for nominal categoricals (handle_unknown="ignore" so unseen
  categories at inference become all-zero rather than an error); StandardScaler for
  numeric features so the logistic regression penalty treats them comparably. Tree models
  are scale-invariant, so scaling is harmless for them.
* Outliers: tenure, MonthlyCharges and TotalCharges are bounded business quantities with
  no IQR outliers (see the notebook), so no clipping step is needed.
"""
from __future__ import annotations

from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config
from .features import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, ChurnFeatureEngineer
from mltoolkit.utils import onehot_name_combiner


def model_columns() -> tuple[list[str], list[str]]:
    numeric = [c for c in config.NUMERIC_FEATURES + ENGINEERED_NUMERIC if c not in config.DROP_FEATURES]
    categorical = [c for c in config.CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL if c not in config.DROP_FEATURES]
    return numeric, categorical


def build_imputer() -> ColumnTransformer:
    numeric, categorical = model_columns()
    return ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), numeric),
         ("cat", SimpleImputer(strategy="most_frequent"), categorical)],
        remainder="drop", verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_encoder() -> ColumnTransformer:
    numeric, categorical = model_columns()
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False, feature_name_combiner=onehot_name_combiner)
    return ColumnTransformer(
        [("num", StandardScaler(), numeric), ("cat", onehot, categorical)],
        remainder="drop", verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_sampler(kind: str | None):
    if kind is None:
        return "passthrough"
    if kind == "smote":
        numeric, categorical = model_columns()
        cat_idx = list(range(len(numeric), len(numeric) + len(categorical)))
        return SMOTENC(categorical_features=cat_idx, random_state=config.RANDOM_STATE, k_neighbors=5)
    raise ValueError(f"Unknown sampler: {kind}")


def build_pipeline(model, sampler: str | None = None) -> Pipeline:
    return Pipeline([
        ("features", ChurnFeatureEngineer(drop=config.DROP_FEATURES)),
        ("impute", build_imputer()),
        ("sampler", build_sampler(sampler)),
        ("encode", build_encoder()),
        ("model", model),
    ])


def transformed_feature_names(fitted_pipeline) -> list[str]:
    return list(fitted_pipeline.named_steps["encode"].get_feature_names_out())
