import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import config, data
from src.preprocessing import build_imputer, build_pipeline, model_columns


def raw_frame():
    X, y = pytest.importorskip("tests.conftest").make_customers(50, seed=1)
    df = X.copy()
    df["customerID"] = [f"C{i}" for i in range(len(df))]
    df["TotalCharges"] = df["TotalCharges"].astype(str)
    df["Churn"] = np.where(y == 1, "Yes", "No")
    return df


def test_clean_fills_blank_total_charges_for_new_customers():
    df = raw_frame()
    df.loc[0, ["tenure", "TotalCharges"]] = [0, " "]
    df.loc[1, "TotalCharges"] = "not-a-number"
    out = data.clean(df)
    assert out.loc[0, "TotalCharges"] == 0.0
    assert np.isnan(out.loc[1, "TotalCharges"])  # left for the pipeline imputer
    assert set(out["Churn"].unique()) <= {0, 1}


def test_clean_rejects_unknown_target_values():
    df = raw_frame()
    df.loc[0, "Churn"] = "Maybe"
    with pytest.raises(ValueError, match="Target"):
        data.clean(df)


def test_load_raw_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_raw(tmp_path / "missing.csv")
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing expected columns"):
        data.load_raw(bad)


def test_pipeline_output_has_no_missing_values(customers):
    X, y = customers
    X = X.copy()
    X.loc[:10, "MonthlyCharges"] = np.nan
    X.loc[:10, "Contract"] = np.nan
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(X, y)
    Z = pipe[:-1].transform(X)
    assert not Z.isna().any().any()
    assert len(Z) == len(X)


def test_imputer_uses_training_statistics_only(customers):
    X, _ = customers
    imputer = build_imputer()
    from src.features import ChurnFeatureEngineer
    fe = ChurnFeatureEngineer(drop=config.DROP_FEATURES).fit(X)
    imputer.fit(fe.transform(X))
    train_median = fe.transform(X)["MonthlyCharges"].median()
    test = X.head(3).copy()
    test["MonthlyCharges"] = [np.nan, 1000.0, 2000.0]  # extreme test values must not move the median
    out = imputer.transform(fe.transform(test))
    assert out.iloc[0]["MonthlyCharges"] == pytest.approx(train_median)


def test_unseen_category_is_ignored_not_an_error(customers):
    X, y = customers
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(X, y)
    new = X.head(2).copy()
    new["PaymentMethod"] = "Cryptocurrency"
    proba = pipe.predict_proba(new)
    assert proba.shape == (2, 2)


def test_smote_runs_only_during_fit(customers):
    X, y = customers
    pipe = build_pipeline(LogisticRegression(max_iter=500), sampler="smote").fit(X, y)
    assert len(pipe.predict(X)) == len(X)  # no resampling at predict time


def test_encoded_columns_are_numeric_and_named(customers):
    X, y = customers
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(X, y)
    Z = pipe[:-1].transform(X)
    numeric, _ = model_columns()
    assert all(c in Z.columns for c in numeric)
    assert all(np.issubdtype(t, np.number) for t in Z.dtypes)
    assert not any(ch in c for c in Z.columns for ch in "[]<")  # XGBoost-safe names
