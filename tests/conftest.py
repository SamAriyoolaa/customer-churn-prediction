"""Shared fixtures: a small synthetic customer table and a tiny trained model bundle.

Tests never need the real dataset, so they run in seconds in CI.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402

YES_NO = ["Yes", "No"]


def make_customers(n: int = 300, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.2])

    def addon():
        vals = rng.choice(YES_NO, n)
        return np.where(internet == "No", "No internet service", vals)

    phone = rng.choice(YES_NO, n, p=[0.9, 0.1])
    tenure = rng.integers(0, 73, n)
    monthly = np.round(rng.uniform(18, 118, n), 2)
    df = pd.DataFrame({
        "SeniorCitizen": rng.integers(0, 2, n),
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": np.round(monthly * tenure * rng.uniform(0.9, 1.1, n), 2),
        "gender": rng.choice(["Male", "Female"], n),
        "Partner": rng.choice(YES_NO, n),
        "Dependents": rng.choice(YES_NO, n),
        "PhoneService": phone,
        "MultipleLines": np.where(phone == "No", "No phone service", rng.choice(YES_NO, n)),
        "InternetService": internet,
        "OnlineSecurity": addon(), "OnlineBackup": addon(), "DeviceProtection": addon(),
        "TechSupport": addon(), "StreamingTV": addon(), "StreamingMovies": addon(),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2]),
        "PaperlessBilling": rng.choice(YES_NO, n),
        "PaymentMethod": rng.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)",
                                     "Credit card (automatic)"], n),
    })
    logit = -1.0 + 1.5 * (df["Contract"] == "Month-to-month") - 0.03 * df["tenure"] + 0.6 * (internet == "Fiber optic")
    y = pd.Series((rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int), name="Churn")
    return df, y


@pytest.fixture
def customers():
    return make_customers()


@pytest.fixture
def one_customer():
    X, _ = make_customers(5, seed=3)
    rec = X.iloc[0].to_dict()
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in rec.items()}


@pytest.fixture
def tiny_bundle(customers, tmp_path):
    """A real (small) pipeline + metadata saved exactly like src/train.py saves it."""
    from sklearn.linear_model import LogisticRegression

    from src.preprocessing import build_pipeline
    from src.train import raw_schema
    from mltoolkit.utils import save_artifact

    X, y = customers
    pipe = build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), sampler=None).fit(X, y)
    bundle = {"pipeline": pipe, "threshold": 0.5,
              "metadata": {"model_name": "test-lr", "schema": raw_schema(X)}}
    path = tmp_path / "model.joblib"
    save_artifact(bundle, path)
    return bundle, path
