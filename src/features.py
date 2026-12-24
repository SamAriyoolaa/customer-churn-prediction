"""Domain feature engineering for telecom churn.

`ChurnFeatureEngineer` is stateless (it learns nothing from the data), so it is safe to
apply before the train/validation split; it still lives in the Pipeline so inference
applies exactly the same logic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CONTRACT_MONTHS = {"Month-to-month": 1, "One year": 12, "Two year": 24}
ADD_ON_SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
TENURE_BINS = [-np.inf, 6, 12, 24, 48, np.inf]
TENURE_LABELS = ["0-6m", "7-12m", "13-24m", "25-48m", "49m+"]

ENGINEERED_NUMERIC = [
    "contract_months", "clv_committed", "charge_drift", "num_services", "num_streaming",
    "monthly_charge_per_service", "has_protection_bundle", "is_auto_pay", "fiber_without_support",
]
# Computed for the business analysis only (value at risk); not a model input because it is an
# exact multiple of MonthlyCharges and would add perfect multicollinearity (infinite VIF).
BUSINESS_ONLY = ["clv_12m_projection"]
ENGINEERED_CATEGORICAL = ["tenure_bucket"]


def _yes(series: pd.Series) -> pd.Series:
    return (series.astype(str) == "Yes").astype(int)


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds customer-value, contract and service-usage features.

    Customer lifetime value (CLV) is represented three ways:
    * TotalCharges (raw input) is the historical CLV: revenue collected so far.
    * clv_committed: MonthlyCharges x contract_months, the revenue locked in by the contract term.
    * clv_12m_projection: MonthlyCharges x 12, the revenue at risk over the next year
      (business reporting only, see BUSINESS_ONLY).

    * contract_months: commitment length (1, 12 or 24 months).
    * charge_drift: MonthlyCharges - TotalCharges / tenure; positive means the bill went up
      relative to the customer's historical average (0 for brand-new customers).
    * num_services / num_streaming: breadth of service usage (stickiness).
    * monthly_charge_per_service: price paid per service held (perceived value for money).
    * has_protection_bundle: OnlineSecurity and TechSupport both held.
    * is_auto_pay: automatic bank transfer or credit card payment.
    * fiber_without_support: fiber internet without tech support (a known complaint driver).
    * tenure_bucket: lifecycle stage.
    """

    def __init__(self, drop: list[str] | None = None):
        self.drop = drop

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ChurnFeatureEngineer expects a pandas DataFrame.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ChurnFeatureEngineer expects a pandas DataFrame.")
        X = X.copy()
        tenure = pd.to_numeric(X["tenure"], errors="coerce")
        monthly = pd.to_numeric(X["MonthlyCharges"], errors="coerce")
        total = pd.to_numeric(X["TotalCharges"], errors="coerce")

        X["contract_months"] = X["Contract"].map(CONTRACT_MONTHS).astype(float)
        X["clv_committed"] = monthly * X["contract_months"]
        X["clv_12m_projection"] = monthly * 12
        avg_monthly_spend = (total / tenure.where(tenure > 0)).fillna(monthly)
        X["charge_drift"] = monthly - avg_monthly_spend

        internet = (X["InternetService"].astype(str) != "No").astype(int)
        phone = _yes(X["PhoneService"])
        multi = _yes(X["MultipleLines"])
        add_ons = sum(_yes(X[c]) for c in ADD_ON_SERVICES)
        X["num_services"] = phone + multi + internet + add_ons
        X["num_streaming"] = _yes(X["StreamingTV"]) + _yes(X["StreamingMovies"])
        X["monthly_charge_per_service"] = monthly / X["num_services"].clip(lower=1)
        X["has_protection_bundle"] = (_yes(X["OnlineSecurity"]) & _yes(X["TechSupport"])).astype(int)
        X["is_auto_pay"] = X["PaymentMethod"].astype(str).str.contains("automatic", case=False).astype(int)
        X["fiber_without_support"] = ((X["InternetService"].astype(str) == "Fiber optic")
                                      & (X["TechSupport"].astype(str) == "No")).astype(int)
        X["tenure_bucket"] = pd.cut(tenure, bins=TENURE_BINS, labels=TENURE_LABELS).astype(object)
        X = X.drop(columns=BUSINESS_ONLY)
        if self.drop:
            X = X.drop(columns=[c for c in self.drop if c in X.columns])
        return X

    def get_feature_names_out(self, input_features=None):
        drop = set(self.drop or [])
        names = list(self.feature_names_in_) + ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL
        return np.asarray([c for c in names if c not in drop], dtype=object)
