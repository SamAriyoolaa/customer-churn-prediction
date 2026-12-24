import numpy as np
import pandas as pd
import pytest

from src.features import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, ChurnFeatureEngineer


def base_row(**overrides):
    row = {
        "SeniorCitizen": 0, "tenure": 10, "MonthlyCharges": 80.0, "TotalCharges": 700.0, "gender": "Male",
        "Partner": "Yes", "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "Yes",
        "InternetService": "Fiber optic", "OnlineSecurity": "Yes", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Credit card (automatic)",
    }
    row.update(overrides)
    return pd.DataFrame([row])


def transform(df, drop=None):
    fe = ChurnFeatureEngineer(drop=drop)
    return fe.fit(df).transform(df)


def test_customer_value_features():
    out = transform(base_row()).iloc[0]
    assert out["contract_months"] == 1
    assert out["clv_committed"] == pytest.approx(80.0)
    assert out["charge_drift"] == pytest.approx(10.0)  # 80 - 700 / 10
    two_year = transform(base_row(Contract="Two year")).iloc[0]
    assert two_year["clv_committed"] == pytest.approx(80.0 * 24)


def test_business_only_projection_is_not_a_model_input():
    assert "clv_12m_projection" not in transform(base_row()).columns


def test_service_usage_counts():
    out = transform(base_row()).iloc[0]
    # phone + multiple lines + internet + OnlineSecurity + StreamingTV + StreamingMovies
    assert out["num_services"] == 6
    assert out["num_streaming"] == 2
    assert out["monthly_charge_per_service"] == pytest.approx(80.0 / 6)
    assert out["has_protection_bundle"] == 0
    assert out["is_auto_pay"] == 1
    assert out["fiber_without_support"] == 1


def test_new_customer_has_no_division_by_zero():
    out = transform(base_row(tenure=0, TotalCharges=0.0)).iloc[0]
    assert out["charge_drift"] == pytest.approx(0.0)
    assert np.isfinite(out[ENGINEERED_NUMERIC].astype(float)).all()


def test_customer_without_services_is_safe():
    row = base_row(PhoneService="No", MultipleLines="No phone service", InternetService="No",
                   OnlineSecurity="No internet service", OnlineBackup="No internet service",
                   DeviceProtection="No internet service", TechSupport="No internet service",
                   StreamingTV="No internet service", StreamingMovies="No internet service")
    out = transform(row).iloc[0]
    assert out["num_services"] == 0
    assert out["monthly_charge_per_service"] == pytest.approx(80.0)  # divided by max(services, 1)


@pytest.mark.parametrize("tenure,bucket", [(0, "0-6m"), (6, "0-6m"), (7, "7-12m"), (24, "13-24m"), (48, "25-48m"), (72, "49m+")])
def test_tenure_buckets(tenure, bucket):
    assert transform(base_row(tenure=tenure)).iloc[0]["tenure_bucket"] == bucket


def test_contract_lengths():
    for contract, months in (("Month-to-month", 1), ("One year", 12), ("Two year", 24)):
        assert transform(base_row(Contract=contract)).iloc[0]["contract_months"] == months


def test_drop_and_feature_names_match_columns():
    df = base_row()
    fe = ChurnFeatureEngineer(drop=["gender"]).fit(df)
    out = fe.transform(df)
    assert "gender" not in out.columns
    assert list(fe.get_feature_names_out()) == list(out.columns)
    assert set(ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL) <= set(out.columns)


def test_rejects_non_dataframe():
    with pytest.raises(TypeError):
        ChurnFeatureEngineer().fit(np.zeros((2, 3)))
