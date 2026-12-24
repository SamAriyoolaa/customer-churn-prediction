import json

import pytest

from src import config
from src.predict import InputValidationError, load_model, main, predict_record, read_record, validate_record
from mltoolkit.utils import save_artifact


def test_valid_record_returns_probability_and_label(tiny_bundle, one_customer):
    bundle, _ = tiny_bundle
    out = predict_record(one_customer, bundle)
    assert 0.0 <= out["probability"] <= 1.0
    assert out["prediction"] in (0, 1)
    assert out["label"] in config.CLASS_LABELS
    assert out["prediction"] == int(out["probability"] >= out["threshold"])


def test_prediction_matches_pipeline_on_same_row(tiny_bundle, customers):
    bundle, _ = tiny_bundle
    X, _ = customers
    rec = {k: (v.item() if hasattr(v, "item") else v) for k, v in X.iloc[7].to_dict().items()}
    out = predict_record(rec, bundle)
    expected = bundle["pipeline"].predict_proba(X.iloc[[7]])[0, 1]
    assert out["probability"] == pytest.approx(expected, abs=1e-6)


def test_missing_required_field_raises(tiny_bundle, one_customer):
    bundle, _ = tiny_bundle
    one_customer.pop("tenure")
    with pytest.raises(InputValidationError, match="tenure"):
        predict_record(one_customer, bundle)


def test_non_numeric_value_raises(tiny_bundle, one_customer):
    bundle, _ = tiny_bundle
    one_customer["MonthlyCharges"] = "eighty"
    with pytest.raises(InputValidationError, match="numeric"):
        predict_record(one_customer, bundle)


def test_boolean_for_numeric_raises(tiny_bundle, one_customer):
    bundle, _ = tiny_bundle
    one_customer["tenure"] = True
    with pytest.raises(InputValidationError):
        predict_record(one_customer, bundle)


def test_optional_field_may_be_missing(tiny_bundle, one_customer):
    bundle, _ = tiny_bundle
    one_customer.pop("OnlineBackup")
    assert 0.0 <= predict_record(one_customer, bundle)["probability"] <= 1.0


def test_unseen_category_and_out_of_range_give_warnings(tiny_bundle, one_customer):
    bundle, _ = tiny_bundle
    one_customer["PaymentMethod"] = "Cryptocurrency"
    one_customer["MonthlyCharges"] = 10_000
    out = predict_record(one_customer, bundle)
    joined = " ".join(out["warnings"])
    assert "not seen in training" in joined and "outside the training range" in joined


def test_validate_record_builds_one_row(tiny_bundle, one_customer):
    bundle, _ = tiny_bundle
    frame, _ = validate_record(one_customer, bundle["metadata"]["schema"])
    assert frame.shape[0] == 1


def test_read_record_errors(tmp_path):
    with pytest.raises(InputValidationError):
        read_record(None, None)
    with pytest.raises(InputValidationError):
        read_record(None, "{not json")
    with pytest.raises(InputValidationError):
        read_record(None, "[1, 2]")
    with pytest.raises(FileNotFoundError):
        read_record(str(tmp_path / "nope.json"), None)
    assert read_record(None, '[{"tenure": 3}]') == {"tenure": 3}


def test_load_model_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train the model first"):
        load_model(tmp_path / "missing.joblib")
    bad = tmp_path / "bad.joblib"
    save_artifact({"not": "a bundle"}, bad)
    with pytest.raises(RuntimeError, match="not a valid model bundle"):
        load_model(bad)


def test_cli_success_and_failure(tiny_bundle, one_customer, tmp_path, capsys):
    _, model_path = tiny_bundle
    rec = tmp_path / "rec.json"
    rec.write_text(json.dumps(one_customer))
    assert main(["--input", str(rec), "--model", str(model_path)]) == 0
    assert "probability" in json.loads(capsys.readouterr().out)
    one_customer.pop("Contract")
    rec.write_text(json.dumps(one_customer))
    assert main(["--input", str(rec), "--model", str(model_path)]) == 1


@pytest.mark.skipif(not config.MODEL_PATH.is_file(), reason="trained model not present")
def test_saved_model_scores_example_input():
    record = read_record(str(config.ROOT / "data" / "sample" / "example_input.json"), None)
    out = predict_record(record, load_model())
    assert 0.0 <= out["probability"] <= 1.0
