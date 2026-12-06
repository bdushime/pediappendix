"""Run from the project folder:   python -m pytest -v
Needs models/final_model.joblib (created by: python run.py)."""
import os
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import DataLoader                                     # noqa: E402
from src.preprocessing import MODEL_FEATURES, ClinicalCleaner, Preprocessor  # noqa: E402
from src.validator import CategoryCheck, DataValidator, RangeCheck         # noqa: E402

DATA = "data/raw/pediatric_appendicitis.csv"
MODEL = "models/final_model.joblib"


# --- Own classes: loader and validator ----------------------------------------

def test_loader_missing_file_gives_clear_error():
    with pytest.raises(FileNotFoundError):
        DataLoader("data/raw/does_not_exist.csv").read_rows()


def test_loader_reads_all_rows_with_core_python():
    rows = DataLoader(DATA).read_rows()
    assert len(rows) == 782
    assert isinstance(rows[0], dict)


def test_range_check_flags_impossible_temperature():
    check = RangeCheck("Body_Temperature", 30, 43)
    assert check.run({"Body_Temperature": "26.9"}) is True
    assert check.run({"Body_Temperature": "37.5"}) is False
    assert check.run({"Body_Temperature": None}) is False  # missing is not "out of range"


def test_category_check_flags_unknown_value():
    check = CategoryCheck("Nausea", {"yes", "no"})
    assert check.run({"Nausea": "maybe"}) is True
    assert check.run({"Nausea": "yes"}) is False


def test_validator_finds_the_11_known_problems():
    report = DataValidator().validate(DataLoader(DATA).read_rows())
    counts = report["counts"]
    assert counts["out_of_range"] == 8     # 1 temperature, 2 BMI, 5 blood values
    assert counts["inconsistent"] == 3     # 3 infants taller than 100 cm
    assert counts["complete_rows"] == 0


def test_validator_rejects_file_without_required_columns():
    with pytest.raises(ValueError):
        DataValidator().validate([{"Age": "10"}])


# --- Preprocessing --------------------------------------------------------------

def test_target_and_leakage_columns():
    df = DataLoader(DATA).read_dataframe()
    X, y = Preprocessor().split_features_target(df)
    assert len(X) == len(y) == 781                       # unlabeled child removed
    assert set(y.unique()) == {0, 1}
    assert "Management" not in X.columns and "Length_of_Stay" not in X.columns


def test_cleaner_fixes_impossible_values_and_encodes_text():
    raw = pd.DataFrame([{"Body_Temperature": 26.9, "Nausea": "yes", "Peritonitis": "local",
                         "Stool": "diarrhea", "Age": 0.0, "Height": 164}])
    out = ClinicalCleaner().fit_transform(raw)
    assert list(out.columns) == MODEL_FEATURES
    assert np.isnan(out.loc[0, "Body_Temperature"])      # impossible -> missing
    assert np.isnan(out.loc[0, "Age"])                   # baby taller than 100 cm -> missing
    assert out.loc[0, "Nausea"] == 1 and out.loc[0, "Peritonitis"] == 1
    assert out.loc[0, "Stool_diarrhea"] == 1 and out.loc[0, "Appendix_Diameter_missing"] == 1


# --- Saved model and API ---------------------------------------------------------

@pytest.fixture(scope="module")
def bundle():
    if not os.path.exists(MODEL):
        pytest.skip("Run python run.py first")
    return joblib.load(MODEL)


def test_saved_pipeline_predicts_probabilities_even_with_missing_values(bundle):
    rows = pd.DataFrame([{"CRP": 95, "WBC_Count": 18, "Peritonitis": "local"},
                         {}])                            # second child: nothing known
    proba = bundle["pipeline"].predict_proba(rows)[:, 1]
    assert proba.shape == (2,)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_higher_crp_and_peritonitis_raise_surgery_probability(bundle):
    calm = {"CRP": 2, "WBC_Count": 7, "Peritonitis": "no", "Appendix_on_US": "no"}
    sick = {"CRP": 120, "WBC_Count": 19, "Peritonitis": "generalized",
            "Appendix_on_US": "yes", "Appendix_Diameter": 11}
    proba = bundle["pipeline"].predict_proba(pd.DataFrame([calm, sick]))[:, 1]
    assert proba[1] > proba[0]


@pytest.fixture(scope="module")
def client(bundle):
    from app.main import app
    with TestClient(app) as c:      # "with" runs the startup code that loads the model
        yield c


def test_api_health(client):
    response = client.get("/health")
    assert response.status_code == 200 and response.json()["status"] == "ok"


def test_api_predict_valid(client):
    response = client.post("/predict", json={"Age": 10, "CRP": 80, "Peritonitis": "local"})
    assert response.status_code == 200
    assert response.json()["prediction"] in {"surgery", "conservative"}


def test_api_rejects_invalid_input(client):
    response = client.post("/predict", json={"Body_Temperature": 55, "Nausea": "maybe"})
    assert response.status_code == 422


def test_web_form_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "/predict" in response.text          # the form sends its data to the API
