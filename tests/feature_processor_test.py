"""Feature processor smoke tests."""

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.models.feature_processor import feature_processor


def test_basic_input():
    sample = {
        "person_age": 35,
        "person_income": 65000,
        "person_home_ownership": "RENT",
        "person_emp_length": 8.0,
        "loan_intent": "DEBTCONSOLIDATION",
        "loan_grade": "B",
        "loan_amnt": 15000,
        "loan_int_rate": 10.5,
        "loan_percent_income": 0.23,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 8,
    }

    df = feature_processor.process_input(sample)
    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] == 1
    assert df.shape[1] == len(feature_processor.feature_names)
    assert df.columns.tolist() == feature_processor.feature_names
    assert not df.isnull().any().any()


def test_high_risk_input():
    sample = {
        "person_age": 22,
        "person_income": 28000,
        "person_home_ownership": "RENT",
        "person_emp_length": 1.0,
        "loan_intent": "PERSONAL",
        "loan_grade": "F",
        "loan_amnt": 25000,
        "loan_int_rate": 20.0,
        "loan_percent_income": 0.89,
        "cb_person_default_on_file": "Y",
        "cb_person_cred_hist_length": 2,
    }

    df = feature_processor.process_input(sample)
    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] == 1
    assert not df.isnull().any().any()


def test_low_risk_input():
    sample = {
        "person_age": 45,
        "person_income": 120000,
        "person_home_ownership": "OWN",
        "person_emp_length": 15.0,
        "loan_intent": "HOMEIMPROVEMENT",
        "loan_grade": "A",
        "loan_amnt": 20000,
        "loan_int_rate": 6.5,
        "loan_percent_income": 0.17,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 20,
    }

    df = feature_processor.process_input(sample)
    assert not df.isnull().any().any()


def test_edge_case_inputs():
    sample = {
        "person_age": 30,
        "person_income": 50000,
        "person_home_ownership": "MORTGAGE",
        "person_emp_length": 5.0,
        "loan_intent": "EDUCATION",
        "loan_grade": "C",
        "loan_amnt": 10000,
        "loan_int_rate": 15.0,
        "loan_percent_income": 0.20,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 5,
    }
    df = feature_processor.process_input(sample)
    assert not df.isnull().any().any()

    sample2 = {
        "person_age": 40,
        "person_income": 70000,
        "person_home_ownership": "OWN",
        "person_emp_length": 123.0,
        "loan_intent": "MEDICAL",
        "loan_grade": "B",
        "loan_amnt": 18000,
        "loan_int_rate": 9.0,
        "loan_percent_income": 0.26,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 12,
    }
    df2 = feature_processor.process_input(sample2)
    assert not df2.isnull().any().any()


if __name__ == "__main__":
    test_basic_input()
    print("[PASS] test_basic_input")
    test_high_risk_input()
    print("[PASS] test_high_risk_input")
    test_low_risk_input()
    print("[PASS] test_low_risk_input")
    test_edge_case_inputs()
    print("[PASS] test_edge_case_inputs")
    print("\nAll feature processor tests passed.")
