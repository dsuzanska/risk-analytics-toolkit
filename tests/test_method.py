"""Tests for the choices a model validator would ask about."""

import numpy as np
import pandas as pd
import pytest

from analytics_toolkit import load_config, run_analysis
from analytics_toolkit.cleaning import clean
from analytics_toolkit.config import DatasetConfig, RangeRule, infer_config
from analytics_toolkit.decisions import compare_policies, cutoff
from analytics_toolkit.fairness import gap_test
from analytics_toolkit.findings import all_findings
from analytics_toolkit.modeling import check_target, choose_model
from analytics_toolkit.pdf_report import build_pdf
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def german():
    return run_analysis(load_config(ROOT / "configs" / "german_credit.yaml"))


def test_cleaning_removes_duplicates_and_impossible_values():
    df = pd.DataFrame({"id": [1, 1, 2, 2, 3], "age": [30, 30, 150, 40, 50]})
    cfg = DatasetConfig(name="t", id_columns=["id"], range_rules=[RangeRule("age", 18, 100)])
    out, log = clean(df, cfg)
    assert out["id"].tolist() == [1, 2, 3]
    assert out["age"].isna().tolist() == [False, True, False]
    assert len(log) == 3
    assert df["age"].tolist() == [30, 30, 150, 40, 50]  # input untouched


def test_no_record_is_in_both_training_and_test_set(df, cfg):
    cleaned, _ = clean(df, cfg)
    model = run_analysis(cfg, df, model_kinds=("logistic_regression",)).model
    train_ids = set(cleaned.loc[model.X_train.index, "loan_id"])
    assert train_ids.isdisjoint(cleaned.loc[model.X_test.index, "loan_id"])


def test_protected_attributes_are_not_model_inputs(german):
    for model in german.models.values():
        assert not {"age", "age_group", "foreign_worker", "personal_status_sex"} & set(model.X_train)


def test_protected_attribute_is_dropped_even_if_listed_as_feature():
    cfg = DatasetConfig(name="t", numeric=["x"], categorical=["sex"], protected_attributes=["sex"])
    assert cfg.feature_columns() == ["x"]


def test_challenger_needs_a_material_gain(german):
    lr, gb = german.models["logistic_regression"], german.models["gradient_boosting"]
    old = gb.cv_gini
    try:
        gb.cv_gini = lr.cv_gini + 0.01
        assert choose_model(german.models) is lr
        gb.cv_gini = lr.cv_gini + 0.05
        assert choose_model(german.models) is gb
    finally:
        gb.cv_gini = old


def test_cost_based_cutoff():
    assert cutoff(1) == 0.5 and cutoff(5) == pytest.approx(1 / 6)
    table = compare_policies([1, 0, 0, 1], [0.3, 0.2, 0.1, 0.9], cost_ratio=5)
    assert table["missed_bad"].tolist() == [2, 1, 0]
    assert table["rejected_good"].tolist() == [0, 0, 1]
    assert table["cost_per_100"].tolist() == [250.0, 125.0, 25.0]


def test_gap_test_ignores_small_groups_and_detects_large_gaps():
    def groups(*rows):
        return pd.DataFrame(rows, columns=["n", "flag_rate"])
    assert gap_test(groups((200, 0.5), (9, 0.1))) is None
    assert gap_test(groups((200, 0.50), (200, 0.52)))[1] > 0.05
    gap, p = gap_test(groups((200, 0.6), (200, 0.3)))
    assert gap == pytest.approx(30) and p < 0.001


def test_german_credit_data_and_result(german):
    assert german.n_rows == german.n_clean == 1000
    assert german.target_rate == pytest.approx(0.30)
    assert german.issues.empty
    assert 0.40 < german.best_model.gini < 0.70  # far outside this range = something broke
    assert any("too few test cases" in f.text for f in all_findings(german))


def test_uploaded_file_without_config_runs_end_to_end():
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    df = pd.DataFrame({"client_id": range(300), "x": x, "kind": rng.choice(["a", "b"], 300),
                       "left": np.where(rng.random(300) < 1 / (1 + np.exp(-x)), "yes", "no")})
    df.loc[:4, "left"] = None
    cfg = infer_config(df, target="left")
    cfg.positive_label = "yes"
    assert cfg.id_columns == ["client_id"] and check_target(df, cfg) is None
    res = run_analysis(cfg, df)
    assert res.n_clean == 295
    assert "default" not in " ".join(f.text for f in all_findings(res))
    assert bytes(build_pdf(res).output())[:4] == b"%PDF"


def test_target_with_too_few_cases_is_explained():
    df = pd.DataFrame({"x": range(50), "y": [1] * 3 + [0] * 47})
    assert "3 positive" in check_target(df, DatasetConfig(name="t", numeric=["x"], target="y"))
