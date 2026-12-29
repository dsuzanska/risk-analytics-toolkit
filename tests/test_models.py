import numpy as np
import pandas as pd
import pytest

from analytics_toolkit import run_analysis
from analytics_toolkit.findings import all_findings, key_findings
from analytics_toolkit.modeling import _original_feature, compare_models, ks_statistic
from analytics_toolkit.monitoring import psi_categorical, psi_numeric, status


@pytest.fixture(scope="module")
def res(cfg, df):
    return run_analysis(cfg, df)


def test_both_models_trained_on_same_split(res):
    lr, gb = res.models["logistic_regression"], res.models["gradient_boosting"]
    assert lr.X_test.index.equals(gb.X_test.index)
    assert set(compare_models(res.models)["model"]) == {"Logistic regression", "Gradient boosting"}


def test_importance_covers_source_columns(res, cfg):
    for m in res.models.values():
        assert set(m.importance["feature"]) == set(cfg.feature_columns())
        assert (m.importance["importance"] >= 0).all()


def test_original_feature_mapping():
    feats = ["housing", "housing_type", "age"]
    assert _original_feature("cat__housing_type_own", feats) == "housing_type"
    assert _original_feature("cat__housing_rent", feats) == "housing"
    assert _original_feature("num__age", feats) == "age"


def test_ks_perfect_and_random():
    assert ks_statistic([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert ks_statistic([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.0)


def test_psi_identical_is_zero_and_shift_is_detected():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi_numeric(a, a) == pytest.approx(0.0, abs=1e-9)
    assert psi_numeric(a, rng.normal(0, 1, 5000)) < 0.10
    assert psi_numeric(a, rng.normal(1, 1, 5000)) > 0.25


def test_psi_categorical_handles_new_category():
    ref = pd.Series(["a"] * 50 + ["b"] * 50)
    cur = pd.Series(["a"] * 40 + ["b"] * 40 + ["c"] * 20)
    assert psi_categorical(ref, cur) > 0.25


def test_status_thresholds():
    assert [status(x) for x in (0.05, 0.1, 0.3)] == ["stable", "monitor", "significant shift"]


def test_sample_drift_is_reported(res):
    assert res.psi is not None and res.score_psi is not None
    assert res.psi.set_index("feature").loc["loan_amount", "psi"] >= 0.10


def test_findings_cover_every_section(res):
    sections = {f.section for f in all_findings(res)}
    assert sections == {"data", "risk", "model", "calibration", "monitoring", "fairness"}
    top = key_findings(res)
    assert 1 <= len(top) <= 5 and top[0].priority == 1


def test_pdf_is_written(res, tmp_path):
    from analytics_toolkit.pdf_report import write_pdf
    path = write_pdf(res, tmp_path / "r.pdf")
    assert path.read_bytes()[:4] == b"%PDF" and path.stat().st_size > 20_000
