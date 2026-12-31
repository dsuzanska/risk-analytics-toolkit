"""A fresh run must give the numbers that the README and docs state."""

import importlib.util

import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from analytics_toolkit import load_config, run_analysis
from tests.conftest import ROOT


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def german():
    return run_analysis(load_config(ROOT / "configs" / "german_credit.yaml"))


def test_model_results(german):
    lr, gb = german.models["logistic_regression"], german.models["gradient_boosting"]
    found = [lr.cv_gini, lr.gini, lr.auc, gb.cv_gini, gb.gini]
    assert found == pytest.approx([0.581, 0.551, 0.776, 0.580, 0.566], abs=0.01)
    assert german.best_model is lr


def test_calibration_and_costs(german):
    assert german.hl_pvalue == pytest.approx(0.09, abs=0.02)
    assert german.ece == pytest.approx(0.077, abs=0.01)
    assert german.bands["observed"].tolist() == pytest.approx([0.05, 0.15, 0.37, 0.25, 0.68], abs=0.02)
    assert german.decisions["cost_per_100"].tolist() == pytest.approx([150, 89, 53], abs=2)


def test_second_run_gives_the_same_scores(german):
    again = run_analysis(german.config)
    for name, model in german.models.items():
        assert (again.models[name].scores == model.scores).all()


def test_auc_example_from_the_docs():
    assert roc_auc_score([1, 1, 0, 0], [0.9, 0.4, 0.5, 0.1]) == 0.75


@pytest.mark.parametrize("name, options, file", [
    ("make_sample_data", {}, "credit_sample"),
    ("make_sample_data", {"rows": 1000, "seed": 11, "recent": True}, "credit_sample_recent"),
    ("make_transactions", {}, "transactions_sample"),
])
def test_scripts_recreate_the_synthetic_data(name, options, file, tmp_path):
    fresh = tmp_path / "fresh.csv"
    script(name).make(**options).to_csv(fresh, index=False)
    stored = pd.read_csv(ROOT / "data" / "sample" / f"{file}.csv")
    pd.testing.assert_frame_equal(pd.read_csv(fresh), stored)
