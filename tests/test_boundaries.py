"""What happens exactly at a limit, just below it, and with almost no data."""

import numpy as np
import pandas as pd
import pytest

from analytics_toolkit import run_analysis
from analytics_toolkit.calibration import hosmer_lemeshow, score_bands
from analytics_toolkit.cleaning import clean
from analytics_toolkit.config import DatasetConfig, RangeRule
from analytics_toolkit.decisions import compare_policies, cutoff
from analytics_toolkit.fairness import gap_test
from analytics_toolkit.modeling import ModelResult, check_target, choose_model, cv_gain
from analytics_toolkit.monitoring import psi_categorical, psi_numeric, status
from analytics_toolkit.quality import check_quality


# --- PSI ---

@pytest.mark.parametrize("value, expected", [
    (0.0, "stable"), (0.099, "stable"), (0.10, "monitor"), (0.249, "monitor"),
    (0.25, "significant shift"), (float("nan"), "no data"),
])
def test_psi_status_at_the_limits(value, expected):
    assert status(value) == expected


def test_psi_example_from_the_docs():
    assert psi_categorical(["a"] * 50 + ["b"] * 50, ["a"] * 60 + ["b"] * 40) == pytest.approx(0.0405, abs=1e-4)


@pytest.mark.parametrize("new_value", [3, 9])
def test_psi_sees_a_constant_column_move_in_both_directions(new_value):
    assert psi_numeric([5] * 100, [5] * 100) == 0
    assert psi_numeric([5] * 100, [new_value] * 100) > 0.25


def test_psi_does_not_merge_small_counts():
    before, after = [0] * 75 + [1] * 23 + [2] * 2, [0] * 25 + [1] * 73 + [2] * 2
    assert psi_numeric(before, after) == pytest.approx(psi_categorical(before, after))
    assert psi_numeric(before, after) > 0.25


def test_psi_without_values_is_not_called_stable():
    assert np.isnan(psi_numeric([1, 2, 3], [np.nan, np.nan]))
    assert np.isnan(psi_numeric([], [1, 2, 3]))


# --- Cut-off and costs ---

def test_score_exactly_at_the_cutoff_is_rejected():
    limit = cutoff(5)
    table = compare_policies([1, 1], [limit, np.nextafter(limit, 0)], cost_ratio=5)
    assert table["missed_bad"].iloc[-1] == 1


@pytest.mark.parametrize("ratio", [0, -1, -3])
def test_cost_ratio_must_be_positive(ratio):
    with pytest.raises(ValueError, match="greater than 0"):
        cutoff(ratio)


# --- Data quality ---

def test_values_on_the_edge_of_a_range_are_valid():
    cfg = DatasetConfig(name="t", numeric=["age"], range_rules=[RangeRule("age", 18, 100)])
    df = pd.DataFrame({"age": [17.99, 18, 100, 100.01]})
    issue = next(i for i in check_quality(df, cfg) if i.check == "out_of_range")
    assert issue.affected_rows == 2
    assert clean(df, cfg)[0]["age"].isna().tolist() == [True, False, False, True]


@pytest.mark.parametrize("missing, severity", [(20, "low"), (21, "high")])
def test_missing_share_at_the_limit(missing, severity):
    df = pd.DataFrame({"x": [np.nan] * missing + list(range(100 - missing))})
    issues = check_quality(df, DatasetConfig(name="t", numeric=["x"], max_missing_share=0.2))
    assert [i.severity.value for i in issues if i.check == "missing_values"] == [severity]


# --- Model choice ---

def model(name, cv_gini):
    empty = pd.DataFrame()
    return ModelResult(name, None, 0.7, 0.4, 0.3, 0.2, empty, empty, empty, empty,
                       np.array([]), np.array([]), cv_gini=cv_gini)


@pytest.mark.parametrize("challenger, winner", [
    (0.529, "logistic_regression"), (0.530, "gradient_boosting"), (0.531, "gradient_boosting"),
])
def test_challenger_wins_from_a_gain_of_exactly_003(challenger, winner):
    models = {n: model(n, g) for n, g in
              (("logistic_regression", 0.500), ("gradient_boosting", challenger))}
    assert choose_model(models).name == winner


def test_choice_uses_the_same_rounded_gain_as_the_report():
    base, challenger = model("logistic_regression", 0.5004), model("gradient_boosting", 0.5299)
    assert cv_gain(base, challenger) == 0.03
    models = {"logistic_regression": base, "gradient_boosting": challenger}
    assert choose_model(models) is challenger


@pytest.mark.parametrize("positives, allowed", [(19, False), (20, True)])
def test_minimum_number_of_cases(positives, allowed):
    df = pd.DataFrame({"x": range(100), "y": [1] * positives + [0] * (100 - positives)})
    assert (check_target(df, DatasetConfig(name="t", numeric=["x"], target="y")) is None) is allowed


# --- Groups, grades and calibration ---

@pytest.mark.parametrize("size, compared", [(29, False), (30, True)])
def test_smallest_group_that_is_compared(size, compared):
    groups = pd.DataFrame({"n": [200, size], "flag_rate": [0.5, 0.5]})
    assert (gap_test(groups) is not None) is compared


@pytest.mark.parametrize("count, allowed", [(1, False), (2, True), (10, True), (11, False)])
def test_number_of_grades(count, allowed):
    y, p = [0, 1] * 20, np.linspace(0, 1, 40)
    if allowed:
        assert len(score_bands(y, p, count)) == count
    else:
        with pytest.raises(ValueError):
            score_bands(y, p, count)


def test_calibration_test_survives_probabilities_of_zero_and_one():
    y, p = [0] * 50 + [1] * 50, [0.0] * 50 + [1.0] * 50
    assert hosmer_lemeshow(y, p) == pytest.approx(1.0)
    assert hosmer_lemeshow(y[::-1], p) < 0.001


# --- Almost no data ---

def test_two_rows_do_not_crash():
    res = run_analysis(DatasetConfig(name="t", numeric=["x"]), pd.DataFrame({"x": [1.0, 2.0]}))
    assert res.segments["n"].sum() == 2


def test_empty_file_gives_a_clear_message():
    with pytest.raises(ValueError, match="no usable rows"):
        run_analysis(DatasetConfig(name="t", numeric=["x"]), pd.DataFrame({"x": []}))


def test_only_one_outcome_gives_a_clear_message():
    df = pd.DataFrame({"x": range(60), "y": 0})
    with pytest.raises(ValueError, match="0 positive"):
        run_analysis(DatasetConfig(name="t", numeric=["x"], target="y"), df)


def test_recent_sample_without_a_model_column_gives_a_clear_message():
    df = pd.DataFrame({"x": range(60), "y": [0, 1] * 30})
    with pytest.raises(ValueError, match="no column x"):
        run_analysis(DatasetConfig(name="t", numeric=["x"], target="y"), df, current=df[["y"]])
