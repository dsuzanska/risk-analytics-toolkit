import pandas as pd

from analytics_toolkit.config import DatasetConfig, RangeRule
from analytics_toolkit.quality import check_quality, issues_frame


def checks(issues):
    return {(i.check, i.column) for i in issues}


def test_sample_data_planted_problems_are_found(df, cfg):
    found = checks(check_quality(df, cfg))
    assert ("out_of_range", "age") in found
    assert ("out_of_range", "loan_amount") in found
    assert ("duplicate_rows", None) in found
    assert ("duplicate_id", "loan_id") in found
    assert ("missing_values", "monthly_income") in found


def test_missing_config_column_is_high_severity():
    cfg = DatasetConfig(name="t", numeric=["a", "b"])
    issues = check_quality(pd.DataFrame({"a": [1, 2]}), cfg)
    assert any(i.check == "missing_column" and i.column == "b" and i.severity == "high"
               for i in issues)


def test_range_rule_counts_rows():
    cfg = DatasetConfig(name="t", numeric=["x"], range_rules=[RangeRule("x", min=0, max=10)])
    issues = check_quality(pd.DataFrame({"x": [-1, 5, 11, 3]}), cfg)
    rng = [i for i in issues if i.check == "out_of_range"]
    assert rng[0].affected_rows == 2


def test_clean_data_has_no_findings():
    cfg = DatasetConfig(name="t", numeric=["x"], categorical=["c"])
    frame = issues_frame(check_quality(pd.DataFrame({"x": [1, 2, 3], "c": ["a", "b", "a"]}), cfg))
    assert frame.empty
