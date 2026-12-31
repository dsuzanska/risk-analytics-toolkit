"""Alert rules: limits, missing values and a fair comparison with the models."""

import numpy as np
import pandas as pd
import pytest

from analytics_toolkit import load_config, run_analysis
from analytics_toolkit.config import Condition, DatasetConfig, Rule
from analytics_toolkit.findings import rule_findings
from analytics_toolkit.report import render_markdown
from analytics_toolkit.rules import apply_rules, evaluate
from tests.conftest import ROOT

CONFIG = ROOT / "configs" / "transactions.yaml"


@pytest.fixture(scope="module")
def tx():
    return run_analysis(load_config(CONFIG))


def alerts(**changes):
    """Apply the rules from the config to one ordinary payment with some changes."""
    payment = {"hour": 14.0, "country": "AT", "channel": "pos", "amount_to_usual": 1.0,
               "transactions_last_24h": 2, **changes}
    hits = apply_rules(pd.DataFrame([payment]), load_config(CONFIG).rules)
    return [name for name in hits if hits[name].iloc[0]]


def test_ordinary_payment_is_no_alert():
    assert alerts() == []


@pytest.mark.parametrize("hour, expected", [(22, False), (23, True), (0, True), (5, True), (6, False)])
def test_night_starts_at_23_and_ends_before_6(hour, expected):
    found = alerts(hour=hour, country="IT", amount_to_usual=5)
    assert ("Night, abroad, large amount" in found) is expected


@pytest.mark.parametrize("amount, expected", [(2.99, False), (3, True)])
def test_amount_limit_is_inclusive(amount, expected):
    assert bool(alerts(hour=2, country="IT", amount_to_usual=amount)) is expected


@pytest.mark.parametrize("payments, expected", [(5, False), (6, True)])
def test_payment_count_limit_is_inclusive(payments, expected):
    assert bool(alerts(country="DE", transactions_last_24h=payments)) is expected


@pytest.mark.parametrize("change", [{"hour": 14}, {"country": "AT"}, {"amount_to_usual": 1}])
def test_every_condition_of_a_rule_is_needed(change):
    assert alerts(**{"hour": 2, "country": "IT", "amount_to_usual": 5, **change}) == []


@pytest.mark.parametrize("change", [{"hour": np.nan}, {"country": None}, {"amount_to_usual": np.nan}])
def test_missing_value_never_raises_an_alert(change):
    assert alerts(**{"hour": 2, "country": "IT", "amount_to_usual": 5, **change}) == []


def test_mistakes_in_the_config_give_a_clear_message():
    with pytest.raises(ValueError, match="no limit"):
        Condition("hour")
    with pytest.raises(ValueError, match="no conditions"):
        Rule("empty", [])
    with pytest.raises(ValueError, match="not in the data"):
        apply_rules(pd.DataFrame({"x": [1]}), [Rule("r", [Condition("y", min=1)])])


def test_rules_work_without_labels_and_without_alerts():
    cfg = DatasetConfig(name="t", numeric=["x"], rules=[Rule("big", [Condition("x", min=10)])])
    res = run_analysis(cfg, pd.DataFrame({"x": [1.0, 2.0, 30.0]}))
    assert res.rules.alerts.tolist() == [False, False, True]
    assert res.rules.comparison is None and "1 records" in rule_findings(res)[0].text
    none = evaluate(pd.DataFrame({"x": [1, 2]}), cfg)
    assert none.alerts.sum() == 0 and none.examples.empty


def test_every_method_gets_the_same_number_of_alerts(tx):
    table = tx.rules.comparison
    assert table["method"].tolist() == ["Rules", "Isolation Forest", "Logistic regression",
                                        "Gradient boosting"]
    assert set(table["alerts"]) == {int(tx.rules.alerts.sum())}


def test_published_comparison(tx):
    r = tx.rules
    assert int(r.alerts.sum()) == 123
    assert r.comparison["cases_found"].tolist() == pytest.approx([44, 28, 55, 49], abs=2)
    found = r.comparison.set_index("method")["cases_found"]
    assert found["Logistic regression"] - found["Rules"] == r.only_model - r.only_rules


def test_every_alert_has_a_reason_and_the_report_states_the_limit(tx):
    assert (tx.rules.examples["reason"] != "").all()
    text = render_markdown(tx)
    assert "Alert rules compared with the models" in text
    assert "generated with the same traits" in text
