import numpy as np
import pandas as pd
import pytest

from analytics_toolkit import load_config, run_analysis
from analytics_toolkit.calibration import (expected_calibration_error, hosmer_lemeshow,
                                           is_monotonic, score_bands)
from analytics_toolkit.findings import all_findings
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def calibrated():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.6, 20_000)
    return (rng.random(p.size) < p).astype(int), p


def test_well_calibrated_scores_pass(calibrated):
    y, p = calibrated
    assert expected_calibration_error(y, p) < 0.02
    assert hosmer_lemeshow(y, p) > 0.05


def test_shifted_scores_fail(calibrated):
    y, p = calibrated
    assert hosmer_lemeshow(y, p * 0.5) < 0.01


def test_bands_rank_risk(calibrated):
    y, p = calibrated
    bands = score_bands(y, p, n_bands=5)
    assert list(bands["grade"]) == list("ABCDE")
    assert bands["n"].sum() == len(y) and is_monotonic(bands)


def test_bands_reject_bad_count():
    with pytest.raises(ValueError):
        score_bands([0, 1], [0.1, 0.9], n_bands=1)


def test_reversal_is_detected():
    bands = pd.DataFrame({"observed": [0.02, 0.05, 0.04]})
    assert not is_monotonic(bands)


@pytest.fixture(scope="module")
def tx():
    cfg = load_config(ROOT / "configs" / "transactions.yaml")
    return run_analysis(cfg)


def test_anomalies_beat_random_on_transactions(tx):
    a = tx.anomalies
    assert a.flagged.mean() == pytest.approx(tx.config.anomaly_share, abs=0.005)
    assert a.lift > 5  # flagged records are far richer in fraud than a random sample
    assert {"anomaly_score", "transaction_id"} <= set(a.top.columns)


def test_transactions_report_uses_domain_wording(tx):
    texts = " ".join(f.text for f in all_findings(tx))
    assert "fraud rate" in texts and "default rate" not in texts
    assert tx.bands is None  # rating grades are for credit configs only
    assert tx.issues.query("check == 'out_of_range'")["column"].tolist() == ["amount", "hour"]
